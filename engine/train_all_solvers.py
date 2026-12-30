"""
PhysForge CAE — Train Multiphysics 3D PI-TFNO Surrogates on RX 7900 XT GPU
==========================================================================
Generates ground-truth 3D datasets on GPU and trains:
  1. Thermal 3D PI-TFNO     -> checkpoints/thermal_3d/model.pt + metrics.json
  2. Structural 3D PI-TFNO  -> checkpoints/structural_fem3d/model.pt + metrics.json

Both models are resolution-invariant 3D PI-TFNOs trained with batched GPU
ground-truth solvers and evaluated head-to-head against the traditional GPU solvers.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from engine.geometry import GeometryEngine
from engine.model_pitfno import MultiphysicsPITFNO
from engine.solvers.fluid_ns3d import FluidNS3DSolver
from engine.solvers.structural_fem3d import StructuralFEM3DSolver
from engine.solvers.thermal_3d import Thermal3DSolver


def sample_diverse_frames(n: int, geom: GeometryEngine, rng: np.random.Generator) -> list[dict]:
    primitives = ["beam", "plate", "bracket", "heatsink", "hydrofoil", "cylinder", "sphere"]
    simready = [f"mesh:{aid}" for aid in sorted(geom.mesh_sdfs.keys())]
    pool = primitives + simready
    frames = []
    for _ in range(n):
        sh = str(rng.choice(pool))
        frames.append({
            "shape": sh,
            "cx": float(rng.uniform(0.58, 1.32)),
            "cy": float(rng.uniform(0.32, 0.68)),
            "cz": float(rng.uniform(0.32, 0.68)),
            "scale": float(rng.uniform(0.75, 1.30)),
            "yaw": float(rng.uniform(-1.3, 1.3)),
            "pitch": float(rng.uniform(-0.65, 0.65)),
            "re": float(rng.uniform(60.0, 240.0)),
        })
    return frames


def train_thermal_3d(geom: GeometryEngine, fluid: FluidNS3DSolver, device: torch.device) -> dict:
    print("\n================ [1/2] TRAINING THERMAL 3D PI-TFNO ================", flush=True)
    out_dir = ROOT_DIR / "checkpoints" / "thermal_3d"
    out_dir.mkdir(parents=True, exist_ok=True)
    thermal = Thermal3DSolver(out_dir / "model.pt", geom, device)

    rng = np.random.default_rng(2026)
    n_total = 176
    n_val = 24
    n_train = n_total - n_val
    # Train on 48x24x24 (PI-TFNO is resolution-invariant!) with large GPU batching -> 4x faster on RX 7900 XT!
    grid_key = "struct"
    dom = geom.grids[grid_key]["domain"]

    t0 = time.perf_counter()
    frames = sample_diverse_frames(n_total, geom, rng)
    k_ratios = torch.tensor(rng.uniform(1.0, 12.0, size=n_total), dtype=torch.float32, device=device)
    peclets = torch.tensor(rng.uniform(4.0, 70.0, size=n_total), dtype=torch.float32, device=device)
    powers = torch.tensor(rng.uniform(0.5, 3.5, size=n_total), dtype=torch.float32, device=device)

    feats_list = []
    targets_list = []
    bs_gen = 16
    t_num_total = 0.0

    for i0 in range(0, n_total, bs_gen):
        i1 = min(i0 + bs_gen, n_total)
        sub_frames = frames[i0:i1]
        # Generate realistic coupled fluid velocity field using our already-trained Fluid PI-TFNO!
        fl_res = fluid.solve_ai_batch(sub_frames, grid_key=grid_key)
        u_vel = fl_res["u_dimless"]
        sdf_obs = fl_res["sdf_obs"]

        if device.type == "cuda":
            torch.cuda.synchronize()
        ts = time.perf_counter()
        dT = thermal.solve_numerical_batch(
            sdf_obs, u_vel, k_ratios[i0:i1], peclets[i0:i1], powers[i0:i1], dom.h, n_iters=220
        )
        if device.type == "cuda":
            torch.cuda.synchronize()
        t_num_total += (time.perf_counter() - ts) * 1000.0

        feats = Thermal3DSolver.build_features(sdf_obs, u_vel, k_ratios[i0:i1], peclets[i0:i1], powers[i0:i1])
        feats_list.append(feats.cpu())
        targets_list.append(dT.cpu())
        print(f"  [Thermal Dataset] {i1}/{n_total} solved on GPU", flush=True)

    X_all = torch.cat(feats_list, dim=0)
    Y_all = torch.cat(targets_list, dim=0)
    gen_sec = time.perf_counter() - t0
    print(f"  Dataset ready: {X_all.shape} in {gen_sec:.1f}s", flush=True)

    # Benchmark single-case traditional Thermal numerical solver at full 64x32x32 (B=1)
    with torch.no_grad():
        dom_std = geom.grids["std"]["domain"]
        fl1 = fluid.solve_ai_batch(frames[:1], grid_key="std")
        if device.type == "cuda":
            torch.cuda.synchronize()
        t_s1 = time.perf_counter()
        _ = thermal.solve_numerical_batch(fl1["sdf_obs"], fl1["u_dimless"], k_ratios[:1], peclets[:1], powers[:1], dom_std.h, n_iters=240)
        if device.type == "cuda":
            torch.cuda.synchronize()
        num_single_ms = (time.perf_counter() - t_s1) * 1000.0

    X_tr, Y_tr = X_all[:n_train], Y_all[:n_train]
    X_va, Y_va = X_all[n_train:], Y_all[n_train:]

    model = MultiphysicsPITFNO(
        in_channels=8,
        out_channels=1,
        n_modes=(12, 8, 8),
        hidden_channels=38,
        n_layers=4,
        rank=0.14,
    ).to(device)
    model.set_output_stats(Y_tr.to(device))

    epochs = 35
    bs_tr = 8
    opt = torch.optim.AdamW(model.parameters(), lr=3.0e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-4)

    best_val = 1e9
    best_state = None
    t_tr0 = time.perf_counter()

    for ep in range(1, epochs + 1):
        model.train()
        perm = torch.randperm(n_train)
        tr_l2 = 0.0
        nb = 0
        for i0 in range(0, n_train, bs_tr):
            idx = perm[i0 : i0 + bs_tr]
            xb = X_tr[idx].to(device)
            yb = Y_tr[idx].to(device)
            opt.zero_grad(set_to_none=True)
            pred = model(xb)
            pred[:, :, 0, :, :] = 0.0
            l2 = torch.norm(pred - yb) / (torch.norm(yb) + 1e-6)
            # Smoothness / gradient match for crisp thermal boundary layers
            gx_p = pred[:, :, 1:] - pred[:, :, :-1]
            gx_y = yb[:, :, 1:] - yb[:, :, :-1]
            loss = l2 + 0.15 * (torch.norm(gx_p - gx_y) / (torch.norm(gx_y) + 1e-6))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            tr_l2 += float(l2.item())
            nb += 1
        sched.step()

        if ep % 5 == 0 or ep == epochs:
            model.eval()
            with torch.no_grad():
                vp = model(X_va.to(device))
                vp[:, :, 0, :, :] = 0.0
                vy = Y_va.to(device)
                val_l2 = float((torch.norm(vp - vy) / (torch.norm(vy) + 1e-6)).item())
            if val_l2 < best_val:
                best_val = val_l2
                best_state = {k: (v.detach().cpu().clone() if isinstance(v, torch.Tensor) else v) for k, v in model.state_dict().items() if k != "_metadata"}
            print(f"  [Thermal] Ep {ep:2d}/{epochs} | train_l2={tr_l2/nb*100:.2f}% | val_l2={val_l2*100:.2f}% (best={best_val*100:.2f}%)", flush=True)

    train_sec = time.perf_counter() - t_tr0
    model.load_state_dict(best_state, strict=False)
    model.eval()

    # Benchmark AI inference speed at full 64x32x32
    with torch.no_grad():
        x1 = torch.zeros(1, 8, 64, 32, 32, device=device)
        for _ in range(3):
            _ = model(x1)
        if device.type == "cuda":
            torch.cuda.synchronize()
        t_ai0 = time.perf_counter()
        for _ in range(10):
            _ = model(x1)
        if device.type == "cuda":
            torch.cuda.synchronize()
        ai_single_ms = ((time.perf_counter() - t_ai0) * 1000.0) / 10.0

    torch.save({"model_config": model.config, "model_state": best_state}, out_dir / "model.pt")
    metrics = {
        "solver": "thermal_3d",
        "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU",
        "params": model.count_parameters(),
        "val_rel_l2_pct": round(best_val * 100.0, 2),
        "numerical_single_ms": round(num_single_ms, 1),
        "ai_single_ms": round(ai_single_ms, 2),
        "speedup": round(num_single_ms / max(ai_single_ms, 0.1), 1),
        "train_sec": round(train_sec, 1),
    }
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(f"  [Thermal DONE] val_l2={metrics['val_rel_l2_pct']}% | AI={ai_single_ms:.2f}ms vs Num={num_single_ms:.1f}ms -> x{metrics['speedup']}", flush=True)
    return metrics


def train_structural_3d(geom: GeometryEngine, device: torch.device) -> dict:
    print("\n================ [2/2] TRAINING STRUCTURAL 3D FEM PI-TFNO ================", flush=True)
    out_dir = ROOT_DIR / "checkpoints" / "structural_fem3d"
    out_dir.mkdir(parents=True, exist_ok=True)
    fem = StructuralFEM3DSolver(out_dir / "model.pt", geom, device)

    rng = np.random.default_rng(7777)
    n_total = 128
    n_val = 20
    n_train = n_total - n_val
    grid_key = "struct"
    dom = geom.grids[grid_key]["domain"]

    t0 = time.perf_counter()
    frames = sample_diverse_frames(n_total, geom, rng)
    clamps = [str(rng.choice(["left_x", "bottom_z", "both_x"])) for _ in range(n_total)]
    nus = rng.uniform(0.24, 0.38, size=n_total).astype(np.float32)

    feats_list = []
    targets_list = []
    masks_list = []
    bs_gen = 8

    for i0 in range(0, n_total, bs_gen):
        i1 = min(i0 + bs_gen, n_total)
        B_cur = i1 - i0
        sdf_obs, _, _ = geom.eval_sdf_batched(frames[i0:i1], grid_key=grid_key, clamp_io=False)

        solids, fixeds, f_units = [], [], []
        for k in range(B_cur):
            s1, fix1, lz1 = StructuralFEM3DSolver.build_bc_masks(sdf_obs[k : k + 1], clamp_mode=clamps[i0 + k])
            solids.append(s1)
            fixeds.append(fix1)
            # Random 3D load direction (bending, shear, combined)
            fdir = rng.normal(size=3).astype(np.float32)
            fdir[2] -= 0.8  # Bias toward vertical bending loads too
            fdir /= np.linalg.norm(fdir) + 1e-8
            fv = torch.zeros(1, 3, dom.nx, dom.ny, dom.nz, device=device)
            fv[:, 0:1] = lz1 * float(fdir[0])
            fv[:, 1:2] = lz1 * float(fdir[1])
            fv[:, 2:3] = lz1 * float(fdir[2])
            f_units.append(fv)

        solid_b = torch.cat(solids, dim=0)
        fixed_b = torch.cat(fixeds, dim=0)
        f_b = torch.cat(f_units, dim=0)
        nu_mean = float(np.mean(nus[i0:i1]))

        u_sol = fem.solve_fem_batch(solid_b, fixed_b, f_b, nu_mean, dom.h, max_iters=220, tol=1e-4)
        feats = StructuralFEM3DSolver.build_features(sdf_obs, solid_b, fixed_b, f_b, nu_mean)
        free_m = solid_b * (1.0 - fixed_b)

        feats_list.append(feats.cpu())
        targets_list.append(u_sol.cpu())
        masks_list.append(free_m.cpu())
        print(f"  [Structural FEM Dataset] {i1}/{n_total} solved via GPU PCG", flush=True)

    X_all = torch.cat(feats_list, dim=0)
    Y_all = torch.cat(targets_list, dim=0)
    M_all = torch.cat(masks_list, dim=0)
    print(f"  Dataset ready: {X_all.shape} in {time.perf_counter() - t0:.1f}s", flush=True)

    # Benchmark single-case GPU Voxel-FEM PCG at full 64x32x32 (B=1)
    with torch.no_grad():
        dom_std = geom.grids["std"]["domain"]
        sdf1, _, _ = geom.eval_sdf_batched(frames[:1], grid_key="std", clamp_io=False)
        s0, fx0, lz0 = StructuralFEM3DSolver.build_bc_masks(sdf1, clamp_mode="left_x")
        fb0 = torch.zeros(1, 3, dom_std.nx, dom_std.ny, dom_std.nz, device=device)
        fb0[:, 2:3] = -lz0
        if device.type == "cuda":
            torch.cuda.synchronize()
        ts = time.perf_counter()
        _ = fem.solve_fem_batch(s0, fx0, fb0, 0.30, dom_std.h, max_iters=220, tol=1e-4)
        if device.type == "cuda":
            torch.cuda.synchronize()
        fem_single_ms = (time.perf_counter() - ts) * 1000.0

    X_tr, Y_tr, M_tr = X_all[:n_train], Y_all[:n_train], M_all[:n_train]
    X_va, Y_va, M_va = X_all[n_train:], Y_all[n_train:], M_all[n_train:]

    model = MultiphysicsPITFNO(
        in_channels=7,
        out_channels=3,
        n_modes=(12, 8, 8),
        hidden_channels=40,
        n_layers=4,
        rank=0.14,
    ).to(device)
    model.set_output_stats(Y_tr.to(device), M_tr.to(device))

    epochs = 35
    bs_tr = 8
    opt = torch.optim.AdamW(model.parameters(), lr=3.0e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-4)

    best_val = 1e9
    best_state = None
    t_tr0 = time.perf_counter()

    for ep in range(1, epochs + 1):
        model.train()
        perm = torch.randperm(n_train)
        tr_l2 = 0.0
        nb = 0
        for i0 in range(0, n_train, bs_tr):
            idx = perm[i0 : i0 + bs_tr]
            xb = X_tr[idx].to(device)
            yb = Y_tr[idx].to(device)
            mb = M_tr[idx].to(device)
            opt.zero_grad(set_to_none=True)
            pred = model(xb, hard_mask=mb)
            l2 = torch.norm((pred - yb) * mb) / (torch.norm(yb * mb) + 1e-6)
            # Strain-matching gradient term so Von Mises stress is accurate too!
            dx_p = (pred[:, :, 1:] - pred[:, :, :-1]) * mb[:, :, 1:] * mb[:, :, :-1]
            dx_y = (yb[:, :, 1:] - yb[:, :, :-1]) * mb[:, :, 1:] * mb[:, :, :-1]
            loss = l2 + 0.20 * (torch.norm(dx_p - dx_y) / (torch.norm(dx_y) + 1e-6))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            tr_l2 += float(l2.item())
            nb += 1
        sched.step()

        if ep % 5 == 0 or ep == epochs:
            model.eval()
            with torch.no_grad():
                mb = M_va.to(device)
                vp = model(X_va.to(device), hard_mask=mb)
                vy = Y_va.to(device)
                val_l2 = float((torch.norm((vp - vy) * mb) / (torch.norm(vy * mb) + 1e-6)).item())
            if val_l2 < best_val:
                best_val = val_l2
                best_state = {k: (v.detach().cpu().clone() if isinstance(v, torch.Tensor) else v) for k, v in model.state_dict().items() if k != "_metadata"}
            print(f"  [Structural] Ep {ep:2d}/{epochs} | train_l2={tr_l2/nb*100:.2f}% | val_l2={val_l2*100:.2f}% (best={best_val*100:.2f}%)", flush=True)

    train_sec = time.perf_counter() - t_tr0
    model.load_state_dict(best_state, strict=False)
    model.eval()

    with torch.no_grad():
        x1 = torch.zeros(1, 7, 64, 32, 32, device=device)
        m1 = torch.ones(1, 1, 64, 32, 32, device=device)
        for _ in range(3):
            _ = model(x1, hard_mask=m1)
        if device.type == "cuda":
            torch.cuda.synchronize()
        t_ai0 = time.perf_counter()
        for _ in range(10):
            _ = model(x1, hard_mask=m1)
        if device.type == "cuda":
            torch.cuda.synchronize()
        ai_single_ms = ((time.perf_counter() - t_ai0) * 1000.0) / 10.0

    torch.save({"model_config": model.config, "model_state": best_state}, out_dir / "model.pt")
    metrics = {
        "solver": "structural_fem3d",
        "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU",
        "params": model.count_parameters(),
        "val_rel_l2_pct": round(best_val * 100.0, 2),
        "numerical_single_ms": round(fem_single_ms, 1),
        "ai_single_ms": round(ai_single_ms, 2),
        "speedup": round(fem_single_ms / max(ai_single_ms, 0.1), 1),
        "train_sec": round(train_sec, 1),
    }
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(f"  [Structural DONE] val_l2={metrics['val_rel_l2_pct']}% | AI={ai_single_ms:.2f}ms vs FEM={fem_single_ms:.1f}ms -> x{metrics['speedup']}", flush=True)
    return metrics


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[PhysForge Trainer] Device: {torch.cuda.get_device_name(0) if device.type == 'cuda' else 'CPU'}", flush=True)
    geom = GeometryEngine(ROOT_DIR / "assets" / "models", device)
    fluid = FluidNS3DSolver(ROOT_DIR / "checkpoints" / "fluid_ns3d" / "model.pt", geom, device)

    if not (ROOT_DIR / "checkpoints" / "thermal_3d" / "model.pt").exists():
        m_th = train_thermal_3d(geom, fluid, device)
    else:
        m_th = json.loads((ROOT_DIR / "checkpoints" / "thermal_3d" / "metrics.json").read_text(encoding="utf-8"))
        print("[PhysForge Trainer] Thermal 3D checkpoint already trained — skipping to Structural 3D!", flush=True)
    m_st = train_structural_3d(geom, device)
    print("\n================ ALL MULTIPHYSICS SOLVERS TRAINED ================", flush=True)
    print(json.dumps({"thermal_3d": m_th, "structural_fem3d": m_st}, indent=2), flush=True)


if __name__ == "__main__":
    main()
