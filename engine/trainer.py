"""
PhysForge CAE — Live Background AI Training Engine (Hybrid & Pure Physics-Informed)
===================================================================================
Runs live 3D PI-TFNO training jobs on the GPU in a background thread and streams
real-time telemetry (stage, epoch, total_loss, data_loss, pde_residual, elapsed_sec,
eta_sec, history curves) to the native Rust CAE desktop GUI!
"""

from __future__ import annotations

import json
import math
import re
import threading
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

import numpy as np
import torch

from engine.geometry import GeometryEngine, GridDomain
from engine.model_pitfno import MultiphysicsPITFNO
from engine.solvers.equation_studio import (
    CompiledPDE,
    make_bc_mask,
    solve_compiled_pde_numerical_batch,
)


def _sample_random_frames(n: int, rng: np.random.Generator) -> List[Dict[str, Any]]:
    shapes = ["hydrofoil", "sphere", "cylinder", "beam", "plate", "bracket", "heatsink"]
    out = []
    for _ in range(n):
        out.append({
            "shape": str(rng.choice(shapes)),
            "cx": float(rng.uniform(0.55, 1.35)),
            "cy": float(rng.uniform(0.30, 0.70)),
            "cz": float(rng.uniform(0.30, 0.70)),
            "scale": float(rng.uniform(0.75, 1.25)),
            "yaw": float(rng.uniform(-1.2, 1.2)),
            "pitch": float(rng.uniform(-0.7, 0.7)),
        })
    return out


class LiveTrainerManager:
    """Manages Equation Studio custom solver training jobs with live metrics streaming."""

    def __init__(
        self,
        custom_dir: Path,
        geom: GeometryEngine,
        device: torch.device,
        on_solver_ready: Optional[Callable[[str], None]] = None,
    ):
        self.custom_dir = custom_dir
        self.custom_dir.mkdir(parents=True, exist_ok=True)
        self.geom = geom
        self.device = device
        self.on_solver_ready = on_solver_ready

        self._lock = threading.Lock()
        self._stop_flag = False
        self._thread: Optional[threading.Thread] = None
        self.status: Dict[str, Any] = {
            "state": "idle",
            "job_id": "",
            "solver_id": "",
            "name": "",
            "strategy": "hybrid",
            "equation": "",
            "stage": "Prêt",
            "epoch": 0,
            "total_epochs": 0,
            "progress": 0.0,
            "elapsed_sec": 0.0,
            "eta_sec": 0.0,
            "last_loss": 0.0,
            "last_pde_res": 0.0,
            "last_data_l2": 0.0,
            "numerical_ms": 0.0,
            "ai_ms": 0.0,
            "speedup": 0.0,
            "error": "",
            "history": {"epoch": [], "loss": [], "pde_res": [], "data_l2": []},
        }

    def get_status(self) -> Dict[str, Any]:
        with self._lock:
            return json.loads(json.dumps(self.status))

    def stop(self) -> None:
        self._stop_flag = True

    def start_equation_training(self, spec: Dict[str, Any]) -> Dict[str, Any]:
        with self._lock:
            if self.status["state"] == "running":
                raise RuntimeError("Un entraînement est déjà en cours.")

        raw_id = str(spec.get("solver_id", "custom_pde")).strip()
        solver_id = re.sub(r"[^a-zA-Z0-9_\-]", "_", raw_id) or f"pde_{int(time.time())}"
        name = str(spec.get("name", solver_id))
        equation = str(spec["equation"]).strip()
        params = spec.get("params", {"k": [0.1, 0.4], "q": [0.5, 2.0]})
        bc = str(spec.get("bc", "zero_walls"))
        strategy = str(spec.get("strategy", "hybrid")).lower()  # "hybrid" | "pure_pinn" | "both"
        epochs = int(np.clip(spec.get("epochs", 45), 10, 200))
        n_samples = int(np.clip(spec.get("n_samples", 48), 16, 256))

        # Validate symbolic equation upfront before starting background thread
        compiled = CompiledPDE(equation, params)

        self._stop_flag = False
        with self._lock:
            self.status = {
                "state": "running",
                "job_id": f"{solver_id}_{int(time.time())}",
                "solver_id": solver_id,
                "name": name,
                "strategy": strategy,
                "equation": equation,
                "stage": "Compilation EDP SymPy...",
                "epoch": 0,
                "total_epochs": epochs,
                "progress": 0.02,
                "elapsed_sec": 0.0,
                "eta_sec": 0.0,
                "last_loss": 0.0,
                "last_pde_res": 0.0,
                "last_data_l2": 0.0,
                "numerical_ms": 0.0,
                "ai_ms": 0.0,
                "speedup": 0.0,
                "error": "",
                "history": {"epoch": [], "loss": [], "pde_res": [], "data_l2": []},
            }

        self._thread = threading.Thread(
            target=self._run_job,
            args=(solver_id, name, compiled, bc, strategy, epochs, n_samples),
            daemon=True,
        )
        self._thread.start()
        return self.get_status()

    def _update(self, **kwargs) -> None:
        with self._lock:
            self.status.update(kwargs)

    def _run_job(
        self,
        solver_id: str,
        name: str,
        compiled: CompiledPDE,
        bc: str,
        strategy: str,
        epochs: int,
        n_samples: int,
    ) -> None:
        t_start = time.perf_counter()
        try:
            rng = np.random.default_rng(1234)
            # Train on compact 48x24x24 grid (FNO is resolution-invariant -> runs seamlessly at 64x32x32 & 128x64x64!)
            grid_key = "struct"
            g = self.geom.grids[grid_key]
            dom: GridDomain = g["domain"]
            bc_mask = make_bc_mask(dom.nx, dom.ny, dom.nz, self.device, bc)
            interior = torch.zeros(1, 1, dom.nx, dom.ny, dom.nz, device=self.device)
            interior[:, :, 1:-1, 1:-1, 1:-1] = 1.0

            xs = torch.linspace(0.0, dom.lx, dom.nx, device=self.device).view(1, 1, dom.nx, 1, 1)
            ys = torch.linspace(0.0, dom.ly, dom.ny, device=self.device).view(1, 1, 1, dom.ny, 1)
            zs = torch.linspace(0.0, dom.lz, dom.nz, device=self.device).view(1, 1, 1, 1, dom.nz)

            frames = _sample_random_frames(n_samples, rng)
            sdf_all, _, _ = self.geom.eval_sdf_batched(frames, grid_key=grid_key, clamp_io=False)
            solid_all = (sdf_all <= 0.0).float().unsqueeze(1)
            sdf_n_all = (sdf_all / 0.5).unsqueeze(1)

            param_all: Dict[str, torch.Tensor] = {}
            feat_chans = [sdf_n_all, solid_all]
            for pname in compiled.param_names:
                lo, hi = compiled.param_ranges[pname]
                vals = torch.tensor(rng.uniform(lo, hi, size=n_samples), dtype=torch.float32, device=self.device)
                param_all[pname] = vals
                norm = (vals - lo) / max(hi - lo, 1e-6)
                feat_chans.append(norm.view(n_samples, 1, 1, 1, 1).expand(n_samples, 1, dom.nx, dom.ny, dom.nz))
            feats_all = torch.cat(feat_chans, dim=1)  # (N, 2 + P, nx, ny, nz)

            targets_all: Optional[torch.Tensor] = None
            numerical_ms_per_case = 0.0

            # Stage 1 (Hybrid or Both): Generate GPU ground-truth dataset with auto-compiled numerical solver
            if strategy in ("hybrid", "both"):
                self._update(stage=f"Solveur numérique GPU auto-compilé ({n_samples} cas 3D)...", progress=0.05)
                targets_chunks = []
                bs_gen = 8
                t_num0 = time.perf_counter()
                for i0 in range(0, n_samples, bs_gen):
                    if self._stop_flag:
                        self._update(state="stopped", stage="Arrêté par l'utilisateur")
                        return
                    i1 = min(i0 + bs_gen, n_samples)
                    p_sub = {k: v[i0:i1] for k, v in param_all.items()}
                    u_sol, _ = solve_compiled_pde_numerical_batch(
                        compiled, sdf_all[i0:i1], p_sub, dom, bc=bc, n_iters=140, lr=0.06
                    )
                    targets_chunks.append(u_sol.detach())
                    frac = 0.05 + 0.35 * (i1 / n_samples)
                    self._update(
                        progress=round(frac, 3),
                        elapsed_sec=round(time.perf_counter() - t_start, 1),
                        stage=f"Génération dataset GPU ({i1}/{n_samples} géométries 3D)...",
                    )
                targets_all = torch.cat(targets_chunks, dim=0)
                numerical_ms_per_case = ((time.perf_counter() - t_num0) * 1000.0) / n_samples
                self._update(numerical_ms=round(numerical_ms_per_case, 1))
            else:
                # Measure 1 single numerical reference case just so we report true AI vs Numerical speedup!
                self._update(stage="Mesure référence solveur numérique (1 cas)...", progress=0.06)
                t_num0 = time.perf_counter()
                p_one = {k: v[:1] for k, v in param_all.items()}
                _, _ = solve_compiled_pde_numerical_batch(compiled, sdf_all[:1], p_one, dom, bc=bc, n_iters=140, lr=0.06)
                numerical_ms_per_case = (time.perf_counter() - t_num0) * 1000.0
                self._update(numerical_ms=round(numerical_ms_per_case, 1))

            # Stage 2: Build & train 3D PI-TFNO on GPU
            in_ch = 2 + len(compiled.param_names)
            model = MultiphysicsPITFNO(
                in_channels=in_ch,
                out_channels=1,
                n_modes=(12, 8, 8),
                hidden_channels=36,
                n_layers=4,
                rank=0.14,
            ).to(self.device)
            if targets_all is not None:
                model.set_output_stats(targets_all)

            opt = torch.optim.AdamW(model.parameters(), lr=2.5e-3, weight_decay=1e-4)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-4)
            batch_size = min(8, n_samples)

            t_train0 = time.perf_counter()
            for ep in range(1, epochs + 1):
                if self._stop_flag:
                    self._update(state="stopped", stage="Arrêté par l'utilisateur")
                    return
                perm = torch.randperm(n_samples, device=self.device)
                ep_loss = 0.0
                ep_pde = 0.0
                ep_data = 0.0
                n_batches = 0

                for i0 in range(0, n_samples, batch_size):
                    idx = perm[i0 : i0 + batch_size]
                    B_cur = idx.numel()
                    opt.zero_grad(set_to_none=True)

                    pred = model(feats_all[idx], hard_mask=bc_mask)
                    ctx = {
                        "solid": solid_all[idx],
                        "fluid": 1.0 - solid_all[idx],
                        "sdf": sdf_all[idx].unsqueeze(1),
                        "x": xs.expand(B_cur, -1, -1, -1, -1),
                        "y": ys.expand(B_cur, -1, -1, -1, -1),
                        "z": zs.expand(B_cur, -1, -1, -1, -1),
                    }
                    for k, v in param_all.items():
                        ctx[k] = v[idx].view(B_cur, 1, 1, 1, 1)

                    res = compiled.eval_residual(pred, ctx, dom.h) * interior
                    pde_loss = (res ** 2).mean()

                    if targets_all is not None:
                        tgt = targets_all[idx]
                        data_l2 = torch.norm(pred - tgt) / (torch.norm(tgt) + 1e-6)
                        pde_w = 0.08 if strategy == "hybrid" else 0.25
                        loss = data_l2 + pde_w * pde_loss
                        ep_data += float(data_l2.item())
                    else:
                        # Pure Physics-Informed (PINN / PI-TFNO): optimize PDE residual directly!
                        loss = pde_loss
                        ep_data += 0.0

                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                    opt.step()

                    ep_loss += float(loss.item())
                    ep_pde += float(torch.sqrt(pde_loss.detach()).item())
                    n_batches += 1

                sched.step()
                ep_loss /= max(n_batches, 1)
                ep_pde /= max(n_batches, 1)
                ep_data /= max(n_batches, 1)

                elapsed = time.perf_counter() - t_start
                train_el = time.perf_counter() - t_train0
                eta = (train_el / ep) * (epochs - ep)
                base_p = 0.40 if strategy in ("hybrid", "both") else 0.08
                prog = base_p + (1.0 - base_p) * (ep / epochs)

                with self._lock:
                    self.status["epoch"] = ep
                    self.status["progress"] = round(prog, 3)
                    self.status["elapsed_sec"] = round(elapsed, 1)
                    self.status["eta_sec"] = round(eta, 1)
                    self.status["last_loss"] = round(ep_loss, 5)
                    self.status["last_pde_res"] = round(ep_pde, 5)
                    self.status["last_data_l2"] = round(ep_data * 100.0, 2)
                    self.status["stage"] = f"Entraînement PI-TFNO ({strategy}) — Époque {ep}/{epochs}"
                    self.status["history"]["epoch"].append(ep)
                    self.status["history"]["loss"].append(round(ep_loss, 5))
                    self.status["history"]["pde_res"].append(round(ep_pde, 5))
                    self.status["history"]["data_l2"].append(round(ep_data * 100.0, 2))

            # Benchmark trained AI inference speed on std 64x32x32 grid
            model.eval()
            with torch.no_grad():
                g_std = self.geom.grids["std"]
                d_std = g_std["domain"]
                dummy_f = torch.zeros(1, in_ch, d_std.nx, d_std.ny, d_std.nz, device=self.device)
                _ = model(dummy_f)
                if self.device.type == "cuda":
                    torch.cuda.synchronize()
                t_ai0 = time.perf_counter()
                for _ in range(5):
                    _ = model(dummy_f)
                if self.device.type == "cuda":
                    torch.cuda.synchronize()
                ai_ms = ((time.perf_counter() - t_ai0) * 1000.0) / 5.0

            speedup = numerical_ms_per_case / max(ai_ms, 0.1)

            # Save commercial model package (.pt + manifest.json)
            out_dir = self.custom_dir / solver_id
            out_dir.mkdir(parents=True, exist_ok=True)
            torch.save(
                {"model_config": model.config, "model_state": model.state_dict()},
                out_dir / "model.pt",
            )
            manifest = {
                "solver_id": solver_id,
                "name": name,
                "equation": compiled.raw_equation,
                "params": compiled.param_ranges,
                "bc": bc,
                "strategy": strategy,
                "epochs": epochs,
                "n_samples": n_samples,
                "params_count": model.count_parameters(),
                "final_loss": round(ep_loss, 5),
                "final_pde_res": round(ep_pde, 5),
                "final_data_l2_pct": round(ep_data * 100.0, 2),
                "ai_ms": round(ai_ms, 2),
                "numerical_ms": round(numerical_ms_per_case, 1),
                "speedup": round(speedup, 1),
                "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            }
            (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

            if self.on_solver_ready:
                self.on_solver_ready(solver_id)

            self._update(
                state="done",
                stage=f"Solveur '{name}' prêt ! (IA {ai_ms:.1f} ms vs Numérique {numerical_ms_per_case:.0f} ms → ×{speedup:.0f})",
                progress=1.0,
                eta_sec=0.0,
                ai_ms=round(ai_ms, 2),
                speedup=round(speedup, 1),
            )
        except Exception as exc:
            self._update(state="error", stage=f"Erreur: {exc}", error=str(exc))
