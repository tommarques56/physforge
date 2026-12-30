"""
PhysForge CAE — High-Speed Multiphysics & AI Compute Engine Server
==================================================================
Commercial-ready binary IPC / HTTP+WS compute backend serving the native Rust
Desktop CAE client (`physforge.exe`), supporting:
  - Fluid Dynamics (Wind & Water — Navier-Stokes 3D PI-TFNO + CFD reference)
  - Thermal 3D (Conduction + Forced Convection PI-TFNO + Numerical reference)
  - Structural Mechanics 3D (Linear Elasticity / Flexion / Von Mises + GPU Voxel-FEM reference)
  - 3-Way Multiphysics FSI + Thermal Coupling (Fluid -> Pressure -> Flexion & Cooling)
  - Equation Studio (SymPy -> GPU PDE Compiler + Hybrid & Pure-PINN Live Trainer)
  - Batched GPU Evaluation (B = 1..32 frames in one forward pass)
  - Unified 3D Asset Pipeline (.glb/.stl/.obj + 2,595 NVIDIA SimReady HuggingFace catalog)
  - Live Head-to-Head Benchmark Duel (AI Surrogate vs Traditional Numerical Solver on same GPU)

Binary Field Packet Layout (Little-Endian):
  [u32 header_len][UTF-8 JSON header padded to 4 bytes]
  For each frame b in 0..B:
    [Int16[n_ch * nx * ny * nz]]  (quantized per-channel with ch_max[c])
    [Uint8[nx * ny * nz]]         (solid_mask: 1 inside 3D object, 0 outside)
"""

from __future__ import annotations

import json
import re
import struct
import sys
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, Response

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from engine.geometry import GeometryEngine
from engine.registry import AssetAndSolverRegistry
from engine.solvers.equation_studio import (
    EQUATION_PRESETS,
    CompiledPDE,
    CustomSolverRuntime,
    solve_compiled_pde_numerical_batch,
)
from engine.solvers.fluid_ns3d import FLUID_PRESETS, FluidNS3DSolver
from engine.solvers.fsi_coupler import MultiphysicsFSICoupler
from engine.solvers.structural_fem3d import MATERIAL_PRESETS, StructuralFEM3DSolver
from engine.solvers.thermal_3d import Thermal3DSolver
from engine.trainer import LiveTrainerManager


class PhysForgeComputeEngine:
    """Central multiphysics compute engine keeping all neural & numerical solvers hot in VRAM."""

    def __init__(self, root_dir: Path):
        self.root_dir = root_dir
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.gpu_name = torch.cuda.get_device_name(0) if self.device.type == "cuda" else "CPU"

        self.registry = AssetAndSolverRegistry(root_dir)
        self.geom = GeometryEngine(self.registry.models_dir, self.device)

        self.fluid = FluidNS3DSolver(root_dir / "checkpoints" / "fluid_ns3d" / "model.pt", self.geom, self.device)
        self.thermal = Thermal3DSolver(root_dir / "checkpoints" / "thermal_3d" / "model.pt", self.geom, self.device)
        self.structural = StructuralFEM3DSolver(root_dir / "checkpoints" / "structural_fem3d" / "model.pt", self.geom, self.device)
        self.fsi = MultiphysicsFSICoupler(self.fluid, self.thermal, self.structural)

        self.custom_solvers: Dict[str, CustomSolverRuntime] = {}
        self._load_all_custom_solvers()

        self.trainer = LiveTrainerManager(
            self.registry.custom_dir,
            self.geom,
            self.device,
            on_solver_ready=self.reload_custom_solver,
        )

    def _load_all_custom_solvers(self) -> None:
        for info in self.registry.list_custom_solvers():
            sid = info["solver_id"]
            self.reload_custom_solver(sid)

    def reload_custom_solver(self, solver_id: str) -> None:
        sdir = self.registry.custom_dir / solver_id
        if (sdir / "model.pt").exists() and (sdir / "manifest.json").exists():
            try:
                self.custom_solvers[solver_id] = CustomSolverRuntime(sdir, self.geom, self.device)
                print(f"[PhysForge] Loaded custom PDE solver: {solver_id}", flush=True)
            except Exception as exc:
                print(f"[PhysForge] Failed loading custom solver {solver_id}: {exc}", flush=True)

    def reload_builtin_checkpoints(self) -> None:
        self.thermal.load_checkpoint()
        self.structural.load_checkpoint()

    def _pack_multiphysics_packet(
        self,
        channels_b: torch.Tensor,  # (B, C, nx, ny, nz)
        channel_names: List[str],
        solid_mask_b: torch.Tensor,  # (B, nx, ny, nz)
        dom,
        mode: str,
        total_ms: float,
        frame_metrics: List[Dict[str, Any]],
    ) -> bytes:
        B, C, nx, ny, nz = channels_b.shape
        ch_max = torch.clamp(channels_b.abs().amax(dim=(2, 3, 4)), min=1e-6)  # (B, C)
        q_i16 = torch.clamp(
            torch.round((channels_b / ch_max.view(B, C, 1, 1, 1)) * 32767.0),
            -32767.0,
            32767.0,
        ).to(torch.int16)
        solid_u8 = (solid_mask_b > 0.5).to(torch.uint8)

        q_cpu = q_i16.cpu().contiguous().numpy()
        s_cpu = solid_u8.cpu().contiguous().numpy()
        ch_max_cpu = ch_max.cpu().tolist()

        chunks = []
        for b in range(B):
            frame_metrics[b]["ch_max"] = [float(v) for v in ch_max_cpu[b]]
            chunks.append(q_cpu[b].tobytes())
            chunks.append(s_cpu[b].tobytes())

        ms_per_frame = total_ms / max(B, 1)
        header = {
            "mode": mode,
            "batch_size": B,
            "n_channels": C,
            "channel_names": channel_names,
            "nx": dom.nx,
            "ny": dom.ny,
            "nz": dom.nz,
            "lx": dom.lx,
            "ly": dom.ly,
            "lz": dom.lz,
            "total_ms": round(total_ms, 2),
            "ms_per_frame": round(ms_per_frame, 2),
            "throughput_fps": round(1000.0 / max(ms_per_frame, 1e-3), 1),
            "gpu": self.gpu_name,
            "frames": frame_metrics,
        }
        hbytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
        pad = (4 - (len(hbytes) % 4)) % 4
        hpadded = hbytes + (b" " * pad)
        return struct.pack("<I", len(hpadded)) + hpadded + b"".join(chunks)

    @torch.no_grad()
    def solve(self, payload: Dict[str, Any]) -> bytes:
        """
        Unified multiphysics solve endpoint supporting single & batched GPU execution.
        mode in:
          - "wind" | "water"       -> Fluid Navier-Stokes 3D
          - "thermal"              -> Thermal Conduction + Convection 3D
          - "structural"           -> Structural Mechanics 3D (Flexion, Rigidity, Von Mises)
          - "fsi_coupled"          -> Full 3-Way FSI + Thermal Coupling!
          - "custom:<solver_id>"   -> User-created Equation Studio 3D PI-TFNO solver!
        """
        frames = payload.get("frames")
        if not isinstance(frames, list) or not frames:
            frames = [payload]
        B = min(len(frames), 32)
        frames = frames[:B]

        mode = str(frames[0].get("mode", payload.get("mode", "wind"))).lower()
        hd = bool(frames[0].get("superres", payload.get("superres", False)))
        if hd and B > 8:
            B = 8
            frames = frames[:B]
        grid_key = "hd" if hd else "std"
        dom = self.geom.grids[grid_key]["domain"]

        if mode in ("wind", "water"):
            for f in frames:
                f["fluid_medium"] = mode
            res = self.fluid.solve_ai_batch(frames, grid_key=grid_key)
            # Channels: [ux, uy, uz, p_pa, sdf_obs]
            stacked = torch.stack([res["ux"], res["uy"], res["uz"], res["p"], res["sdf_obs"]], dim=1)
            solid = (res["sdf_obs"] <= 0.0).float()
            fmeta = []
            for b in range(B):
                fmeta.append({
                    "max_speed_ms": round(float(res["max_speed_ms"][b]), 2),
                    "dp_pa": round(float(res["dp_pa"][b]), 2),
                    "drag_n": round(float(res["drag_n"][b]), 2),
                    "lift_n": round(float(res["lift_n"][b]), 2),
                    "cd": round(float(res["cd"][b]), 3),
                    "cl": round(float(res["cl"][b]), 3),
                    "v_in": res["v_in"],
                    "used_ai": True,
                    "pose": self._extract_pose(frames[b]),
                })
            return self._pack_multiphysics_packet(
                stacked, ["ux", "uy", "uz", "pressure_pa", "sdf"], solid, dom, mode, res["total_ms"], fmeta
            )

        elif mode == "thermal":
            # Couple with fluid velocity if flow enabled
            fl = self.fluid.solve_ai_batch(frames, grid_key=grid_key)
            res = self.thermal.solve_batch(frames, u_dimless=fl["u_dimless"], grid_key=grid_key)
            # Channels: [ux, uy, uz, temperature_c, sdf_obs, flux_mag]
            stacked = torch.stack([fl["ux"], fl["uy"], fl["uz"], res["temperature_c"], res["sdf_obs"], res["flux_mag"]], dim=1)
            solid = (res["sdf_obs"] <= 0.0).float()
            fmeta = []
            for b in range(B):
                fmeta.append({
                    "t_max_c": round(float(res["t_max_c"][b]), 1),
                    "t_solid_mean_c": round(float(res["t_solid_mean_c"][b]), 1),
                    "used_ai": res["used_ai"],
                    "pose": self._extract_pose(frames[b]),
                })
            return self._pack_multiphysics_packet(
                stacked, ["ux", "uy", "uz", "temperature_c", "sdf", "heat_flux"], solid, dom, mode,
                fl["total_ms"] + res["total_ms"], fmeta
            )

        elif mode == "structural":
            res = self.structural.solve_batch(frames, grid_key=grid_key)
            # Channels: [dx_m, dy_m, dz_m, von_mises_mpa, sdf_obs, disp_mag_mm]
            stacked = torch.stack([
                res["disp_xyz"][:, 0],
                res["disp_xyz"][:, 1],
                res["disp_xyz"][:, 2],
                res["von_mises_mpa"],
                res["sdf_obs"],
                res["disp_mag_mm"],
            ], dim=1)
            fmeta = []
            for b in range(B):
                fmeta.append({
                    "max_disp_mm": round(float(res["max_disp_mm"][b]), 4),
                    "max_vm_mpa": round(float(res["max_vm_mpa"][b]), 2),
                    "stiffness_n_mm": round(float(res["stiffness_n_mm"][b]), 1),
                    "safety_factor": round(float(min(res["safety_factor"][b].item(), 999.0)), 2),
                    "yield_mpa": res["yield_mpa"],
                    "E_gpa": res["E_gpa"],
                    "used_ai": res["used_ai"],
                    "pose": self._extract_pose(frames[b]),
                })
            return self._pack_multiphysics_packet(
                stacked, ["dx_m", "dy_m", "dz_m", "von_mises_mpa", "sdf", "disp_mm"],
                res["solid_mask"], dom, mode, res["total_ms"], fmeta
            )

        elif mode == "fsi_coupled":
            res = self.fsi.solve_coupled_batch(frames, grid_key=grid_key)
            fl, st, th = res["fluid"], res["structural"], res["thermal"]
            # Full 10-channel multiphysics field!
            # [ux, uy, uz, pressure_pa, sdf, dx_m, dy_m, dz_m, von_mises_mpa, temperature_c]
            stacked = torch.stack([
                fl["ux"], fl["uy"], fl["uz"], fl["p"], fl["sdf_obs"],
                st["disp_xyz"][:, 0], st["disp_xyz"][:, 1], st["disp_xyz"][:, 2],
                st["von_mises_mpa"], th["temperature_c"],
            ], dim=1)
            fmeta = []
            for b in range(B):
                fmeta.append({
                    "max_speed_ms": round(float(fl["max_speed_ms"][b]), 2),
                    "dp_pa": round(float(fl["dp_pa"][b]), 2),
                    "drag_n": round(float(fl["drag_n"][b]), 2),
                    "lift_n": round(float(fl["lift_n"][b]), 2),
                    "cd": round(float(fl["cd"][b]), 3),
                    "max_disp_mm": round(float(st["max_disp_mm"][b]), 4),
                    "max_vm_mpa": round(float(st["max_vm_mpa"][b]), 2),
                    "stiffness_n_mm": round(float(st["stiffness_n_mm"][b]), 1),
                    "safety_factor": round(float(min(st["safety_factor"][b].item(), 999.0)), 2),
                    "t_max_c": round(float(th["t_max_c"][b]), 1),
                    "t_solid_mean_c": round(float(th["t_solid_mean_c"][b]), 1),
                    "used_ai": bool(st["used_ai"] and th["used_ai"]),
                    "pose": self._extract_pose(frames[b]),
                })
            return self._pack_multiphysics_packet(
                stacked,
                ["ux", "uy", "uz", "pressure_pa", "sdf", "dx_m", "dy_m", "dz_m", "von_mises_mpa", "temperature_c"],
                st["solid_mask"], dom, mode, res["total_ms"], fmeta
            )

        elif mode.startswith("custom:"):
            sid = mode[7:]
            if sid not in self.custom_solvers:
                self.reload_custom_solver(sid)
            if sid not in self.custom_solvers:
                raise HTTPException(status_code=404, detail=f"Solveur custom introuvable: {sid}")
            rt = self.custom_solvers[sid]
            res = rt.solve_batch(frames, grid_key=grid_key)
            # Channels: [0, 0, 0, custom_field, sdf]
            zeros = torch.zeros_like(res["field"])
            stacked = torch.stack([zeros, zeros, zeros, res["field"], res["sdf_obs"]], dim=1)
            solid = (res["sdf_obs"] <= 0.0).float()
            fmeta = []
            for b in range(B):
                fmeta.append({
                    "u_min": round(float(res["u_min"][b]), 4),
                    "u_max": round(float(res["u_max"][b]), 4),
                    "equation": res["manifest"]["equation"],
                    "used_ai": True,
                    "pose": self._extract_pose(frames[b]),
                })
            return self._pack_multiphysics_packet(
                stacked, ["ux", "uy", "uz", "custom_u", "sdf"], solid, dom, mode, res["total_ms"], fmeta
            )

        raise HTTPException(status_code=400, detail=f"Mode physique inconnu: {mode}")

    @staticmethod
    def _extract_pose(f: Dict[str, Any]) -> Dict[str, float]:
        return {
            "cx": round(float(f.get("cx", 0.85)), 3),
            "cy": round(float(f.get("cy", 0.50)), 3),
            "cz": round(float(f.get("cz", 0.50)), 3),
            "scale": round(float(f.get("scale", 1.0)), 3),
            "yaw": round(float(f.get("yaw", 0.0)), 4),
            "pitch": round(float(f.get("pitch", 0.0)), 4),
        }

    @torch.no_grad()
    def benchmark_duel(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        """Run a live head-to-head GPU race: AI Surrogate vs Traditional Numerical Solver."""
        mode = str(payload.get("mode", "wind")).lower()
        grid_key = "hd" if payload.get("superres", False) else "std"
        dom = self.geom.grids[grid_key]["domain"]

        if mode in ("wind", "water", "fsi_coupled"):
            payload["fluid_medium"] = "water" if mode == "water" else "wind"
            # Warm 3 passes of AI
            for _ in range(2):
                ai = self.fluid.solve_ai_batch([payload], grid_key=grid_key)
            cfd = self.fluid.solve_cfd_reference(payload, grid_key=grid_key)
            u_ai = torch.stack([ai["ux"], ai["uy"], ai["uz"]], dim=1)
            fm = cfd["fluid_mask"].unsqueeze(1)
            err = float((torch.norm((u_ai - cfd["u_phys"]) * fm) / (torch.norm(cfd["u_phys"] * fm) + 1e-8)).item() * 100.0)
            return {
                "mode": mode,
                "solver_name": "Navier-Stokes 3D (CFD Staggered-MAC)",
                "grid": f"{dom.nx}x{dom.ny}x{dom.nz}",
                "gpu": self.gpu_name,
                "ai_ms": round(ai["ms_per_frame"], 2),
                "ref_ms": round(cfd["cfd_ms"], 1),
                "speedup": round(cfd["cfd_ms"] / max(ai["ms_per_frame"], 0.1), 1),
                "rel_err_pct": round(err, 2),
            }

        elif mode == "thermal":
            fl = self.fluid.solve_ai_batch([payload], grid_key=grid_key)
            ai = self.thermal.solve_batch([payload], u_dimless=fl["u_dimless"], grid_key=grid_key, force_numerical=False)
            ref = self.thermal.solve_batch([payload], u_dimless=fl["u_dimless"], grid_key=grid_key, force_numerical=True)
            err = float((torch.norm(ai["dT_dimless"] - ref["dT_dimless"]) / (torch.norm(ref["dT_dimless"]) + 1e-8)).item() * 100.0)
            return {
                "mode": "thermal",
                "solver_name": "Thermique 3D FVM-SOR (Conduction+Convection)",
                "grid": f"{dom.nx}x{dom.ny}x{dom.nz}",
                "gpu": self.gpu_name,
                "ai_ms": round(ai["ms_per_frame"], 2),
                "ref_ms": round(ref["ms_per_frame"], 1),
                "speedup": round(ref["ms_per_frame"] / max(ai["ms_per_frame"], 0.1), 1),
                "rel_err_pct": round(err, 2),
            }

        elif mode == "structural":
            ai = self.structural.solve_batch([payload], grid_key=grid_key, force_numerical=False)
            ref = self.structural.solve_batch([payload], grid_key=grid_key, force_numerical=True)
            sm = ref["solid_mask"].unsqueeze(1)
            err = float((torch.norm((ai["disp_xyz"] - ref["disp_xyz"]) * sm) / (torch.norm(ref["disp_xyz"] * sm) + 1e-8)).item() * 100.0)
            return {
                "mode": "structural",
                "solver_name": "Élasticité 3D Voxel-FEM PCG (Navier-Cauchy)",
                "grid": f"{dom.nx}x{dom.ny}x{dom.nz}",
                "gpu": self.gpu_name,
                "ai_ms": round(ai["ms_per_frame"], 2),
                "ref_ms": round(ref["ms_per_frame"], 1),
                "speedup": round(ref["ms_per_frame"] / max(ai["ms_per_frame"], 0.1), 1),
                "rel_err_pct": round(err, 2),
            }

        elif mode.startswith("custom:"):
            sid = mode[7:]
            rt = self.custom_solvers[sid]
            ai = rt.solve_batch([payload], grid_key=grid_key)
            p_tensors = {}
            for pname in rt.param_names:
                lo, hi = rt.compiled.param_ranges[pname]
                v = float(payload.get("custom_params", {}).get(pname, 0.5 * (lo + hi)))
                p_tensors[pname] = torch.tensor([v], device=self.device)
            t0 = time.perf_counter()
            u_ref, _ = solve_compiled_pde_numerical_batch(rt.compiled, ai["sdf_obs"], p_tensors, dom, bc=rt.bc, n_iters=140)
            if self.device.type == "cuda":
                torch.cuda.synchronize()
            ref_ms = (time.perf_counter() - t0) * 1000.0
            err = float((torch.norm(ai["field"] - u_ref[:, 0]) / (torch.norm(u_ref[:, 0]) + 1e-8)).item() * 100.0)
            return {
                "mode": mode,
                "solver_name": f"Solveur Numérique Auto-Compilé ({rt.manifest['name']})",
                "grid": f"{dom.nx}x{dom.ny}x{dom.nz}",
                "gpu": self.gpu_name,
                "ai_ms": round(ai["ms_per_frame"], 2),
                "ref_ms": round(ref_ms, 1),
                "speedup": round(ref_ms / max(ai["ms_per_frame"], 0.1), 1),
                "rel_err_pct": round(err, 2),
            }

        raise HTTPException(status_code=400, detail="Unsupported benchmark mode")


engine: PhysForgeComputeEngine | None = None


@asynccontextmanager
async def lifespan(_app: FastAPI):
    global engine
    engine = PhysForgeComputeEngine(ROOT_DIR)
    print(f"[PhysForge Compute Engine] Ready on {engine.gpu_name} | 2595 SimReady assets | Port 8766", flush=True)
    yield


app = FastAPI(title="PhysForge CAE Multiphysics Compute Engine", lifespan=lifespan)
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])


@app.get("/api/health")
def health():
    assert engine is not None
    # Load saved metrics for all built-in solvers
    metrics = {}
    for key in ("fluid_ns3d", "thermal_3d", "structural_fem3d"):
        mp = ROOT_DIR / "checkpoints" / key / "metrics.json"
        if mp.exists():
            metrics[key] = json.loads(mp.read_text(encoding="utf-8"))
    return JSONResponse({
        "status": "ok",
        "engine": "PhysForge CAE Compute Engine v1.0",
        "gpu": engine.gpu_name,
        "simready_total": len(engine.registry.simready_catalog),
        "cached_sdfs": sorted(list(engine.geom.mesh_sdfs.keys())),
        "thermal_ai_ready": engine.thermal.model is not None,
        "structural_ai_ready": engine.structural.model is not None,
        "custom_solvers": engine.registry.list_custom_solvers(),
        "equation_presets": EQUATION_PRESETS,
        "materials": MATERIAL_PRESETS,
        "fluids": FLUID_PRESETS,
        "metrics": metrics,
    })


@app.post("/api/solve")
async def api_solve(request: Request):
    assert engine is not None
    payload = await request.json()
    packet = engine.solve(payload)
    return Response(content=packet, media_type="application/octet-stream")


@app.post("/api/benchmark/duel")
async def api_duel(request: Request):
    assert engine is not None
    payload = await request.json()
    return JSONResponse(engine.benchmark_duel(payload))


@app.get("/api/assets/curated")
def api_curated():
    assert engine is not None
    return JSONResponse({"items": engine.registry.list_curated_assets(), "total": len(engine.registry.simready_catalog)})


@app.get("/api/assets/search")
def api_search(q: str = Query(default="", max_length=100), limit: int = Query(default=30, ge=1, le=60)):
    assert engine is not None
    return JSONResponse({"items": engine.registry.search_simready(q, limit), "total": len(engine.registry.simready_catalog)})


@app.get("/api/assets/glb/{asset_id}")
def api_glb(asset_id: str):
    assert engine is not None
    try:
        path = engine.registry.ensure_glb_local(asset_id)
    except Exception as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return FileResponse(path, media_type="model/gltf-binary")


@app.post("/api/assets/register_mesh")
async def api_register_mesh(request: Request, asset: str = Query(...)):
    assert engine is not None
    if not re.fullmatch(r"[a-zA-Z0-9_\-\.]+", asset):
        raise HTTPException(status_code=400, detail="Invalid asset id")
    raw = await request.body()
    if len(raw) < 48 or len(raw) % 12 != 0:
        raise HTTPException(status_code=400, detail="Expected packed Float32 XYZ array")
    pts = np.frombuffer(raw, dtype=np.float32).reshape(-1, 3).copy()
    return JSONResponse(engine.geom.register_mesh_points(asset, pts))


@app.post("/api/equation/validate")
async def api_equation_validate(request: Request):
    payload = await request.json()
    try:
        compiled = CompiledPDE(payload.get("equation", ""), payload.get("params", {}))
        return JSONResponse({"ok": True, **compiled.summary()})
    except Exception as exc:
        return JSONResponse({"ok": False, "error": str(exc)}, status_code=400)


@app.post("/api/equation/train")
async def api_equation_train(request: Request):
    assert engine is not None
    payload = await request.json()
    try:
        status = engine.trainer.start_equation_training(payload)
        return JSONResponse(status)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/api/trainer/status")
def api_trainer_status():
    assert engine is not None
    return JSONResponse(engine.trainer.get_status())


@app.post("/api/trainer/stop")
def api_trainer_stop():
    assert engine is not None
    engine.trainer.stop()
    return JSONResponse({"ok": True})


@app.get("/api/solvers/custom")
def api_custom_solvers():
    assert engine is not None
    return JSONResponse({"items": engine.registry.list_custom_solvers()})


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="127.0.0.1", port=8766, log_level="warning")
