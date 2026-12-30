"""
PhysForge CAE — Unified 3D Geometry, Mesh-to-SDF & Domain Engine (GPU)
======================================================================
Handles:
  - 3D analytical primitives (beam, plate, hydrofoil, cylinder, sphere, venturi, heatsink, bracket)
  - Arbitrary 3D CAD meshes (.glb/.gltf, .stl, .obj, NVIDIA SimReady 2,595 assets)
  - Watertight GPU 64^3 canonical SDF generation + fast batched F.grid_sample transforms
  - Boundary-condition zone masks (fixed support face, loaded face, heat source, inlet/outlet)
"""

from __future__ import annotations

import math
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from scipy import ndimage

MESH_BASE_EXTENT = 0.44
MESH_SDF_RES = 64
MESH_SDF_HALF_BOX = 0.65


@dataclass(frozen=True)
class GridDomain:
    nx: int = 64
    ny: int = 32
    nz: int = 32
    lx: float = 2.0
    ly: float = 1.0
    lz: float = 1.0

    @property
    def hx(self) -> float:
        return self.lx / self.nx

    @property
    def hy(self) -> float:
        return self.ly / self.ny

    @property
    def hz(self) -> float:
        return self.lz / self.nz

    @property
    def h(self) -> float:
        return self.hx


def make_grid_coords(domain: GridDomain, device: torch.device) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    xs = torch.linspace(0.5 * domain.hx, domain.lx - 0.5 * domain.hx, domain.nx, device=device)
    ys = torch.linspace(0.5 * domain.hy, domain.ly - 0.5 * domain.hy, domain.ny, device=device)
    zs = torch.linspace(0.5 * domain.hz, domain.lz - 0.5 * domain.hz, domain.nz, device=device)
    return torch.meshgrid(xs, ys, zs, indexing="ij")


def _rotate_local(
    dx: torch.Tensor,
    dy: torch.Tensor,
    dz: torch.Tensor,
    yaw: torch.Tensor,
    pitch: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    cyw, syw = torch.cos(yaw), torch.sin(yaw)
    cp, sp = torch.cos(pitch), torch.sin(pitch)
    x1 = cyw * dx + syw * dy
    y1 = -syw * dx + cyw * dy
    z1 = dz
    x2 = cp * x1 - sp * z1
    y2 = y1
    z2 = sp * x1 + cp * z1
    return x2, y2, z2


def sdf_box_batched(
    X: torch.Tensor,
    Y: torch.Tensor,
    Z: torch.Tensor,
    cx: torch.Tensor,
    cy: torch.Tensor,
    cz: torch.Tensor,
    half_ext: Tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    yaw: torch.Tensor,
    pitch: torch.Tensor,
) -> torch.Tensor:
    B = cx.shape[0]
    dx = X.unsqueeze(0) - cx.view(B, 1, 1, 1)
    dy = Y.unsqueeze(0) - cy.view(B, 1, 1, 1)
    dz = Z.unsqueeze(0) - cz.view(B, 1, 1, 1)
    lx, ly, lz = _rotate_local(dx, dy, dz, yaw.view(B, 1, 1, 1), pitch.view(B, 1, 1, 1))
    qx = lx.abs() - half_ext[0].view(B, 1, 1, 1)
    qy = ly.abs() - half_ext[1].view(B, 1, 1, 1)
    qz = lz.abs() - half_ext[2].view(B, 1, 1, 1)
    outside = torch.sqrt(
        torch.clamp(qx, min=0.0) ** 2 + torch.clamp(qy, min=0.0) ** 2 + torch.clamp(qz, min=0.0) ** 2 + 1e-12
    )
    inside = torch.clamp(torch.maximum(qx, torch.maximum(qy, qz)), max=0.0)
    return outside + inside


def sdf_ellipsoid_batched(
    X: torch.Tensor,
    Y: torch.Tensor,
    Z: torch.Tensor,
    cx: torch.Tensor,
    cy: torch.Tensor,
    cz: torch.Tensor,
    radii: Tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    yaw: torch.Tensor,
    pitch: torch.Tensor,
) -> torch.Tensor:
    B = cx.shape[0]
    dx = X.unsqueeze(0) - cx.view(B, 1, 1, 1)
    dy = Y.unsqueeze(0) - cy.view(B, 1, 1, 1)
    dz = Z.unsqueeze(0) - cz.view(B, 1, 1, 1)
    lx, ly, lz = _rotate_local(dx, dy, dz, yaw.view(B, 1, 1, 1), pitch.view(B, 1, 1, 1))
    rx = radii[0].view(B, 1, 1, 1)
    ry = radii[1].view(B, 1, 1, 1)
    rz = radii[2].view(B, 1, 1, 1)
    k0 = torch.sqrt((lx / rx) ** 2 + (ly / ry) ** 2 + (lz / rz) ** 2 + 1e-12)
    k1 = torch.sqrt((lx / (rx * rx)) ** 2 + (ly / (ry * ry)) ** 2 + (lz / (rz * rz)) ** 2 + 1e-12)
    return k0 * (k0 - 1.0) / k1


def sdf_cylinder_batched(
    X: torch.Tensor,
    Y: torch.Tensor,
    Z: torch.Tensor,
    cx: torch.Tensor,
    cy: torch.Tensor,
    cz: torch.Tensor,
    radius: torch.Tensor,
    half_h: torch.Tensor,
    yaw: torch.Tensor,
    pitch: torch.Tensor,
) -> torch.Tensor:
    B = cx.shape[0]
    dx = X.unsqueeze(0) - cx.view(B, 1, 1, 1)
    dy = Y.unsqueeze(0) - cy.view(B, 1, 1, 1)
    dz = Z.unsqueeze(0) - cz.view(B, 1, 1, 1)
    lx, ly, lz = _rotate_local(dx, dy, dz, yaw.view(B, 1, 1, 1), pitch.view(B, 1, 1, 1))
    dr = torch.sqrt(lx * lx + ly * ly + 1e-12) - radius.view(B, 1, 1, 1)
    dh = lz.abs() - half_h.view(B, 1, 1, 1)
    out = torch.sqrt(torch.clamp(dr, min=0.0) ** 2 + torch.clamp(dh, min=0.0) ** 2 + 1e-12)
    ins = torch.clamp(torch.maximum(dr, dh), max=0.0)
    return out + ins


class GeometryEngine:
    """Manages canonical 3D mesh SDFs in VRAM and computes batched SDFs on GPU."""

    def __init__(self, models_dir: Path, device: torch.device):
        self.models_dir = models_dir
        self.models_dir.mkdir(parents=True, exist_ok=True)
        self.device = device

        # Precompute grids for standard (64x32x32) and HD (128x64x64) + cubic structural (32x32x32)
        self.grids: Dict[str, Dict[str, Any]] = {}
        for key, dims in [
            ("std", (64, 32, 32, 2.0, 1.0, 1.0)),
            ("hd", (128, 64, 64, 2.0, 1.0, 1.0)),
            ("struct", (48, 24, 24, 2.0, 1.0, 1.0)),
        ]:
            dom = GridDomain(*dims)
            X, Y, Z = make_grid_coords(dom, device)
            sdf_walls = torch.minimum(torch.minimum(Y, dom.ly - Y), torch.minimum(Z, dom.lz - Z))
            io_clear = torch.clamp(torch.minimum(X - 0.16, (dom.lx - 0.20) - X), max=0.0)
            self.grids[key] = {
                "domain": dom,
                "X": X,
                "Y": Y,
                "Z": Z,
                "sdf_walls": sdf_walls,
                "io_clear": io_clear,
            }

        lin = torch.linspace(-MESH_SDF_HALF_BOX, MESH_SDF_HALF_BOX, MESH_SDF_RES, device=device)
        gx, gy, gz = torch.meshgrid(lin, lin, lin, indexing="ij")
        self._canonical_pts = torch.stack([gx, gy, gz], dim=-1).reshape(-1, 3)

        self.mesh_sdfs: Dict[str, torch.Tensor] = {}
        self._load_cached_sdfs()

    def _load_cached_sdfs(self) -> None:
        for npy_path in self.models_dir.glob("*.sdf.npy"):
            asset_id = npy_path.name[:-8]
            try:
                arr = np.load(npy_path).astype(np.float32)
                if arr.shape == (MESH_SDF_RES, MESH_SDF_RES, MESH_SDF_RES):
                    t = torch.from_numpy(arr).permute(2, 1, 0).contiguous().unsqueeze(0).unsqueeze(0).to(self.device)
                    self.mesh_sdfs[asset_id] = t
            except Exception as exc:
                print(f"[Geometry] Failed loading SDF {npy_path.name}: {exc}", flush=True)

    @torch.no_grad()
    def register_mesh_points(self, asset_id: str, points_xyz: np.ndarray) -> Dict[str, Any]:
        """Build watertight 64^3 canonical SDF on GPU from surface point cloud in [-0.5, 0.5]^3."""
        t0 = time.perf_counter()
        if points_xyz.ndim != 2 or points_xyz.shape[1] != 3 or len(points_xyz) < 16:
            raise ValueError("Invalid surface point cloud")

        if len(points_xyz) > 8192:
            idx = np.linspace(0, len(points_xyz) - 1, 8192, dtype=np.int64)
            points_xyz = points_xyz[idx]

        pts = torch.from_numpy(points_xyz.astype(np.float32)).to(self.device)
        grid = self._canonical_pts
        n_vox = grid.shape[0]
        min_d = torch.full((n_vox,), 1e9, device=self.device, dtype=torch.float32)

        chunk = 16384
        for start in range(0, n_vox, chunk):
            end = min(start + chunk, n_vox)
            min_d[start:end] = torch.cdist(grid[start:end], pts, p=2.0).min(dim=1).values

        if self.device.type == "cuda":
            torch.cuda.synchronize()

        udf = min_d.reshape(MESH_SDF_RES, MESH_SDF_RES, MESH_SDF_RES).cpu().numpy()
        voxel_size = (2.0 * MESH_SDF_HALF_BOX) / (MESH_SDF_RES - 1)

        shell = udf <= (voxel_size * 1.65)
        closed_shell = ndimage.binary_closing(shell, iterations=3)
        solid = ndimage.binary_fill_holes(closed_shell)
        solid_x = np.stack([ndimage.binary_fill_holes(solid[i, :, :]) for i in range(MESH_SDF_RES)], axis=0)
        solid_y = np.stack([ndimage.binary_fill_holes(solid[:, j, :]) for j in range(MESH_SDF_RES)], axis=1)
        solid_z = np.stack([ndimage.binary_fill_holes(solid[:, :, k]) for k in range(MESH_SDF_RES)], axis=2)
        solid = solid | ((solid_x.astype(np.int8) + solid_y.astype(np.int8) + solid_z.astype(np.int8)) >= 2)
        solid = ndimage.binary_dilation(solid, iterations=1)

        dist_out = ndimage.distance_transform_edt(~solid) * voxel_size
        dist_in = ndimage.distance_transform_edt(solid) * voxel_size
        sdf = (dist_out - dist_in).astype(np.float32)

        safe_id = re.sub(r"[^a-zA-Z0-9_\-]", "_", asset_id)
        np.save(self.models_dir / f"{safe_id}.sdf.npy", sdf)
        vol = torch.from_numpy(sdf).permute(2, 1, 0).contiguous().unsqueeze(0).unsqueeze(0).to(self.device)
        self.mesh_sdfs[asset_id] = vol

        build_ms = (time.perf_counter() - t0) * 1000.0
        return {
            "asset": asset_id,
            "build_ms": round(build_ms, 1),
            "solid_pct": round(float(solid.mean() * 100.0), 2),
        }

    def eval_sdf_batched(
        self,
        frames: List[Dict[str, Any]],
        grid_key: str = "std",
        clamp_io: bool = True,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Evaluate batched obstacle SDF for B geometries on GPU.
        Returns:
          - sdf_obs: (B, nx, ny, nz) obstacle SDF (>0 outside, <0 inside solid)
          - sdf_total: (B, 1, nx, ny, nz) combined duct+obstacle SDF
          - fluid_mask: (B, 1, nx, ny, nz) 1 in fluid, 0 in obstacle/walls
        """
        g = self.grids[grid_key]
        X, Y, Z = g["X"], g["Y"], g["Z"]
        B = len(frames)

        cx = torch.tensor([float(np.clip(f.get("cx", 0.85), 0.25, 1.70)) for f in frames], device=self.device)
        cy = torch.tensor([float(np.clip(f.get("cy", 0.50), 0.14, 0.86)) for f in frames], device=self.device)
        cz = torch.tensor([float(np.clip(f.get("cz", 0.50), 0.14, 0.86)) for f in frames], device=self.device)
        scale = torch.tensor([float(np.clip(f.get("scale", 1.0), 0.45, 1.75)) for f in frames], device=self.device)
        yaw = torch.tensor([float(np.clip(f.get("yaw", 0.0), -3.15, 3.15)) for f in frames], device=self.device)
        pitch = torch.tensor([float(np.clip(f.get("pitch", 0.0), -3.15, 3.15)) for f in frames], device=self.device)

        shapes = [str(f.get("shape", "hydrofoil")) for f in frames]
        first = shapes[0]
        all_same = all(s == first for s in shapes)

        if all_same and first.startswith("mesh:") and first[5:] in self.mesh_sdfs:
            sdf_obs = self._sample_mesh_sdf_batched(first[5:], g, cx, cy, cz, scale, yaw, pitch)
        elif all_same and first == "beam":
            sdf_obs = sdf_box_batched(X, Y, Z, cx, cy, cz, (0.58 * scale, 0.13 * scale, 0.13 * scale), yaw, pitch)
        elif all_same and first == "plate":
            sdf_obs = sdf_box_batched(X, Y, Z, cx, cy, cz, (0.50 * scale, 0.34 * scale, 0.07 * scale), yaw, pitch)
        elif all_same and first == "bracket":
            b1 = sdf_box_batched(X, Y, Z, cx - 0.18 * scale, cy, cz, (0.28 * scale, 0.16 * scale, 0.12 * scale), yaw, pitch)
            b2 = sdf_box_batched(X, Y, Z, cx + 0.12 * scale, cy, cz + 0.14 * scale, (0.12 * scale, 0.16 * scale, 0.24 * scale), yaw, pitch)
            sdf_obs = torch.minimum(b1, b2)
        elif all_same and first == "hydrofoil":
            sdf_obs = sdf_ellipsoid_batched(X, Y, Z, cx, cy, cz, (0.27 * scale, 0.125 * scale, 0.145 * scale), yaw, pitch)
        elif all_same and first == "sphere":
            r = 0.17 * scale
            sdf_obs = sdf_ellipsoid_batched(X, Y, Z, cx, cy, cz, (r, r, r), yaw, pitch)
        elif all_same and first == "cylinder":
            sdf_obs = sdf_cylinder_batched(X, Y, Z, cx, cy, cz, 0.15 * scale, 0.40 * scale, yaw, pitch)
        elif all_same and first == "heatsink":
            base = sdf_box_batched(X, Y, Z, cx, cy, cz - 0.12 * scale, (0.34 * scale, 0.28 * scale, 0.08 * scale), yaw, pitch)
            sdf_obs = base
            for offset in (-0.20, -0.10, 0.0, 0.10, 0.20):
                fin = sdf_box_batched(X, Y, Z, cx, cy + offset * scale, cz + 0.06 * scale, (0.32 * scale, 0.025 * scale, 0.16 * scale), yaw, pitch)
                sdf_obs = torch.minimum(sdf_obs, fin)
        else:
            # Mixed shapes in batch
            items = []
            for i in range(B):
                s_i, _, _ = self.eval_sdf_batched([frames[i]], grid_key=grid_key, clamp_io=False)
                items.append(s_i[0])
            sdf_obs = torch.stack(items, dim=0)

        if clamp_io:
            sdf_obs = torch.where(g["io_clear"].unsqueeze(0) < 0.0, torch.clamp(sdf_obs, min=0.05), sdf_obs)

        sdf_total = torch.minimum(g["sdf_walls"].unsqueeze(0), sdf_obs).unsqueeze(1)
        fluid_mask = (sdf_total > 0.0).float()
        fluid_mask[:, :, :, 0, :] = 0.0
        fluid_mask[:, :, :, -1, :] = 0.0
        fluid_mask[:, :, :, :, 0] = 0.0
        fluid_mask[:, :, :, :, -1] = 0.0
        return sdf_obs, sdf_total, fluid_mask

    def _sample_mesh_sdf_batched(
        self,
        asset_id: str,
        g: Dict[str, Any],
        cx: torch.Tensor,
        cy: torch.Tensor,
        cz: torch.Tensor,
        scale: torch.Tensor,
        yaw: torch.Tensor,
        pitch: torch.Tensor,
    ) -> torch.Tensor:
        vol = self.mesh_sdfs[asset_id]
        X, Y, Z = g["X"], g["Y"], g["Z"]
        B = cx.shape[0]
        dx = X.unsqueeze(0) - cx.view(B, 1, 1, 1)
        dy = Y.unsqueeze(0) - cy.view(B, 1, 1, 1)
        dz = Z.unsqueeze(0) - cz.view(B, 1, 1, 1)
        lx, ly, lz = _rotate_local(dx, dy, dz, yaw.view(B, 1, 1, 1), pitch.view(B, 1, 1, 1))

        phys_scale = (MESH_BASE_EXTENT * scale).view(B, 1, 1, 1)
        lx = lx / phys_scale
        ly = ly / phys_scale
        lz = lz / phys_scale

        sample_grid = torch.stack([lx / MESH_SDF_HALF_BOX, ly / MESH_SDF_HALF_BOX, lz / MESH_SDF_HALF_BOX], dim=-1)
        sdf_local = F.grid_sample(
            vol.expand(B, -1, -1, -1, -1),
            sample_grid,
            mode="bilinear",
            padding_mode="border",
            align_corners=True,
        )[:, 0]

        ox = torch.clamp(lx.abs() - MESH_SDF_HALF_BOX, min=0.0)
        oy = torch.clamp(ly.abs() - MESH_SDF_HALF_BOX, min=0.0)
        oz = torch.clamp(lz.abs() - MESH_SDF_HALF_BOX, min=0.0)
        return (sdf_local + torch.sqrt(ox * ox + oy * oy + oz * oz + 1e-12)) * phys_scale
