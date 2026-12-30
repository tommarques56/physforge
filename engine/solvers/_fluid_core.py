"""
Batched GPU 3D Incompressible Water CFD Solver (Staggered MAC Grid)
===================================================================
Solves the 3D incompressible Navier-Stokes equations in a rectangular water duct
with arbitrary 3D solid obstacles represented by analytical Signed Distance Fields (SDF):

    du/dt + (u . grad) u = -grad(p) + (1/Re) * laplacian(u)
    div(u) = 0

Key numerical properties:
  - Staggered MAC grid (u on x-faces, v on y-faces, w on z-faces, p at cell centers):
    eliminates pressure checkerboarding and enforces discrete div(u) = 0 to ~1e-5.
  - MacCormack (2nd-order) semi-Lagrangian advection with min/max clamping for stability.
  - Implicit viscous diffusion via Red-Black Gauss-Seidel (unconditionally stable).
  - Exact face-masked 3D Pressure Poisson projection solved via warm-started
    Jacobi-preconditioned Conjugate Gradient (CG) on GPU.
  - Fully batched across B independent 3D geometries simultaneously on AMD ROCm / CUDA.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, Tuple

import torch
import torch.nn.functional as F


@dataclass
class DuctDomain:
    nx: int = 64
    ny: int = 32
    nz: int = 32
    lx: float = 2.0
    ly: float = 1.0
    lz: float = 1.0

    @property
    def h(self) -> float:
        hx = self.lx / self.nx
        hy = self.ly / self.ny
        hz = self.lz / self.nz
        assert abs(hx - hy) < 1e-6 and abs(hy - hz) < 1e-6, (
            f"Uniform cubic cells required: hx={hx}, hy={hy}, hz={hz}"
        )
        return hx


def make_cell_coords(domain: DuctDomain, device: torch.device) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return cell-center coordinate grids (X, Y, Z) each of shape (nx, ny, nz)."""
    h = domain.h
    xs = torch.linspace(0.5 * h, domain.lx - 0.5 * h, domain.nx, device=device)
    ys = torch.linspace(0.5 * h, domain.ly - 0.5 * h, domain.ny, device=device)
    zs = torch.linspace(0.5 * h, domain.lz - 0.5 * h, domain.nz, device=device)
    return torch.meshgrid(xs, ys, zs, indexing="ij")


def sdf_ellipsoid(
    X: torch.Tensor,
    Y: torch.Tensor,
    Z: torch.Tensor,
    center: Tuple[float, float, float],
    radii: Tuple[float, float, float],
    yaw: float = 0.0,
    pitch: float = 0.0,
) -> torch.Tensor:
    """Approximate signed distance to a rotated 3D ellipsoid (positive outside, negative inside)."""
    dx = X - center[0]
    dy = Y - center[1]
    dz = Z - center[2]

    cy, sy = math.cos(yaw), math.sin(yaw)
    cp, sp = math.cos(pitch), math.sin(pitch)

    # Rotate around Z (yaw) then Y (pitch)
    x1 = cy * dx + sy * dy
    y1 = -sy * dx + cy * dy
    z1 = dz

    xr = cp * x1 + sp * z1
    yr = y1
    zr = -sp * x1 + cp * z1

    rx, ry, rz = radii
    k0 = torch.sqrt((xr / rx) ** 2 + (yr / ry) ** 2 + (zr / rz) ** 2 + 1e-12)
    k1 = torch.sqrt((xr / (rx * rx)) ** 2 + (yr / (ry * ry)) ** 2 + (zr / (rz * rz)) ** 2 + 1e-12)
    return k0 * (k0 - 1.0) / k1


def sdf_cylinder(
    X: torch.Tensor,
    Y: torch.Tensor,
    Z: torch.Tensor,
    center: Tuple[float, float, float],
    radius: float,
    half_height: float,
    axis: str = "z",
) -> torch.Tensor:
    """Exact signed distance to an axis-aligned finite 3D cylinder."""
    dx = X - center[0]
    dy = Y - center[1]
    dz = Z - center[2]

    if axis == "z":
        r = torch.sqrt(dx * dx + dy * dy + 1e-12) - radius
        a = torch.abs(dz) - half_height
    elif axis == "y":
        r = torch.sqrt(dx * dx + dz * dz + 1e-12) - radius
        a = torch.abs(dy) - half_height
    else:
        r = torch.sqrt(dy * dy + dz * dz + 1e-12) - radius
        a = torch.abs(dx) - half_height

    outside = torch.sqrt(torch.clamp(r, min=0.0) ** 2 + torch.clamp(a, min=0.0) ** 2)
    inside = torch.clamp(torch.maximum(r, a), max=0.0)
    return outside + inside


def generate_random_geometries(
    batch_size: int,
    domain: DuctDomain,
    device: torch.device,
    seed: int = 42,
    re_range: Tuple[float, float] = (50.0, 250.0),
) -> Dict[str, torch.Tensor]:
    """
    Generate a batch of diverse 3D water-duct obstacles & Reynolds numbers.

    Obstacle families:
      0: Streamlined 3D hydrofoil / ellipsoid hull at random yaw & pitch
      1: Vertical or horizontal 3D cylinder / pillar
      2: Dual-body Venturi pair (two spheres/ellipsoids creating an accelerated jet)
      3: Duct Venturi throat constriction + central bluff body

    Returns dict with:
      - sdf: (B, 1, nx, ny, nz) signed distance to nearest solid (duct wall or obstacle), >0 in fluid
      - fluid_mask: (B, 1, nx, ny, nz) float32 in {0, 1}
      - re: (B,) Reynolds numbers
      - geom_type: (B,) integer family IDs
    """
    gen = torch.Generator(device="cpu").manual_seed(seed)
    X, Y, Z = make_cell_coords(domain, device)

    # Distance to duct walls (y=0, y=ly, z=0, z=lz) — fluid is interior (positive)
    sdf_walls = torch.minimum(
        torch.minimum(Y, domain.ly - Y),
        torch.minimum(Z, domain.lz - Z),
    )

    sdfs = []
    geom_types = []

    def rand_u(lo: float, hi: float) -> float:
        return lo + (hi - lo) * float(torch.rand(1, generator=gen).item())

    for b in range(batch_size):
        gtype = int(torch.randint(0, 4, (1,), generator=gen).item())
        geom_types.append(gtype)

        if gtype == 0:
            # Streamlined 3D hydrofoil / submarine-like ellipsoid hull
            cx = rand_u(0.55, 0.95)
            cy = rand_u(0.32, 0.68)
            cz = rand_u(0.32, 0.68)
            rx = rand_u(0.18, 0.34)
            ry = rand_u(0.10, 0.18)
            rz = rand_u(0.10, 0.20)
            yaw = rand_u(-0.35, 0.35)
            pitch = rand_u(-0.30, 0.30)
            sdf_obs = sdf_ellipsoid(X, Y, Z, (cx, cy, cz), (rx, ry, rz), yaw=yaw, pitch=pitch)

        elif gtype == 1:
            # 3D cylinder / bridge pier (vertical or horizontal)
            axis = "z" if rand_u(0.0, 1.0) > 0.4 else "y"
            cx = rand_u(0.55, 0.95)
            cy = rand_u(0.30, 0.70) if axis == "z" else 0.5
            cz = 0.5 if axis == "z" else rand_u(0.30, 0.70)
            radius = rand_u(0.11, 0.20)
            half_h = rand_u(0.26, 0.55)  # can span full duct or partial submerged pier
            sdf_obs = sdf_cylinder(X, Y, Z, (cx, cy, cz), radius=radius, half_height=half_h, axis=axis)

        elif gtype == 2:
            # Dual-body Venturi pair (accelerating water jet between two 3D bodies)
            cx1 = rand_u(0.52, 0.80)
            cy1 = rand_u(0.25, 0.38)
            cz1 = rand_u(0.32, 0.68)
            r1 = (rand_u(0.12, 0.20), rand_u(0.10, 0.15), rand_u(0.12, 0.18))

            cx2 = cx1 + rand_u(-0.10, 0.28)
            cy2 = rand_u(0.62, 0.75)
            cz2 = rand_u(0.32, 0.68)
            r2 = (rand_u(0.12, 0.20), rand_u(0.10, 0.15), rand_u(0.12, 0.18))

            d1 = sdf_ellipsoid(X, Y, Z, (cx1, cy1, cz1), r1, yaw=rand_u(-0.25, 0.25))
            d2 = sdf_ellipsoid(X, Y, Z, (cx2, cy2, cz2), r2, yaw=rand_u(-0.25, 0.25))
            sdf_obs = torch.minimum(d1, d2)

        else:
            # Smooth pipe bump / nozzle constriction + optional downstream sphere
            cx_bump = rand_u(0.60, 1.00)
            bump_amp = rand_u(0.12, 0.22)
            bump_w = rand_u(0.22, 0.35)
            profile = bump_amp * torch.exp(-((X - cx_bump) / bump_w) ** 2)
            # Symmetric inward wall bump on top & bottom (y-walls)
            sdf_nozzle = torch.minimum(Y - profile, (domain.ly - Y) - profile)
            # Plus a small sphere/ellipsoid in the center or slightly offset
            cx_s = cx_bump + rand_u(-0.12, 0.25)
            cy_s = rand_u(0.40, 0.60)
            cz_s = rand_u(0.35, 0.65)
            r_s = rand_u(0.09, 0.14)
            sdf_body = sdf_ellipsoid(X, Y, Z, (cx_s, cy_s, cz_s), (r_s * 1.2, r_s, r_s))
            sdf_obs = torch.minimum(sdf_nozzle, sdf_body)

        # Combine duct walls and obstacles; keep inlet (x < 0.22) and outlet (x > 1.75) clear
        inlet_outlet_clear = torch.clamp(torch.minimum(X - 0.18, (domain.lx - 0.22) - X), max=0.0)
        sdf_obs_clamped = torch.where(inlet_outlet_clear < 0.0, torch.clamp(sdf_obs, min=0.05), sdf_obs)
        sdf_total = torch.minimum(sdf_walls, sdf_obs_clamped)
        sdfs.append(sdf_total)

    sdf_batch = torch.stack(sdfs, dim=0).unsqueeze(1)  # (B, 1, nx, ny, nz)

    # Fluid mask: strictly inside duct and outside obstacles (keep 1-cell solid wall rim at y/z edges)
    fluid_mask = (sdf_batch > 0.0).float()
    fluid_mask[:, :, :, 0, :] = 0.0
    fluid_mask[:, :, :, -1, :] = 0.0
    fluid_mask[:, :, :, :, 0] = 0.0
    fluid_mask[:, :, :, :, -1] = 0.0

    # Log-uniform Reynolds number sampling
    log_lo, log_hi = math.log10(re_range[0]), math.log10(re_range[1])
    re = torch.pow(10.0, log_lo + (log_hi - log_lo) * torch.rand(batch_size, generator=gen)).to(device)

    return {
        "sdf": sdf_batch,
        "fluid_mask": fluid_mask,
        "re": re,
        "geom_type": torch.tensor(geom_types, dtype=torch.long, device=device),
    }


def make_inlet_profile(domain: DuctDomain, device: torch.device) -> torch.Tensor:
    """
    Smooth laminar 3D rectangular-duct Poiseuille inflow profile on (1, 1, 1, ny, nz).
    Peak speed = 1.0 at duct centerline, 0 at duct walls.
    """
    h = domain.h
    ys = torch.linspace(0.5 * h, domain.ly - 0.5 * h, domain.ny, device=device)
    zs = torch.linspace(0.5 * h, domain.lz - 0.5 * h, domain.nz, device=device)
    Y, Z = torch.meshgrid(ys, zs, indexing="ij")
    # Effective interior spans [h, ly - h] because 1-cell wall rim is solid
    yn = torch.clamp((Y - h) / (domain.ly - 2.0 * h), 0.0, 1.0)
    zn = torch.clamp((Z - h) / (domain.lz - 2.0 * h), 0.0, 1.0)
    prof = 16.0 * yn * (1.0 - yn) * zn * (1.0 - zn)
    prof[0, :] = 0.0
    prof[-1, :] = 0.0
    prof[:, 0] = 0.0
    prof[:, -1] = 0.0
    return prof.view(1, 1, 1, domain.ny, domain.nz)


class WaterCFD3DSolver:
    """Batched GPU 3D Staggered-MAC Incompressible Navier-Stokes Solver."""

    def __init__(self, domain: DuctDomain, device: torch.device):
        self.domain = domain
        self.device = device
        self.h = domain.h
        self.inlet_u = make_inlet_profile(domain, device)

        # Precompute normalized grid coordinates for F.grid_sample (z, y, x order for 5D!)
        nx, ny, nz = domain.nx, domain.ny, domain.nz
        self.base_u = self._make_sample_grid(nx + 1, ny, nz)
        self.base_v = self._make_sample_grid(nx, ny + 1, nz)
        self.base_w = self._make_sample_grid(nx, ny, nz + 1)

        # Precompute Red-Black checkerboards for implicit diffusion
        self.rb_u = self._make_rb_mask(nx + 1, ny, nz)
        self.rb_v = self._make_rb_mask(nx, ny + 1, nz)
        self.rb_w = self._make_rb_mask(nx, ny, nz + 1)

    def _make_sample_grid(self, sx: int, sy: int, sz: int) -> torch.Tensor:
        """Grid of (z_norm, y_norm, x_norm) in [-1, 1] matching F.grid_sample(B,C,D,H,W) with D=x,H=y,W=z."""
        gx = torch.linspace(-1.0, 1.0, sx, device=self.device)
        gy = torch.linspace(-1.0, 1.0, sy, device=self.device)
        gz = torch.linspace(-1.0, 1.0, sz, device=self.device)
        X, Y, Z = torch.meshgrid(gx, gy, gz, indexing="ij")
        # For F.grid_sample on 5D input (N, C, D=X, H=Y, W=Z), grid last dim is (W=Z, H=Y, D=X)
        return torch.stack([Z, Y, X], dim=-1).unsqueeze(0)  # (1, sx, sy, sz, 3)

    def _make_rb_mask(self, sx: int, sy: int, sz: int) -> Tuple[torch.Tensor, torch.Tensor]:
        ix = torch.arange(sx, device=self.device).view(sx, 1, 1)
        iy = torch.arange(sy, device=self.device).view(1, sy, 1)
        iz = torch.arange(sz, device=self.device).view(1, 1, sz)
        parity = (ix + iy + iz) % 2
        red = (parity == 0).float().view(1, 1, sx, sy, sz)
        black = (parity == 1).float().view(1, 1, sx, sy, sz)
        return red, black

    @staticmethod
    def _build_face_masks(fluid: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, Dict[str, torch.Tensor]]:
        """
        From cell-centered fluid mask (B, 1, nx, ny, nz), build open-face masks:
          - u_mask: (B, 1, nx+1, ny, nz)
          - v_mask: (B, 1, nx, ny+1, nz)
          - w_mask: (B, 1, nx, ny, nz+1)
        and Poisson stencil connectivity masks for each cell face.
        """
        B, _, nx, ny, nz = fluid.shape
        device = fluid.device

        # x-faces: inlet (i=0) open where fluid[0]==1; outlet (i=nx) open where fluid[-1]==1
        u_mask = torch.zeros(B, 1, nx + 1, ny, nz, device=device)
        u_mask[:, :, 0, :, :] = fluid[:, :, 0, :, :]
        u_mask[:, :, 1:nx, :, :] = fluid[:, :, :-1, :, :] * fluid[:, :, 1:, :, :]
        u_mask[:, :, nx, :, :] = fluid[:, :, -1, :, :]

        # y-faces: top/bottom walls are closed (0)
        v_mask = torch.zeros(B, 1, nx, ny + 1, nz, device=device)
        v_mask[:, :, :, 1:ny, :] = fluid[:, :, :, :-1, :] * fluid[:, :, :, 1:, :]

        # z-faces: side walls are closed (0)
        w_mask = torch.zeros(B, 1, nx, ny, nz + 1, device=device)
        w_mask[:, :, :, :, 1:nz] = fluid[:, :, :, :, :-1] * fluid[:, :, :, :, 1:]

        # Poisson operator face weights for each cell (i,j,k):
        #   - xm: open to cell (i-1) [at i=0, inlet velocity is prescribed -> Neumann dp/dx=0 -> weight=0!]
        #   - xp: open to cell (i+1) [at i=nx-1, outlet p=0 Dirichlet -> weight=1 where fluid==1!]
        #   - ym, yp, zm, zp: open iff neighbor is fluid (Neumann dp/dn=0 at solids/walls)
        w_xm = torch.zeros_like(fluid)
        w_xm[:, :, 1:, :, :] = fluid[:, :, 1:, :, :] * fluid[:, :, :-1, :, :]

        w_xp = torch.zeros_like(fluid)
        w_xp[:, :, :-1, :, :] = fluid[:, :, :-1, :, :] * fluid[:, :, 1:, :, :]
        w_xp[:, :, -1, :, :] = fluid[:, :, -1, :, :]  # Dirichlet p=0 outside outlet face

        w_ym = torch.zeros_like(fluid)
        w_ym[:, :, :, 1:, :] = fluid[:, :, :, 1:, :] * fluid[:, :, :, :-1, :]

        w_yp = torch.zeros_like(fluid)
        w_yp[:, :, :, :-1, :] = fluid[:, :, :, :-1, :] * fluid[:, :, :, 1:, :]

        w_zm = torch.zeros_like(fluid)
        w_zm[:, :, :, :, 1:] = fluid[:, :, :, :, 1:] * fluid[:, :, :, :, :-1]

        w_zp = torch.zeros_like(fluid)
        w_zp[:, :, :, :, :-1] = fluid[:, :, :, :, :-1] * fluid[:, :, :, :, 1:]

        diag = w_xm + w_xp + w_ym + w_yp + w_zm + w_zp
        inv_diag = torch.where(diag > 0.5, 1.0 / torch.clamp(diag, min=1.0), torch.zeros_like(diag))

        poisson_ops = {
            "w_xm": w_xm,
            "w_xp": w_xp,
            "w_ym": w_ym,
            "w_yp": w_yp,
            "w_zm": w_zm,
            "w_zp": w_zp,
            "diag": diag,
            "inv_diag": inv_diag,
            "fluid": fluid,
        }
        return u_mask, v_mask, w_mask, poisson_ops

    @staticmethod
    def _apply_laplacian(p: torch.Tensor, ops: Dict[str, torch.Tensor]) -> torch.Tensor:
        """Apply SPD discrete negative Laplacian (-h^2 * laplacian(p)) with exact solid-Neumann & outlet-Dirichlet BCs."""
        out = ops["diag"] * p
        out[:, :, 1:, :, :] -= ops["w_xm"][:, :, 1:, :, :] * p[:, :, :-1, :, :]
        out[:, :, :-1, :, :] -= ops["w_xp"][:, :, :-1, :, :] * p[:, :, 1:, :, :]
        out[:, :, :, 1:, :] -= ops["w_ym"][:, :, :, 1:, :] * p[:, :, :, :-1, :]
        out[:, :, :, :-1, :] -= ops["w_yp"][:, :, :, :-1, :] * p[:, :, :, 1:, :]
        out[:, :, :, :, 1:] -= ops["w_zm"][:, :, :, :, 1:] * p[:, :, :, :, :-1]
        out[:, :, :, :, :-1] -= ops["w_zp"][:, :, :, :, :-1] * p[:, :, :, :, 1:]
        return out * ops["fluid"]

    def _solve_poisson_cg(
        self,
        rhs: torch.Tensor,
        p0: torch.Tensor,
        ops: Dict[str, torch.Tensor],
        max_iter: int = 80,
        tol: float = 1e-4,
    ) -> torch.Tensor:
        """Batched Jacobi-preconditioned Conjugate Gradient for A p = rhs."""
        p = p0 * ops["fluid"]
        r = rhs - self._apply_laplacian(p, ops)
        z = ops["inv_diag"] * r
        d = z.clone()
        rz = torch.sum(r * z, dim=(1, 2, 3, 4), keepdim=True)
        rhs_norm = torch.sqrt(torch.sum(rhs * rhs, dim=(1, 2, 3, 4)) + 1e-16)

        for it in range(max_iter):
            Ad = self._apply_laplacian(d, ops)
            dAd = torch.sum(d * Ad, dim=(1, 2, 3, 4), keepdim=True)
            alpha = rz / (dAd + 1e-16)
            p = p + alpha * d
            r = r - alpha * Ad

            if (it + 1) % 8 == 0:
                res_norm = torch.sqrt(torch.sum(r * r, dim=(1, 2, 3, 4)) + 1e-16)
                if torch.max(res_norm / (rhs_norm + 1e-8)).item() < tol:
                    break

            z = ops["inv_diag"] * r
            rz_new = torch.sum(r * z, dim=(1, 2, 3, 4), keepdim=True)
            beta = rz_new / (rz + 1e-16)
            d = z + beta * d
            rz = rz_new

        return p * ops["fluid"]

    def _advect_field(
        self,
        q: torch.Tensor,
        vx: torch.Tensor,
        vy: torch.Tensor,
        vz: torch.Tensor,
        base_grid: torch.Tensor,
        dt: float,
    ) -> torch.Tensor:
        """MacCormack 2nd-order semi-Lagrangian advection with local min/max clamping."""
        B, _, sx, sy, sz = q.shape
        # Convert physical displacement to normalized [-1, 1] grid coordinates
        dx_norm = (dt / self.h) * (2.0 / max(sx - 1, 1))
        dy_norm = (dt / self.h) * (2.0 / max(sy - 1, 1))
        dz_norm = (dt / self.h) * (2.0 / max(sz - 1, 1))

        # Grid last dim is (z, y, x)
        disp = torch.stack([vz * dz_norm, vy * dy_norm, vx * dx_norm], dim=-1).squeeze(1)
        back_grid = base_grid - disp
        fwd_grid = base_grid + disp

        # Forward semi-Lagrangian step
        q_hat = F.grid_sample(q, back_grid, mode="bilinear", padding_mode="border", align_corners=True)
        # Backward error estimate (MacCormack)
        q_back = F.grid_sample(q_hat, fwd_grid, mode="bilinear", padding_mode="border", align_corners=True)
        q_mc = q_hat + 0.5 * (q - q_back)

        # Clamp MacCormack result to local 3x3x3 neighborhood of q_hat to stay monotone & overshoot-free
        q_max = F.max_pool3d(q, kernel_size=3, stride=1, padding=1)
        q_min = -F.max_pool3d(-q, kernel_size=3, stride=1, padding=1)
        # Also allow q_hat itself
        hi = torch.maximum(q_max, q_hat)
        lo = torch.minimum(q_min, q_hat)
        return torch.clamp(q_mc, lo, hi)

    @staticmethod
    def _diffuse_rb(
        q: torch.Tensor,
        mask: torch.Tensor,
        rb: Tuple[torch.Tensor, torch.Tensor],
        alpha: torch.Tensor,
        n_iters: int = 4,
    ) -> torch.Tensor:
        """Implicit diffusion (I - alpha * laplacian_h) q = q0 via Red-Black Gauss-Seidel."""
        rhs = q
        x = q.clone()
        red, black = rb
        inv_denom = 1.0 / (1.0 + 6.0 * alpha)
        for _ in range(n_iters):
            for color in (red, black):
                xp = F.pad(x, (1, 1, 1, 1, 1, 1), mode="replicate")
                nb = (
                    xp[:, :, :-2, 1:-1, 1:-1]
                    + xp[:, :, 2:, 1:-1, 1:-1]
                    + xp[:, :, 1:-1, :-2, 1:-1]
                    + xp[:, :, 1:-1, 2:, 1:-1]
                    + xp[:, :, 1:-1, 1:-1, :-2]
                    + xp[:, :, 1:-1, 1:-1, 2:]
                )
                x_new = (rhs + alpha * nb) * inv_denom
                x = torch.where((color * mask) > 0.5, x_new, x)
        return x * mask

    def _interpolate_vel_to_faces(
        self, u: torch.Tensor, v: torch.Tensor, w: torch.Tensor
    ) -> Tuple[Tuple[torch.Tensor, torch.Tensor, torch.Tensor], ...]:
        """Interpolate staggered MAC (u, v, w) to each face location for advection."""
        # At u-faces (nx+1, ny, nz):
        # v is (nx, ny+1, nz) -> average y to (nx, ny, nz), pad x by replicate to (nx+1, ny, nz)
        vc = 0.5 * (v[:, :, :, :-1, :] + v[:, :, :, 1:, :])
        wc = 0.5 * (w[:, :, :, :, :-1] + w[:, :, :, :, 1:])
        uc = 0.5 * (u[:, :, :-1, :, :] + u[:, :, 1:, :, :])

        v_at_u = F.pad(0.5 * (vc[:, :, :-1, :, :] + vc[:, :, 1:, :, :]), (0, 0, 0, 0, 1, 1), mode="replicate")
        w_at_u = F.pad(0.5 * (wc[:, :, :-1, :, :] + wc[:, :, 1:, :, :]), (0, 0, 0, 0, 1, 1), mode="replicate")

        u_at_v = F.pad(0.5 * (uc[:, :, :, :-1, :] + uc[:, :, :, 1:, :]), (0, 0, 1, 1, 0, 0), mode="replicate")
        w_at_v = F.pad(0.5 * (wc[:, :, :, :-1, :] + wc[:, :, :, 1:, :]), (0, 0, 1, 1, 0, 0), mode="replicate")

        u_at_w = F.pad(0.5 * (uc[:, :, :, :, :-1] + uc[:, :, :, :, 1:]), (1, 1, 0, 0, 0, 0), mode="replicate")
        v_at_w = F.pad(0.5 * (vc[:, :, :, :, :-1] + vc[:, :, :, :, 1:]), (1, 1, 0, 0, 0, 0), mode="replicate")

        return (u, v_at_u, w_at_u), (u_at_v, v, w_at_v), (u_at_w, v_at_w, w)

    def _apply_bc(
        self,
        u: torch.Tensor,
        v: torch.Tensor,
        w: torch.Tensor,
        u_mask: torch.Tensor,
        v_mask: torch.Tensor,
        w_mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        u = u * u_mask
        v = v * v_mask
        w = w * w_mask
        # Prescribed parabolic inflow at x = 0
        u[:, :, 0:1, :, :] = self.inlet_u * u_mask[:, :, 0:1, :, :]
        # Zero-gradient outflow extrapolation on transverse velocities at last cell
        v[:, :, -1, :, :] = v[:, :, -2, :, :] * v_mask[:, :, -1, :, :]
        w[:, :, -1, :, :] = w[:, :, -2, :, :] * w_mask[:, :, -1, :, :]
        return u, v, w

    @torch.no_grad()
    def solve(
        self,
        fluid_mask: torch.Tensor,
        re: torch.Tensor,
        n_steps: int = 240,
        dt: float = 0.015,
        cg_iters: int = 64,
        cg_tol: float = 1e-4,
    ) -> Dict[str, torch.Tensor]:
        """
        Integrate 3D incompressible water flow from rest to a developed quasi-steady state.

        Returns cell-centered tensors:
          - ux, uy, uz, p: each (B, 1, nx, ny, nz)
          - div_rms: (B,) discrete MAC divergence RMS (should be < 1e-3)
          - du_rel: (B,) relative velocity change on final step (steady-state convergence check)
        """
        B, _, nx, ny, nz = fluid_mask.shape
        u_mask, v_mask, w_mask, ops = self._build_face_masks(fluid_mask)

        # Initialize with Poiseuille flow throughout fluid domain (much faster convergence than rest!)
        u = self.inlet_u.expand(B, 1, nx + 1, ny, nz).clone() * u_mask
        v = torch.zeros(B, 1, nx, ny + 1, nz, device=self.device)
        w = torch.zeros(B, 1, nx, ny, nz + 1, device=self.device)
        p = torch.zeros(B, 1, nx, ny, nz, device=self.device)

        # Initial projection so t=0 is already divergence-free around obstacles!
        u, v, w = self._apply_bc(u, v, w, u_mask, v_mask, w_mask)
        div = (
            (u[:, :, 1:, :, :] - u[:, :, :-1, :, :])
            + (v[:, :, :, 1:, :] - v[:, :, :, :-1, :])
            + (w[:, :, :, :, 1:] - w[:, :, :, :, :-1])
        ) * fluid_mask
        rhs = -(self.h / dt) * div
        p = self._solve_poisson_cg(rhs, p, ops, max_iter=120, tol=1e-5)
        u[:, :, 1:nx, :, :] -= (dt / self.h) * (p[:, :, 1:, :, :] - p[:, :, :-1, :, :]) * u_mask[:, :, 1:nx, :, :]
        u[:, :, nx, :, :] -= (dt / self.h) * (0.0 - p[:, :, -1, :, :]) * u_mask[:, :, nx, :, :]
        v[:, :, :, 1:ny, :] -= (dt / self.h) * (p[:, :, :, 1:, :] - p[:, :, :, :-1, :]) * v_mask[:, :, :, 1:ny, :]
        w[:, :, :, :, 1:nz] -= (dt / self.h) * (p[:, :, :, :, 1:] - p[:, :, :, :, :-1]) * w_mask[:, :, :, :, 1:nz]

        # Diffusion coefficient alpha = dt * nu / h^2 = dt / (Re * h^2)
        alpha = (dt / (re.view(B, 1, 1, 1, 1) * (self.h ** 2))).to(self.device)

        u_prev = u.clone()
        for step in range(n_steps):
            if step == n_steps - 1:
                u_prev = u.clone()

            # 1. Advection (MacCormack semi-Lagrangian)
            (uu, vu, wu), (uv, vv, wv), (uw, vw, ww) = self._interpolate_vel_to_faces(u, v, w)
            u_adv = self._advect_field(u, uu, vu, wu, self.base_u, dt)
            v_adv = self._advect_field(v, uv, vv, wv, self.base_v, dt)
            w_adv = self._advect_field(w, uw, vw, ww, self.base_w, dt)
            u_adv, v_adv, w_adv = self._apply_bc(u_adv, v_adv, w_adv, u_mask, v_mask, w_mask)

            # 2. Implicit viscous diffusion
            u_star = self._diffuse_rb(u_adv, u_mask, self.rb_u, alpha, n_iters=4)
            v_star = self._diffuse_rb(v_adv, v_mask, self.rb_v, alpha, n_iters=4)
            w_star = self._diffuse_rb(w_adv, w_mask, self.rb_w, alpha, n_iters=4)
            u_star, v_star, w_star = self._apply_bc(u_star, v_star, w_star, u_mask, v_mask, w_mask)

            # 3. Pressure Poisson projection: (-h^2 * laplacian) p = -(h / dt) * div_h(u*)
            div = (
                (u_star[:, :, 1:, :, :] - u_star[:, :, :-1, :, :])
                + (v_star[:, :, :, 1:, :] - v_star[:, :, :, :-1, :])
                + (w_star[:, :, :, :, 1:] - w_star[:, :, :, :, :-1])
            ) * fluid_mask
            rhs = -(self.h / dt) * div
            # Warm-start from previous p; tighten tolerance on final 15 steps for clean steady pressure
            tol_now = 1e-5 if step >= n_steps - 15 else cg_tol
            iters_now = max(cg_iters, 120) if step >= n_steps - 15 else cg_iters
            p = self._solve_poisson_cg(rhs, p, ops, max_iter=iters_now, tol=tol_now)

            # 4. Velocity correction u^{n+1} = u* - (dt / h) * grad(p)
            u = u_star
            v = v_star
            w = w_star
            u[:, :, 1:nx, :, :] -= (dt / self.h) * (p[:, :, 1:, :, :] - p[:, :, :-1, :, :]) * u_mask[:, :, 1:nx, :, :]
            u[:, :, nx, :, :] -= (dt / self.h) * (0.0 - p[:, :, -1, :, :]) * u_mask[:, :, nx, :, :]
            v[:, :, :, 1:ny, :] -= (dt / self.h) * (p[:, :, :, 1:, :] - p[:, :, :, :-1, :]) * v_mask[:, :, :, 1:ny, :]
            w[:, :, :, :, 1:nz] -= (dt / self.h) * (p[:, :, :, :, 1:] - p[:, :, :, :, :-1]) * w_mask[:, :, :, :, 1:nz]
            u, v, w = self._apply_bc(u, v, w, u_mask, v_mask, w_mask)

        # Measure exact MAC divergence RMS
        final_div = (
            (u[:, :, 1:, :, :] - u[:, :, :-1, :, :])
            + (v[:, :, :, 1:, :] - v[:, :, :, :-1, :])
            + (w[:, :, :, :, 1:] - w[:, :, :, :, :-1])
        ) * fluid_mask / self.h
        fluid_count = torch.clamp(fluid_mask.sum(dim=(1, 2, 3, 4)), min=1.0)
        div_rms = torch.sqrt((final_div ** 2).sum(dim=(1, 2, 3, 4)) / fluid_count)

        du_rel = torch.sqrt(((u - u_prev) ** 2).sum(dim=(1, 2, 3, 4))) / (
            torch.sqrt((u ** 2).sum(dim=(1, 2, 3, 4))) + 1e-8
        )

        # Interpolate staggered velocities to cell centers & apply fluid mask
        ux = 0.5 * (u[:, :, :-1, :, :] + u[:, :, 1:, :, :]) * fluid_mask
        uy = 0.5 * (v[:, :, :, :-1, :] + v[:, :, :, 1:, :]) * fluid_mask
        uz = 0.5 * (w[:, :, :, :, :-1] + w[:, :, :, :, 1:]) * fluid_mask
        p_out = p * fluid_mask

        return {
            "ux": ux,
            "uy": uy,
            "uz": uz,
            "p": p_out,
            "div_rms": div_rms,
            "du_rel": du_rel,
        }
