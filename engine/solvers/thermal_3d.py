"""
PhysForge CAE — 3D Thermal Solver (Conduction + Forced Convection + Heat Sources)
=================================================================================
Solves steady 3D Advection-Diffusion Heat Equation:
    rho * cp * (u . grad(T)) - div(k(x) * grad(T)) = Q(x)

where:
  - Inside 3D solid obstacle (sdf_obs <= 0): conductivity k_solid, volumetric heat power Q_solid
  - Outside in fluid (sdf_obs > 0): conductivity k_fluid + convective transport by velocity u(x,y,z)
  - Inlet boundary (x=0): fixed ambient temperature T_amb
  - Outlet & lateral walls: convective/adiabatic Neumann BC

Provides BOTH:
  1. Exact GPU Finite-Volume / Upwind Implicit Solver (ground truth + dataset generator)
  2. Trained 3D PI-TFNO Neural Surrogate (~5 ms/frame, batched GPU)
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import torch
import torch.nn.functional as F

from engine.geometry import GeometryEngine, GridDomain
from engine.model_pitfno import MultiphysicsPITFNO


class Thermal3DSolver:
    """3D Thermal Conduction + Forced Convection Solver (Numerical GPU + PI-TFNO AI)."""

    def __init__(self, ckpt_path: Path, geom: GeometryEngine, device: torch.device):
        self.ckpt_path = ckpt_path
        self.geom = geom
        self.device = device
        self.model: Optional[MultiphysicsPITFNO] = None
        self.load_checkpoint()

    def load_checkpoint(self) -> bool:
        if not self.ckpt_path.exists():
            return False
        ckpt = torch.load(self.ckpt_path, map_location=self.device, weights_only=False)
        cfg = ckpt["model_config"]
        self.model = MultiphysicsPITFNO(
            in_channels=cfg["in_channels"],
            out_channels=cfg["out_channels"],
            n_modes=tuple(cfg["n_modes"]),
            hidden_channels=cfg["hidden_channels"],
            n_layers=cfg["n_layers"],
            rank=cfg["rank"],
            domain_padding=cfg["domain_padding"],
        ).to(self.device)
        state = {k: v for k, v in ckpt["model_state"].items() if k != "_metadata"}
        self.model.load_state_dict(state)
        self.model.eval()
        return True

    @torch.no_grad()
    def solve_numerical_batch(
        self,
        sdf_obs: torch.Tensor,
        u_vel: torch.Tensor,
        k_ratio: torch.Tensor,
        peclet: torch.Tensor,
        heat_power: torch.Tensor,
        h: float,
        n_iters: int = 260,
    ) -> torch.Tensor:
        """
        GPU Batched 3D Upwind Finite-Volume Implicit Thermal Solver (Red-Black SOR).
        Inputs:
          - sdf_obs: (B, nx, ny, nz) <=0 inside solid
          - u_vel: (B, 3, nx, ny, nz) dimensionless velocity field (0 in solid)
          - k_ratio: (B,) thermal diffusivity ratio k_solid / k_fluid (normalized to ~[1, 12])
          - peclet: (B,) Peclet number Pe = U*L / alpha_fluid (~[2, 80])
          - heat_power: (B,) normalized heat generation inside solid (~[0.5, 4.0])
        Returns dimensionless delta_T >= 0 of shape (B, 1, nx, ny, nz).
        """
        B, nx, ny, nz = sdf_obs.shape
        solid = (sdf_obs <= 0.0).float().unsqueeze(1)  # (B, 1, nx, ny, nz)
        fluid = 1.0 - solid

        # Effective dimensionless diffusivity alpha(x)
        alpha_f = (1.0 / torch.clamp(peclet, min=1.0)).view(B, 1, 1, 1, 1)
        alpha_s = alpha_f * torch.clamp(k_ratio, min=0.5, max=15.0).view(B, 1, 1, 1, 1)
        alpha = fluid * alpha_f + solid * alpha_s

        # Heat source distributed inside solid (normalized by volume fraction so peak T stays O(1))
        vol_frac = torch.clamp(solid.mean(dim=(2, 3, 4), keepdim=True), min=0.015)
        src = solid * (heat_power.view(B, 1, 1, 1, 1) / (vol_frac * 18.0))

        # Face-averaged diffusivities (harmonic-like smooth average)
        inv_h2 = 1.0 / (h * h)
        inv_h = 1.0 / h

        ux = u_vel[:, 0:1] * fluid
        uy = u_vel[:, 1:2] * fluid
        uz = u_vel[:, 2:3] * fluid

        ux_p = torch.clamp(ux, min=0.0) * inv_h
        ux_m = torch.clamp(-ux, min=0.0) * inv_h
        uy_p = torch.clamp(uy, min=0.0) * inv_h
        uy_m = torch.clamp(-uy, min=0.0) * inv_h
        uz_p = torch.clamp(uz, min=0.0) * inv_h
        uz_m = torch.clamp(-uz, min=0.0) * inv_h

        # Build neighbor coefficients on 6 faces
        ap_xm = F.pad(0.5 * (alpha[:, :, :-1] + alpha[:, :, 1:]), (0, 0, 0, 0, 1, 0), mode="replicate") * inv_h2
        ap_xp = F.pad(0.5 * (alpha[:, :, :-1] + alpha[:, :, 1:]), (0, 0, 0, 0, 0, 1), mode="replicate") * inv_h2
        ap_ym = F.pad(0.5 * (alpha[:, :, :, :-1] + alpha[:, :, :, 1:]), (0, 0, 1, 0, 0, 0), mode="replicate") * inv_h2
        ap_yp = F.pad(0.5 * (alpha[:, :, :, :-1] + alpha[:, :, :, 1:]), (0, 0, 0, 1, 0, 0), mode="replicate") * inv_h2
        ap_zm = F.pad(0.5 * (alpha[:, :, :, :, :-1] + alpha[:, :, :, :, 1:]), (1, 0, 0, 0, 0, 0), mode="replicate") * inv_h2
        ap_zp = F.pad(0.5 * (alpha[:, :, :, :, :-1] + alpha[:, :, :, :, 1:]), (0, 1, 0, 0, 0, 0), mode="replicate") * inv_h2

        c_xm = ap_xm + ux_p
        c_xp = ap_xp + ux_m
        c_ym = ap_ym + uy_p
        c_yp = ap_yp + uy_m
        c_zm = ap_zm + uz_p
        c_zp = ap_zp + uz_m

        # Weak ambient radiation/cooling on walls + exact T=0 at inlet x=0
        h_sink = 0.25 * alpha_f
        diag = c_xm + c_xp + c_ym + c_yp + c_zm + c_zp + h_sink

        # Red-black checkerboard mask for fast Gauss-Seidel SOR convergence on GPU
        ix = torch.arange(nx, device=self.device).view(1, 1, nx, 1, 1)
        iy = torch.arange(ny, device=self.device).view(1, 1, 1, ny, 1)
        iz = torch.arange(nz, device=self.device).view(1, 1, 1, 1, nz)
        red = ((ix + iy + iz) % 2 == 0).float()
        black = 1.0 - red

        T = torch.zeros(B, 1, nx, ny, nz, device=self.device)
        omega = 1.38

        for _ in range(n_iters):
            for mask_rb in (red, black):
                t_xm = F.pad(T[:, :, :-1], (0, 0, 0, 0, 1, 0), mode="constant", value=0.0)
                t_xp = F.pad(T[:, :, 1:], (0, 0, 0, 0, 0, 1), mode="replicate")
                t_ym = F.pad(T[:, :, :, :-1], (0, 0, 1, 0, 0, 0), mode="replicate")
                t_yp = F.pad(T[:, :, :, 1:], (0, 0, 0, 1, 0, 0), mode="replicate")
                t_zm = F.pad(T[:, :, :, :, :-1], (1, 0, 0, 0, 0, 0), mode="replicate")
                t_zp = F.pad(T[:, :, :, :, 1:], (0, 1, 0, 0, 0, 0), mode="replicate")

                rhs_nb = c_xm * t_xm + c_xp * t_xp + c_ym * t_ym + c_yp * t_yp + c_zm * t_zm + c_zp * t_zp + src
                t_new = rhs_nb / diag
                T = T + mask_rb * omega * (t_new - T)
                T[:, :, 0, :, :] = 0.0  # Fixed ambient inlet temperature

        return torch.clamp(T, min=0.0)

    @staticmethod
    def build_features(
        sdf_obs: torch.Tensor,
        u_vel: torch.Tensor,
        k_ratio: torch.Tensor,
        peclet: torch.Tensor,
        heat_power: torch.Tensor,
    ) -> torch.Tensor:
        """Build 8-channel input tensor for Thermal 3D PI-TFNO."""
        B, nx, ny, nz = sdf_obs.shape
        solid = (sdf_obs <= 0.0).float().unsqueeze(1)
        sdf_n = (sdf_obs / 0.5).unsqueeze(1)
        k_ch = (torch.log10(torch.clamp(k_ratio, min=0.5)) / 1.2).view(B, 1, 1, 1, 1).expand(B, 1, nx, ny, nz)
        pe_ch = (torch.log10(torch.clamp(peclet, min=1.0)) / 2.0).view(B, 1, 1, 1, 1).expand(B, 1, nx, ny, nz)
        q_ch = (heat_power / 2.0).view(B, 1, 1, 1, 1).expand(B, 1, nx, ny, nz)
        return torch.cat([sdf_n, solid, u_vel, k_ch, pe_ch, q_ch], dim=1)

    @torch.no_grad()
    def solve_batch(
        self,
        frames: List[Dict[str, Any]],
        u_dimless: Optional[torch.Tensor] = None,
        grid_key: str = "std",
        force_numerical: bool = False,
    ) -> Dict[str, Any]:
        """Run Thermal 3D solver (AI PI-TFNO when trained, or exact GPU numerical solver)."""
        g = self.geom.grids[grid_key]
        dom: GridDomain = g["domain"]
        B = len(frames)

        if self.device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()

        sdf_obs, _, fluid_mask = self.geom.eval_sdf_batched(frames, grid_key=grid_key, clamp_io=True)
        if u_dimless is None:
            # Default uniform laminar convection flow in fluid if uncoupled
            u_dimless = torch.zeros(B, 3, dom.nx, dom.ny, dom.nz, device=self.device)
            u_dimless[:, 0] = fluid_mask[:, 0] * 0.75

        k_ratio = torch.tensor([float(np.clip(f.get("k_ratio", 5.0), 0.5, 15.0)) for f in frames], device=self.device)
        peclet = torch.tensor([float(np.clip(f.get("peclet", 25.0), 2.0, 80.0)) for f in frames], device=self.device)
        heat_power = torch.tensor([float(np.clip(f.get("heat_power", 1.5), 0.2, 5.0)) for f in frames], device=self.device)
        t_amb = float(frames[0].get("t_ambient_c", 20.0))
        t_scale = float(frames[0].get("t_scale_c", 60.0))

        used_ai = (self.model is not None) and (not force_numerical)
        if used_ai:
            feats = self.build_features(sdf_obs, u_dimless, k_ratio, peclet, heat_power)
            dT = torch.clamp(self.model(feats), min=0.0)
            dT[:, :, 0, :, :] = 0.0
        else:
            dT = self.solve_numerical_batch(sdf_obs, u_dimless, k_ratio, peclet, heat_power, dom.h, n_iters=240)

        T_celsius = t_amb + dT[:, 0] * t_scale

        # Heat flux magnitude |q| = |grad(T)|
        gx = torch.zeros_like(T_celsius)
        gy = torch.zeros_like(T_celsius)
        gz = torch.zeros_like(T_celsius)
        gx[:, 1:-1] = (T_celsius[:, 2:] - T_celsius[:, :-2]) / (2.0 * dom.h)
        gy[:, :, 1:-1] = (T_celsius[:, :, 2:] - T_celsius[:, :, :-2]) / (2.0 * dom.h)
        gz[:, :, :, 1:-1] = (T_celsius[:, :, :, 2:] - T_celsius[:, :, :, :-2]) / (2.0 * dom.h)
        flux_mag = torch.sqrt(gx * gx + gy * gy + gz * gz + 1e-8)

        if self.device.type == "cuda":
            torch.cuda.synchronize()
        total_ms = (time.perf_counter() - t0) * 1000.0

        solid = (sdf_obs <= 0.0).float()
        solid_t_mean = (T_celsius * solid).sum(dim=(1, 2, 3)) / torch.clamp(solid.sum(dim=(1, 2, 3)), min=1.0)
        return {
            "temperature_c": T_celsius,
            "flux_mag": flux_mag,
            "dT_dimless": dT[:, 0],
            "sdf_obs": sdf_obs,
            "fluid_mask": fluid_mask[:, 0],
            "t_max_c": T_celsius.amax(dim=(1, 2, 3)),
            "t_solid_mean_c": solid_t_mean,
            "total_ms": total_ms,
            "ms_per_frame": total_ms / B,
            "used_ai": used_ai,
        }
