"""
PhysForge CAE — General-Purpose 3D Multiphysics PI-TFNO Architecture
====================================================================
Resolution-invariant 3D Tucker-Factorized Fourier Neural Operator supporting
arbitrary input/output physics channels (Fluid, Thermal, Structural Elasticity,
and user-defined Equation Studio PDEs).
"""

from __future__ import annotations

from typing import List, Tuple

import torch
import torch.nn as nn
from neuralop.models import TFNO


class MultiphysicsPITFNO(nn.Module):
    """Generic 3D PI-TFNO: maps (B, in_channels, nx, ny, nz) -> (B, out_channels, nx, ny, nz)."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        n_modes: Tuple[int, int, int] = (14, 10, 10),
        hidden_channels: int = 44,
        n_layers: int = 4,
        rank: float = 0.14,
        domain_padding: float = 0.125,
    ):
        super().__init__()
        self.config = {
            "in_channels": in_channels,
            "out_channels": out_channels,
            "n_modes": list(n_modes),
            "hidden_channels": hidden_channels,
            "n_layers": n_layers,
            "rank": rank,
            "domain_padding": domain_padding,
        }
        self.fno = TFNO(
            n_modes=n_modes,
            hidden_channels=hidden_channels,
            in_channels=in_channels + 3,  # +3 normalized 3D coordinates (x, y, z)
            out_channels=out_channels,
            n_layers=n_layers,
            factorization="tucker",
            rank=rank,
            domain_padding=[domain_padding, 0.0, 0.0],
        )
        self.register_buffer("out_scale", torch.ones(1, out_channels, 1, 1, 1))
        self.register_buffer("out_bias", torch.zeros(1, out_channels, 1, 1, 1))

    def set_output_stats(self, targets: torch.Tensor, active_mask: torch.Tensor | None = None) -> None:
        B, C, nx, ny, nz = targets.shape
        scales = []
        biases = []
        for c in range(C):
            vals = targets[:, c][active_mask[:, 0] > 0.5] if active_mask is not None else targets[:, c].reshape(-1)
            if vals.numel() == 0:
                scales.append(1.0)
                biases.append(0.0)
            else:
                rms = torch.sqrt((vals ** 2).mean() + 1e-8).item()
                scales.append(max(rms, 1e-5))
                biases.append(0.0)
        self.out_scale.copy_(torch.tensor(scales, dtype=torch.float32, device=self.out_scale.device).view(1, C, 1, 1, 1))
        self.out_bias.copy_(torch.tensor(biases, dtype=torch.float32, device=self.out_bias.device).view(1, C, 1, 1, 1))

    def forward(self, features: torch.Tensor, hard_mask: torch.Tensor | None = None) -> torch.Tensor:
        """
        features: (B, in_channels, nx, ny, nz)
        hard_mask: optional (B, 1, nx, ny, nz) multiplied onto output for exact zero BC
        """
        B, _, nx, ny, nz = features.shape
        xs = torch.linspace(0.0, 1.0, nx, device=features.device, dtype=features.dtype)
        ys = torch.linspace(0.0, 1.0, ny, device=features.device, dtype=features.dtype)
        zs = torch.linspace(0.0, 1.0, nz, device=features.device, dtype=features.dtype)
        X, Y, Z = torch.meshgrid(xs, ys, zs, indexing="ij")
        coords = torch.stack([X, Y, Z], dim=0).unsqueeze(0).expand(B, 3, nx, ny, nz)
        inp = torch.cat([features, coords], dim=1).contiguous()
        out = self.fno(inp) * self.out_scale + self.out_bias
        if hard_mask is not None:
            out = out * hard_mask
        return out

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


class Water3DPITFNO(nn.Module):
    """Legacy checkpoint-compatible wrapper for our pre-trained Fluid Navier-Stokes 3D PI-TFNO."""

    def __init__(
        self,
        n_modes: Tuple[int, int, int] = (16, 12, 12),
        hidden_channels: int = 56,
        n_layers: int = 4,
        rank: float = 0.12,
        domain_padding: float = 0.125,
    ):
        super().__init__()
        self.config = {
            "n_modes": list(n_modes),
            "hidden_channels": hidden_channels,
            "n_layers": n_layers,
            "rank": rank,
            "domain_padding": domain_padding,
        }
        self.fno = TFNO(
            n_modes=n_modes,
            hidden_channels=hidden_channels,
            in_channels=6,
            out_channels=4,
            n_layers=n_layers,
            factorization="tucker",
            rank=rank,
            domain_padding=[domain_padding, 0.0, 0.0],
        )
        self.register_buffer("out_scale", torch.ones(1, 4, 1, 1, 1))
        self.register_buffer("out_bias", torch.zeros(1, 4, 1, 1, 1))

    @staticmethod
    def build_input_tensor(sdf: torch.Tensor, fluid_mask: torch.Tensor, re: torch.Tensor) -> torch.Tensor:
        B, _, nx, ny, nz = sdf.shape
        sdf_norm = sdf / 0.5
        log_re = ((torch.log10(re) - 2.0) / 0.5).view(B, 1, 1, 1, 1).expand(B, 1, nx, ny, nz)
        xs = torch.linspace(0.0, 1.0, nx, device=sdf.device, dtype=sdf.dtype)
        ys = torch.linspace(0.0, 1.0, ny, device=sdf.device, dtype=sdf.dtype)
        zs = torch.linspace(0.0, 1.0, nz, device=sdf.device, dtype=sdf.dtype)
        X, Y, Z = torch.meshgrid(xs, ys, zs, indexing="ij")
        coords = torch.stack([X, Y, Z], dim=0).unsqueeze(0).expand(B, 3, nx, ny, nz)
        return torch.cat([sdf_norm, fluid_mask, log_re, coords], dim=1).contiguous()

    def forward(self, sdf: torch.Tensor, fluid_mask: torch.Tensor, re: torch.Tensor) -> torch.Tensor:
        x = self.build_input_tensor(sdf, fluid_mask, re)
        return (self.fno(x) * self.out_scale + self.out_bias) * fluid_mask

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
