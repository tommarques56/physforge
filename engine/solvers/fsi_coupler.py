"""
PhysForge CAE — 3-Way Multiphysics FSI + Thermal Coupler
========================================================
Couples all 3 physical domains in real time (~20 ms total on GPU!):
  1. Fluid Dynamics (Wind or Water Navier-Stokes 3D) -> velocity u, pressure p, surface tractions
  2. Structural Mechanics (3D Elasticity)            -> pressure loads bend/flex the 3D object + Von Mises stress
  3. Conjugate Thermal (3D Conduction + Convection)  -> fluid velocity u cools the heated 3D object!
"""

from __future__ import annotations

import time
from typing import Any, Dict, List

import torch

from engine.solvers.fluid_ns3d import FluidNS3DSolver
from engine.solvers.structural_fem3d import StructuralFEM3DSolver
from engine.solvers.thermal_3d import Thermal3DSolver


class MultiphysicsFSICoupler:
    """Orchestrates coupled Fluid -> Structural Flexion + Forced Thermal Convection."""

    def __init__(
        self,
        fluid: FluidNS3DSolver,
        thermal: Thermal3DSolver,
        structural: StructuralFEM3DSolver,
    ):
        self.fluid = fluid
        self.thermal = thermal
        self.structural = structural

    @torch.no_grad()
    def solve_coupled_batch(
        self,
        frames: List[Dict[str, Any]],
        grid_key: str = "std",
    ) -> Dict[str, Any]:
        t0 = time.perf_counter()

        # 1. Fluid (Wind or Water) -> velocity field & surface pressure tractions
        fl = self.fluid.solve_ai_batch(frames, grid_key=grid_key)

        # 2. Structural FSI -> wind/water pressure tractions + user external force -> 3D flexion & Von Mises
        st = self.structural.solve_batch(
            frames,
            external_traction=fl["traction_xyz"],
            grid_key=grid_key,
        )

        # 3. Conjugate Forced Thermal Convection -> fluid velocity cools the heated 3D object
        th = self.thermal.solve_batch(
            frames,
            u_dimless=fl["u_dimless"],
            grid_key=grid_key,
        )

        total_ms = (time.perf_counter() - t0) * 1000.0
        B = len(frames)
        return {
            "fluid": fl,
            "structural": st,
            "thermal": th,
            "total_ms": total_ms,
            "ms_per_frame": total_ms / B,
        }
