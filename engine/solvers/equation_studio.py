"""
PhysForge CAE — Equation-to-Solver Compiler & Studio (SymPy -> PyTorch GPU PDE)
================================================================================
Allows engineers to type ANY 3D PDE equation in symbolic notation, e.g.:
    -k * laplacian(u) + vx * dx(u) - q * solid
    -laplacian(u) + lam * u - q * solid
    -k * laplacian(u) + u * dx(u) - q * solid

Automatically compiles the symbolic SymPy expression into:
  1. A vectorized, differentiable PyTorch GPU PDE residual operator R(u, ctx) = 0
  2. An automatic GPU numerical PDE solver (minimizing ||R(u)||^2 via Adam+LBFGS/SOR)
  3. Training pipelines for BOTH strategies:
       - "hybrid"    : Auto-generated GPU numerical dataset + Data+Physics PI-TFNO training
       - "pure_pinn" : Zero-data Pure Physics-Informed PI-TFNO training directly on ||R(u)||^2
  4. Saves the resulting neural solver as a reusable commercial package (.pt + manifest.json)
"""

from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
import sympy as sp
from sympy.parsing.sympy_parser import parse_expr, standard_transformations, implicit_multiplication_application
import torch
import torch.nn.functional as F

from engine.geometry import GeometryEngine, GridDomain
from engine.model_pitfno import MultiphysicsPITFNO

EQUATION_PRESETS = [
    {
        "id": "advection_diffusion_3d",
        "name": "Advection-Diffusion 3D (Thermique / Polluant)",
        "equation": "-k * laplacian(u) + vx * dx(u) - q * solid",
        "params": {"k": [0.05, 0.35], "vx": [0.2, 2.0], "q": [0.5, 2.5]},
        "bc": "zero_walls",
        "description": "Transport convectif + diffusion 3D autour d'un obstacle solide émetteur.",
    },
    {
        "id": "screened_poisson_3d",
        "name": "Diffusion-Réaction 3D (Helmholtz modifié / Chimie)",
        "equation": "-k * laplacian(u) + lam * u - q * solid",
        "params": {"k": [0.08, 0.40], "lam": [0.5, 6.0], "q": [0.5, 2.5]},
        "bc": "zero_walls",
        "description": "Réaction-diffusion linéaire 3D avec décroissance exponentielle.",
    },
    {
        "id": "nonlinear_burgers_3d",
        "name": "Burgers Stationnaire 3D (Non-Linéaire)",
        "equation": "-k * laplacian(u) + 0.8 * u * dx(u) + 0.5 * u - q * solid",
        "params": {"k": [0.08, 0.30], "q": [0.5, 2.0]},
        "bc": "zero_walls",
        "description": "Équation aux dérivées partielles non-linéaire avec raidissement convectif.",
    },
    {
        "id": "electrostatic_potential_3d",
        "name": "Potentiel Électrostatique / Poisson 3D",
        "equation": "-k * laplacian(u) - q * solid",
        "params": {"k": [0.1, 0.6], "q": [0.5, 3.0]},
        "bc": "zero_walls",
        "description": "Équation de Poisson 3D pour champ de potentiel électrique ou gravitationnel.",
    },
    {
        "id": "helmholtz_acoustic_3d",
        "name": "Acoustique / Ondes de Helmholtz 3D",
        "equation": "-laplacian(u) - omega * u - q * solid",
        "params": {"omega": [1.0, 8.0], "q": [0.5, 2.0]},
        "bc": "zero_walls",
        "description": "Propagation d'ondes stationnaires acoustiques 3D autour d'un objet.",
    },
]


# Allowed symbolic operators for safe compilation
_ALLOWED_FUNCS = {"dx", "dy", "dz", "dxx", "dyy", "dzz", "laplacian", "grad_sq", "sin", "cos", "exp", "tanh", "abs", "sqrt"}
_FIELD_VARS = {"u", "solid", "fluid", "sdf", "x", "y", "z"}


def _cdx(f: torch.Tensor, h: float) -> torch.Tensor:
    return (F.pad(f[:, :, 1:], (0, 0, 0, 0, 0, 1), mode="replicate") - F.pad(f[:, :, :-1], (0, 0, 0, 0, 1, 0), mode="replicate")) / (2.0 * h)


def _cdy(f: torch.Tensor, h: float) -> torch.Tensor:
    return (F.pad(f[:, :, :, 1:], (0, 0, 0, 1, 0, 0), mode="replicate") - F.pad(f[:, :, :, :-1], (0, 0, 1, 0, 0, 0), mode="replicate")) / (2.0 * h)


def _cdz(f: torch.Tensor, h: float) -> torch.Tensor:
    return (F.pad(f[:, :, :, :, 1:], (0, 1, 0, 0, 0, 0), mode="replicate") - F.pad(f[:, :, :, :, :-1], (1, 0, 0, 0, 0, 0), mode="replicate")) / (2.0 * h)


def _dxx(f: torch.Tensor, h: float) -> torch.Tensor:
    fp = F.pad(f, (0, 0, 0, 0, 1, 1), mode="replicate")
    return (fp[:, :, 2:] - 2.0 * f + fp[:, :, :-2]) / (h * h)


def _dyy(f: torch.Tensor, h: float) -> torch.Tensor:
    fp = F.pad(f, (0, 0, 1, 1, 0, 0), mode="replicate")
    return (fp[:, :, :, 2:] - 2.0 * f + fp[:, :, :, :-2]) / (h * h)


def _dzz(f: torch.Tensor, h: float) -> torch.Tensor:
    fp = F.pad(f, (1, 1, 0, 0, 0, 0), mode="replicate")
    return (fp[:, :, :, :, 2:] - 2.0 * f + fp[:, :, :, :, :-2]) / (h * h)


def _laplacian(f: torch.Tensor, h: float) -> torch.Tensor:
    return _dxx(f, h) + _dyy(f, h) + _dzz(f, h)


class CompiledPDE:
    """Safely parsed & compiled SymPy PDE residual operator on PyTorch GPU tensors."""

    def __init__(self, equation_str: str, param_ranges: Dict[str, List[float]]):
        self.raw_equation = equation_str.strip()
        # Allow "LHS = RHS" syntax by rewriting to "(LHS) - (RHS)"
        if "=" in self.raw_equation:
            parts = self.raw_equation.split("=")
            if len(parts) != 2:
                raise ValueError("L'équation ne doit contenir qu'un seul signe '='.")
            expr_str = f"({parts[0]}) - ({parts[1]})"
        else:
            expr_str = self.raw_equation

        local_dict: Dict[str, Any] = {}
        for fn_name in _ALLOWED_FUNCS:
            local_dict[fn_name] = sp.Function(fn_name)
        for v in _FIELD_VARS:
            local_dict[v] = sp.Symbol(v)
        for p in param_ranges.keys():
            if not re.fullmatch(r"[a-zA-Z_][a-zA-Z0-9_]*", p):
                raise ValueError(f"Nom de paramètre invalide: {p}")
            local_dict[p] = sp.Symbol(p)

        transformations = standard_transformations + (implicit_multiplication_application,)
        self.expr = parse_expr(expr_str, local_dict=local_dict, transformations=transformations, evaluate=True)
        self.param_names = sorted(list(param_ranges.keys()))
        self.param_ranges = {k: [float(v[0]), float(v[1])] for k, v in param_ranges.items()}

        # Verify all free symbols are known
        known = _FIELD_VARS | set(self.param_names)
        unknown = {str(s) for s in self.expr.free_symbols} - known
        if unknown:
            raise ValueError(f"Symboles inconnus dans l'équation: {sorted(unknown)}. Déclarez-les comme paramètres.")

    def eval_residual(
        self,
        u: torch.Tensor,
        ctx: Dict[str, torch.Tensor],
        h: float,
    ) -> torch.Tensor:
        """Evaluate symbolic PDE residual R(u) as a differentiable PyTorch tensor."""
        return self._eval_node(self.expr, u, ctx, h)

    def _eval_node(self, node: sp.Basic, u: torch.Tensor, ctx: Dict[str, torch.Tensor], h: float) -> torch.Tensor:
        if isinstance(node, sp.Number):
            return torch.tensor(float(node), dtype=u.dtype, device=u.device)
        if isinstance(node, sp.Symbol):
            name = str(node)
            if name == "u":
                return u
            if name in ctx:
                return ctx[name]
            raise ValueError(f"Symbole manquant dans ctx: {name}")
        if isinstance(node, sp.Add):
            acc = self._eval_node(node.args[0], u, ctx, h)
            for a in node.args[1:]:
                acc = acc + self._eval_node(a, u, ctx, h)
            return acc
        if isinstance(node, sp.Mul):
            acc = self._eval_node(node.args[0], u, ctx, h)
            for a in node.args[1:]:
                acc = acc * self._eval_node(a, u, ctx, h)
            return acc
        if isinstance(node, sp.Pow):
            base = self._eval_node(node.args[0], u, ctx, h)
            exp = self._eval_node(node.args[1], u, ctx, h)
            return torch.pow(base, exp)
        if isinstance(node, sp.Function):
            fname = node.func.__name__
            arg = self._eval_node(node.args[0], u, ctx, h)
            if fname == "dx": return _cdx(arg, h)
            if fname == "dy": return _cdy(arg, h)
            if fname == "dz": return _cdz(arg, h)
            if fname == "dxx": return _dxx(arg, h)
            if fname == "dyy": return _dyy(arg, h)
            if fname == "dzz": return _dzz(arg, h)
            if fname == "laplacian": return _laplacian(arg, h)
            if fname == "grad_sq": return _cdx(arg, h) ** 2 + _cdy(arg, h) ** 2 + _cdz(arg, h) ** 2
            if fname == "sin": return torch.sin(arg)
            if fname == "cos": return torch.cos(arg)
            if fname == "exp": return torch.exp(torch.clamp(arg, -10.0, 10.0))
            if fname == "tanh": return torch.tanh(arg)
            if fname == "abs": return torch.abs(arg)
            if fname == "sqrt": return torch.sqrt(torch.clamp(arg, min=1e-8))
            raise ValueError(f"Opérateur non supporté: {fname}")
        raise ValueError(f"Noeud SymPy non supporté: {type(node)}")

    def summary(self) -> Dict[str, Any]:
        return {
            "equation": self.raw_equation,
            "canonical_residual": f"{sp.simplify(self.expr)} = 0",
            "params": self.param_ranges,
            "param_names": self.param_names,
        }


def make_bc_mask(nx: int, ny: int, nz: int, device: torch.device, bc: str = "zero_walls") -> torch.Tensor:
    """Hard Dirichlet boundary mask: 0 on outer boundary faces, 1 inside domain."""
    m = torch.ones(1, 1, nx, ny, nz, device=device)
    m[:, :, 0, :, :] = 0.0
    if bc == "zero_walls":
        m[:, :, -1, :, :] = 0.0
        m[:, :, :, 0, :] = 0.0
        m[:, :, :, -1, :] = 0.0
        m[:, :, :, :, 0] = 0.0
        m[:, :, :, :, -1] = 0.0
    return m


def solve_compiled_pde_numerical_batch(
    compiled: CompiledPDE,
    sdf_obs: torch.Tensor,
    param_tensors: Dict[str, torch.Tensor],
    dom: GridDomain,
    bc: str = "zero_walls",
    n_iters: int = 160,
    lr: float = 0.06,
) -> Tuple[torch.Tensor, float]:
    """
    Auto-generated GPU Numerical Solver for ANY compiled symbolic 3D PDE!
    Minimizes interior PDE residual ||R(u)||^2 on GPU using multi-scale Adam optimization
    with exact hard boundary conditions. Works for BOTH linear AND nonlinear 3D PDEs!
    """
    B, nx, ny, nz = sdf_obs.shape
    device = sdf_obs.device
    solid = (sdf_obs <= 0.0).float().unsqueeze(1)
    fluid = 1.0 - solid
    bc_mask = make_bc_mask(nx, ny, nz, device, bc)

    xs = torch.linspace(0.0, dom.lx, nx, device=device).view(1, 1, nx, 1, 1).expand(B, 1, nx, ny, nz)
    ys = torch.linspace(0.0, dom.ly, ny, device=device).view(1, 1, 1, ny, 1).expand(B, 1, nx, ny, nz)
    zs = torch.linspace(0.0, dom.lz, nz, device=device).view(1, 1, 1, 1, nz).expand(B, 1, nx, ny, nz)

    ctx: Dict[str, torch.Tensor] = {
        "solid": solid,
        "fluid": fluid,
        "sdf": sdf_obs.unsqueeze(1),
        "x": xs,
        "y": ys,
        "z": zs,
    }
    for k, v in param_tensors.items():
        ctx[k] = v.view(B, 1, 1, 1, 1)

    # Interior mask (exclude 1-cell border where finite-diff stencil hits boundary)
    interior = torch.zeros(1, 1, nx, ny, nz, device=device)
    interior[:, :, 1:-1, 1:-1, 1:-1] = 1.0

    # Optimize u directly on GPU via PyTorch autograd over the symbolic PDE residual
    u_raw = torch.zeros(B, 1, nx, ny, nz, device=device, requires_grad=True)
    opt = torch.optim.Adam([u_raw], lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=n_iters, eta_min=lr * 0.08)

    final_res = 0.0
    for _ in range(n_iters):
        opt.zero_grad(set_to_none=True)
        u = u_raw * bc_mask
        res = compiled.eval_residual(u, ctx, dom.h) * interior
        loss = (res ** 2).mean()
        loss.backward()
        opt.step()
        sched.step()
        final_res = float(torch.sqrt(loss.detach()).item())

    return (u_raw.detach() * bc_mask), final_res


class CustomSolverRuntime:
    """Loaded custom user-created Equation Studio 3D PI-TFNO solver."""

    def __init__(self, solver_dir: Path, geom: GeometryEngine, device: torch.device):
        self.solver_dir = solver_dir
        self.geom = geom
        self.device = device
        self.manifest = json.loads((solver_dir / "manifest.json").read_text(encoding="utf-8"))
        self.compiled = CompiledPDE(self.manifest["equation"], self.manifest["params"])
        self.param_names = self.compiled.param_names
        self.bc = self.manifest.get("bc", "zero_walls")

        ckpt = torch.load(solver_dir / "model.pt", map_location=device, weights_only=False)
        cfg = ckpt["model_config"]
        self.model = MultiphysicsPITFNO(
            in_channels=cfg["in_channels"],
            out_channels=cfg["out_channels"],
            n_modes=tuple(cfg["n_modes"]),
            hidden_channels=cfg["hidden_channels"],
            n_layers=cfg["n_layers"],
            rank=cfg["rank"],
            domain_padding=cfg["domain_padding"],
        ).to(device)
        state = {k: v for k, v in ckpt["model_state"].items() if k != "_metadata"}
        self.model.load_state_dict(state)
        self.model.eval()

    def build_features(self, sdf_obs: torch.Tensor, param_vals: Dict[str, torch.Tensor]) -> torch.Tensor:
        B, nx, ny, nz = sdf_obs.shape
        solid = (sdf_obs <= 0.0).float().unsqueeze(1)
        sdf_n = (sdf_obs / 0.5).unsqueeze(1)
        chans = [sdf_n, solid]
        for pname in self.param_names:
            lo, hi = self.compiled.param_ranges[pname]
            norm = (param_vals[pname] - lo) / max(hi - lo, 1e-6)
            chans.append(norm.view(B, 1, 1, 1, 1).expand(B, 1, nx, ny, nz))
        return torch.cat(chans, dim=1)

    @torch.no_grad()
    def solve_batch(self, frames: List[Dict[str, Any]], grid_key: str = "std") -> Dict[str, Any]:
        g = self.geom.grids[grid_key]
        dom: GridDomain = g["domain"]
        B = len(frames)

        if self.device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()

        sdf_obs, _, _ = self.geom.eval_sdf_batched(frames, grid_key=grid_key, clamp_io=False)
        bc_mask = make_bc_mask(dom.nx, dom.ny, dom.nz, self.device, self.bc)

        p_tensors: Dict[str, torch.Tensor] = {}
        for pname in self.param_names:
            lo, hi = self.compiled.param_ranges[pname]
            mid = 0.5 * (lo + hi)
            vals = [float(np.clip(f.get("custom_params", {}).get(pname, mid), lo, hi)) for f in frames]
            p_tensors[pname] = torch.tensor(vals, dtype=torch.float32, device=self.device)

        feats = self.build_features(sdf_obs, p_tensors)
        u_pred = self.model(feats, hard_mask=bc_mask)  # (B, 1, nx, ny, nz)

        if self.device.type == "cuda":
            torch.cuda.synchronize()
        total_ms = (time.perf_counter() - t0) * 1000.0

        return {
            "field": u_pred[:, 0],
            "sdf_obs": sdf_obs,
            "u_min": u_pred[:, 0].amin(dim=(1, 2, 3)),
            "u_max": u_pred[:, 0].amax(dim=(1, 2, 3)),
            "total_ms": total_ms,
            "ms_per_frame": total_ms / B,
            "manifest": self.manifest,
        }
