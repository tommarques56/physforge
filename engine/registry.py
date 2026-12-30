"""
PhysForge CAE — Solver, Model & NVIDIA SimReady 3D Asset Registry
=================================================================
Manages built-in multiphysics solvers, user-created Equation Studio solvers,
local CAD assets (.glb/.stl/.obj), and the 2,595-model NVIDIA SimReady HF catalog.
"""

from __future__ import annotations

import json
import re
import urllib.request
from pathlib import Path
from typing import Any, Dict, List

HF_SIMREADY_BASE = "https://huggingface.co/datasets/codepawl/simready-glb/resolve/main"


class AssetAndSolverRegistry:
    def __init__(self, root_dir: Path):
        self.root_dir = root_dir
        self.assets_dir = root_dir / "assets"
        self.models_dir = self.assets_dir / "models"
        self.checkpoints_dir = root_dir / "checkpoints"
        self.custom_dir = self.checkpoints_dir / "custom"
        self.models_dir.mkdir(parents=True, exist_ok=True)
        self.custom_dir.mkdir(parents=True, exist_ok=True)

        self.simready_catalog: List[Dict[str, Any]] = []
        self.simready_by_id: Dict[str, Dict[str, Any]] = {}
        self._load_catalog()

    def _load_catalog(self) -> None:
        cat_path = self.assets_dir / "simready_catalog.jsonl"
        if not cat_path.exists():
            return
        entries = []
        for line in cat_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                entries.append(json.loads(line))
            except Exception:
                pass
        self.simready_catalog = entries
        self.simready_by_id = {e["asset"]: e for e in entries if "asset" in e}

    def list_curated_assets(self) -> List[Dict[str, Any]]:
        p = self.models_dir / "curated.json"
        if p.exists():
            return json.loads(p.read_text(encoding="utf-8"))
        return []

    def search_simready(self, q: str = "", limit: int = 30) -> List[Dict[str, Any]]:
        ql = q.strip().lower()
        out = []
        for e in self.simready_catalog:
            asset = e.get("asset", "")
            cat = str(e.get("category", ""))
            if ql and (ql not in asset.lower() and ql not in cat.lower()):
                continue
            size_mb = float(e.get("size_mb", 0) or 0)
            if size_mb > 18.0:
                continue
            out.append({
                "asset": asset,
                "category": cat,
                "size_mb": round(size_mb, 2),
                "triangles": e.get("triangles", 0),
                "cached": (self.models_dir / f"{asset}.glb").exists(),
            })
            if len(out) >= limit:
                break
        return out

    def ensure_glb_local(self, asset_id: str) -> Path:
        if not re.fullmatch(r"[a-zA-Z0-9_\-]+", asset_id):
            raise ValueError("Invalid asset id")
        dst = self.models_dir / f"{asset_id}.glb"
        if dst.exists() and dst.stat().st_size > 1000:
            return dst
        entry = self.simready_by_id.get(asset_id)
        if not entry:
            raise FileNotFoundError(f"Asset {asset_id} not found in SimReady catalog")
        url = f"{HF_SIMREADY_BASE}/{entry.get('glb', f'glb/{asset_id}.glb')}"
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=45) as resp:
            dst.write_bytes(resp.read())
        return dst

    def list_custom_solvers(self) -> List[Dict[str, Any]]:
        items = []
        for d in sorted(self.custom_dir.iterdir()):
            m = d / "manifest.json"
            if d.is_dir() and m.exists():
                try:
                    items.append(json.loads(m.read_text(encoding="utf-8")))
                except Exception:
                    pass
        return items
