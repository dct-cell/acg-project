"""Binary frame cache contract bridging simulation, reconstruction, and rendering."""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict

import numpy as np

from ..config import SceneConfig
from ..core.state import ParticleState


class FrameCacheWriter:
    """Writes manifest.json, static embedded mesh topologies, and per-frame .npz files."""

    def __init__(self, out_dir: str | Path, cfg: SceneConfig, state: ParticleState):
        self.out_dir = Path(out_dir).resolve()
        self.frames_dir = self.out_dir / "frames"
        self.meshes_dir = self.out_dir / "meshes"
        self.frames_dir.mkdir(parents=True, exist_ok=True)
        self.meshes_dir.mkdir(parents=True, exist_ok=True)

        embedded_meta = []
        for em in state.embedded_meshes:
            faces_rel = f"meshes/{em.name}_faces.npy"
            np.save(self.out_dir / faces_rel, em.faces_np.astype(np.int32))
            embedded_meta.append(
                {
                    "name": em.name,
                    "obj_id": em.obj_id,
                    "material": em.material_kind,
                    "color": list(em.color),
                    "faces_npy": faces_rel,
                    "spawn_frame": em.spawn_frame,
                }
            )

        self.manifest: Dict[str, Any] = {
            "version": 1,
            "name": cfg.name,
            "num_frames": cfg.solver.num_frames,
            "fps": cfg.render.fps,
            "dx": cfg.domain.dx,
            "grid_dims": list(cfg.domain.grid_dims),
            "domain": asdict(cfg.domain),
            "solver": asdict(cfg.solver),
            "reconstruct": asdict(cfg.reconstruct),
            "render": asdict(cfg.render),
            "total_particles": state.n_particles,
            "objects": state.object_meta,
            "embedded_meshes": embedded_meta,
        }
        (self.out_dir / "manifest.json").write_text(
            json.dumps(self.manifest, indent=2), encoding="utf-8"
        )

    def write_frame(self, frame_idx: int, arrays: Dict[str, np.ndarray]) -> Path:
        path = self.frames_dir / f"frame_{frame_idx:04d}.npz"
        np.savez_compressed(path, **arrays)
        return path


class FrameCacheReader:
    """Reads simulation manifest and individual frame caches."""

    def __init__(self, sim_dir: str | Path):
        self.sim_dir = Path(sim_dir).resolve()
        manifest_path = self.sim_dir / "manifest.json"
        if not manifest_path.exists():
            raise FileNotFoundError(f"manifest.json not found in {self.sim_dir}")
        self.manifest: Dict[str, Any] = json.loads(manifest_path.read_text(encoding="utf-8"))

    @property
    def num_frames(self) -> int:
        return int(self.manifest["num_frames"])

    def frame_path(self, frame_idx: int) -> Path:
        return self.sim_dir / "frames" / f"frame_{frame_idx:04d}.npz"

    def load_frame(self, frame_idx: int) -> Dict[str, np.ndarray]:
        data = np.load(self.frame_path(frame_idx))
        return {k: data[k] for k in data.files}
