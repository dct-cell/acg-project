#!/usr/bin/env python3
"""Run an MLS-MPM simulation from a YAML scene config and export binary frame caches."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import warp as wp
from tqdm import tqdm

from sparsempm.config import load_scene_config
from sparsempm.core import DenseMPMSolver
from sparsempm.geometry import build_particle_state
from sparsempm.io import FrameCacheWriter


def resolve_device(requested: str) -> str:
    if requested != "auto":
        return requested
    return "cuda:0" if wp.is_cuda_available() else "cpu"


def main() -> None:
    parser = argparse.ArgumentParser(description="Run SparseMPM physics simulation")
    parser.add_argument("--config", type=Path, required=True, help="Path to YAML scene config")
    parser.add_argument("--device", type=str, default="auto", help="Warp device: auto | cpu | cuda:0")
    parser.add_argument("--output", type=Path, default=None, help="Override output directory")
    parser.add_argument("--frames", type=int, default=None, help="Override number of frames")
    parser.add_argument("--profile", action="store_true", help="Record per-kernel timing statistics")
    args = parser.parse_args()

    wp.init()
    device = resolve_device(args.device)
    project_root = Path(__file__).resolve().parents[1]
    cfg = load_scene_config(args.config)
    if args.output is not None:
        cfg.output_dir = str(args.output)
    if args.frames is not None:
        cfg.solver.num_frames = int(args.frames)

    out_dir = Path(cfg.output_dir)
    if not out_dir.is_absolute():
        out_dir = project_root / out_dir

    print(f"[SparseMPM] Scene: {cfg.name} | Device: {device} | Grid: {cfg.domain.grid_dims} (dx={cfg.domain.dx:.5f}m)")
    t_build = time.perf_counter()
    state = build_particle_state(cfg, device=device, project_root=project_root)
    print(f"[SparseMPM] Built {state.n_particles:,} particles across {len(cfg.objects)} objects in {time.perf_counter() - t_build:.2f}s")
    for meta in state.object_meta:
        print(f"  - {meta['name']} ({meta['material']}, shape={meta['shape']}): {meta['particle_count']:,} particles, embed={meta['embed_surface']}, spawn={meta['spawn_frame']}")

    if cfg.solver.kind != "dense":
        raise NotImplementedError(f"Solver kind '{cfg.solver.kind}' is scheduled for Week 2")
    solver = DenseMPMSolver(cfg, state)
    writer = FrameCacheWriter(out_dir, cfg, state)

    # Export initial frame 0
    writer.write_frame(0, solver.export_frame_arrays())

    total_substeps = 0
    acc_clear = acc_p2g = acc_grid = acc_g2p = acc_mesh = 0.0
    t_start = time.perf_counter()

    for frame in tqdm(range(1, cfg.solver.num_frames), desc="Simulating", unit="frame"):
        stats = solver.advance_frame(frame, profile=args.profile)
        writer.write_frame(frame, solver.export_frame_arrays())
        if args.profile:
            total_substeps += stats.substeps
            acc_clear += stats.clear_ms
            acc_p2g += stats.p2g_ms
            acc_grid += stats.grid_ms
            acc_g2p += stats.g2p_ms
            acc_mesh += stats.mesh_advect_ms

    elapsed = time.perf_counter() - t_start
    print(f"[SparseMPM] Finished {cfg.solver.num_frames} frames in {elapsed:.2f}s -> {out_dir}")

    if args.profile and total_substeps > 0:
        summary = {
            "device": device,
            "n_particles": state.n_particles,
            "grid_dims": list(cfg.domain.grid_dims),
            "total_substeps": total_substeps,
            "ms_per_substep": {
                "clear": acc_clear / total_substeps,
                "p2g": acc_p2g / total_substeps,
                "grid": acc_grid / total_substeps,
                "g2p": acc_g2p / total_substeps,
                "mesh_advect": acc_mesh / total_substeps,
                "total": (acc_clear + acc_p2g + acc_grid + acc_g2p + acc_mesh) / total_substeps,
            },
            "wall_clock_s": elapsed,
        }
        (out_dir / "profile.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(f"[SparseMPM] Profile ({total_substeps} substeps): {summary['ms_per_substep']}")


if __name__ == "__main__":
    main()
