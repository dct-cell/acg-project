#!/usr/bin/env python3
"""In-memory fluid surface reconstruction (pysplashsurf) & whitewater droplet extraction."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import List, Tuple

import numpy as np
import pysplashsurf
from tqdm import tqdm

from sparsempm.core.state import MAT_FLUID
from sparsempm.io import FrameCacheReader


def extract_whitewater(
    pos: np.ndarray,
    vel: np.ndarray,
    speed_threshold: float,
    pool_top_z: float,
    max_points: int = 8000,
) -> Tuple[np.ndarray, np.ndarray]:
    """Identify energetic splash/spray droplets near or above the free surface."""
    if len(pos) == 0:
        return np.zeros((0, 3), dtype=np.float32), np.zeros((0,), dtype=np.float32)

    speed = np.linalg.norm(vel, axis=-1)
    # Energetic particles OR particles thrown above the resting water surface
    mask = (speed >= speed_threshold) | ((pos[:, 2] > pool_top_z) & (speed >= 0.45 * speed_threshold))
    ww_pos = pos[mask]
    ww_spd = speed[mask]

    if len(ww_pos) > max_points:
        order = np.argsort(ww_spd)[-max_points:]
        ww_pos = ww_pos[order]
        ww_spd = ww_spd[order]

    return ww_pos.astype(np.float32), ww_spd.astype(np.float32)


def reconstruct_frame(
    reader: FrameCacheReader,
    frame_idx: int,
    out_dir: Path,
    pool_top_z: float,
) -> None:
    manifest = reader.manifest
    rec = manifest["reconstruct"]
    dx = float(manifest["dx"])
    dom = manifest["domain"]
    pad = int(dom["boundary_padding"])
    nx, ny, nz = manifest["grid_dims"]
    bmin = np.array(dom["bounds_min"], dtype=np.float32)

    # Reconstruct a 100% closed watertight fluid volume first (do NOT clip MC cells
    # with mesh_aabb_min/max, which slices open the bottom/front walls and breaks
    # Cycles refraction & Volume Absorption!). Then softly clamp vertices flush to
    # the tank walls so the mesh stays 100% watertight while fitting cleanly in glass.
    clamp_min = bmin + pad * dx
    clamp_max = np.array(
        [
            bmin[0] + (nx - pad) * dx,
            bmin[1] + (ny - pad) * dx,
            bmin[2] + (nz - pad) * dx,
        ],
        dtype=np.float32,
    )

    frame = reader.load_frame(frame_idx)
    fluid_mask = frame["mat_id"] == MAT_FLUID
    fluid_pos = frame["x"][fluid_mask].astype(np.float32)
    fluid_vel = frame["v"][fluid_mask].astype(np.float32)

    if len(fluid_pos) < 8:
        np.savez_compressed(
            out_dir / f"fluid_{frame_idx:04d}.npz",
            verts=np.zeros((0, 3), dtype=np.float32),
            faces=np.zeros((0, 3), dtype=np.int32),
            normals=np.zeros((0, 3), dtype=np.float32),
            whitewater_pos=np.zeros((0, 3), dtype=np.float32),
            whitewater_speed=np.zeros((0,), dtype=np.float32),
        )
        return

    particle_radius = dx * float(rec["particle_radius_factor"])
    mesh_with_data, _ = pysplashsurf.reconstruction_pipeline(
        fluid_pos,
        particle_radius=particle_radius,
        smoothing_length=float(rec["smoothing_length"]),
        cube_size=float(rec["cube_size"]),
        iso_surface_threshold=float(rec["iso_threshold"]),
        multi_threading=True,
        simd=True,
        subdomain_grid=True,
        mesh_cleanup=True,
        decimate_barnacles=True,
        compute_normals=True,
        mesh_smoothing_iters=int(rec["mesh_smoothing_iters"]),
        mesh_smoothing_weights=True,
        normals_smoothing_iters=int(rec["normals_smoothing_iters"]),
    )

    verts = np.asarray(mesh_with_data.mesh.vertices, dtype=np.float32)
    verts = np.clip(verts, clamp_min, clamp_max)
    faces = np.asarray(mesh_with_data.mesh.triangles, dtype=np.int32)
    normals = np.asarray(
        mesh_with_data.point_attributes.get("normals", np.zeros_like(verts)),
        dtype=np.float32,
    )

    ww_pos, ww_spd = extract_whitewater(
        fluid_pos,
        fluid_vel,
        speed_threshold=float(rec["whitewater_speed_threshold"]),
        pool_top_z=pool_top_z,
    )

    np.savez_compressed(
        out_dir / f"fluid_{frame_idx:04d}.npz",
        verts=verts,
        faces=faces,
        normals=normals,
        whitewater_pos=ww_pos,
        whitewater_speed=ww_spd,
    )


def parse_frame_list(frames_arg: str | None, start: int, end: int) -> List[int]:
    if frames_arg:
        return sorted({int(x.strip()) for x in frames_arg.split(",") if x.strip()})
    return list(range(start, end))


def main() -> None:
    parser = argparse.ArgumentParser(description="Reconstruct smooth fluid meshes via pysplashsurf")
    parser.add_argument("--sim-dir", type=Path, required=True, help="Simulation output directory")
    parser.add_argument("--start", type=int, default=0, help="Start frame (inclusive)")
    parser.add_argument("--end", type=int, default=None, help="End frame (exclusive)")
    parser.add_argument("--frames", type=str, default=None, help="Comma-separated frame indices, e.g. 0,12,24")
    args = parser.parse_args()

    reader = FrameCacheReader(args.sim_dir)
    end = args.end if args.end is not None else reader.num_frames
    frame_ids = parse_frame_list(args.frames, args.start, end)

    # Estimate resting fluid top height from frame 0 for whitewater thresholding
    f0 = reader.load_frame(0)
    fluid0 = f0["x"][f0["mat_id"] == MAT_FLUID]
    pool_top_z = float(np.percentile(fluid0[:, 2], 98)) + float(reader.manifest["reconstruct"]["whitewater_height_bonus"]) if len(fluid0) > 0 else 0.3

    out_dir = reader.sim_dir / "recon"
    out_dir.mkdir(parents=True, exist_ok=True)

    for idx in tqdm(frame_ids, desc="Reconstructing fluid", unit="frame"):
        reconstruct_frame(reader, idx, out_dir, pool_top_z)

    print(f"[Reconstruct] Saved {len(frame_ids)} fluid meshes -> {out_dir}")


if __name__ == "__main__":
    main()
