#!/usr/bin/env python3
"""Interactive real-time 3D web viewer via viser (works over VS Code Tunnel or locally)."""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import viser
import warp as wp

from sparsempm.config import load_scene_config
from sparsempm.core import MAT_FLUID, MAT_JELLY, MAT_SAND, MAT_SNOW, DenseMPMSolver
from sparsempm.geometry import build_particle_state


MAT_COLORS = {
    MAT_FLUID: np.array([38, 175, 240], dtype=np.uint8),
    MAT_JELLY: np.array([245, 92, 70], dtype=np.uint8),
    MAT_SNOW: np.array([238, 244, 250], dtype=np.uint8),
    MAT_SAND: np.array([218, 186, 124], dtype=np.uint8),
}


def main() -> None:
    parser = argparse.ArgumentParser(description="Interactive real-time viser viewer for SparseMPM")
    parser.add_argument("--config", type=Path, default=Path("configs/midterm_preview_fast.yaml"))
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--port", type=int, default=8080)
    args = parser.parse_args()

    wp.init()
    device = ("cuda:0" if wp.is_cuda_available() else "cpu") if args.device == "auto" else args.device
    project_root = Path(__file__).resolve().parents[1]
    cfg = load_scene_config(args.config)

    def make_solver() -> DenseMPMSolver:
        st = build_particle_state(cfg, device=device, project_root=project_root)
        return DenseMPMSolver(cfg, st)

    solver = make_solver()
    server = viser.ViserServer(port=args.port)
    print(f"[viser] Running on http://localhost:{args.port} (device={device}, particles={solver.state.n_particles:,})")

    # Draw tank wireframe
    bmin = np.array(cfg.domain.bounds_min, dtype=np.float32)
    bmax = np.array(cfg.domain.bounds_max, dtype=np.float32)
    corners = np.array(
        [
            [bmin[0], bmin[1], bmin[2]], [bmax[0], bmin[1], bmin[2]],
            [bmax[0], bmax[1], bmin[2]], [bmin[0], bmax[1], bmin[2]],
            [bmin[0], bmin[1], bmax[2]], [bmax[0], bmin[1], bmax[2]],
            [bmax[0], bmax[1], bmax[2]], [bmin[0], bmax[1], bmax[2]],
        ],
        dtype=np.float32,
    )
    edges = [(0, 1), (1, 2), (2, 3), (3, 0), (4, 5), (5, 6), (6, 7), (7, 4), (0, 4), (1, 5), (2, 6), (3, 7)]
    segs = np.array([[corners[a], corners[b]] for a, b in edges], dtype=np.float32)
    server.scene.add_line_segments("/tank", points=segs, colors=(180, 195, 210), line_width=1.5)

    # Interactive controls
    playing = server.gui.add_checkbox("Playing", initial_value=True)
    gravity_slider = server.gui.add_slider("Gravity Z (m/s^2)", min=-20.0, max=5.0, step=0.5, initial_value=cfg.domain.gravity[2])
    substeps_slider = server.gui.add_slider("Substeps / UI Tick", min=1, max=40, step=1, initial_value=12)
    reset_btn = server.gui.add_button("Reset Scene")
    status_txt = server.gui.add_markdown("Initializing...")

    frame_counter = {"frame": 0}

    @reset_btn.on_click
    def _(_) -> None:
        nonlocal solver
        solver = make_solver()
        frame_counter["frame"] = 0

    while True:
        t0 = time.perf_counter()
        solver.gravity = wp.vec3(cfg.domain.gravity[0], cfg.domain.gravity[1], float(gravity_slider.value))

        if playing.value:
            solver.activate_for_frame(frame_counter["frame"])
            for _ in range(int(substeps_slider.value)):
                solver.substep(cfg.solver.dt, profile=False)
            frame_counter["frame"] += 1

        arrs = solver.export_frame_arrays()
        pts = arrs["x"]
        mids = arrs["mat_id"]

        # Build per-particle colors (use object color for non-fluid if available)
        colors = np.zeros((len(pts), 3), dtype=np.uint8)
        for mid, col in MAT_COLORS.items():
            colors[mids == mid] = col

        # Subsample points slightly if huge so browser stays 60fps
        stride = max(1, len(pts) // 80_000)
        server.scene.add_point_cloud(
            "/particles",
            points=pts[::stride],
            colors=colors[::stride],
            point_size=cfg.domain.dx * 0.7,
        )

        # Render smooth embedded surface meshes live!
        for em in solver.state.embedded_meshes:
            key = f"mesh_{em.name}_verts"
            if key in arrs:
                col_u8 = tuple(int(c * 255) for c in em.color)
                server.scene.add_mesh_simple(
                    f"/meshes/{em.name}",
                    vertices=arrs[key],
                    faces=em.faces_np,
                    color=col_u8,
                )

        dt_ms = (time.perf_counter() - t0) * 1000.0
        status_txt.content = (
            f"**Tick:** {frame_counter['frame']} | **Particles:** {len(pts):,} | "
            f"**Update:** {dt_ms:.1f} ms ({1000.0 / max(dt_ms, 1e-3):.1f} FPS)"
        )
        time.sleep(0.005)


if __name__ == "__main__":
    main()
