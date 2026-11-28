#!/usr/bin/env python3
"""Automated CPU vs GPU scaling benchmark & publication-ready figure generator."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List

import matplotlib.pyplot as plt
import warp as wp

from sparsempm.config import DomainConfig, MaterialSpec, ObjectSpec, SceneConfig, SolverConfig
from sparsempm.core import DenseMPMSolver
from sparsempm.geometry import build_particle_state


def build_benchmark_scene(grid_res_x: int) -> SceneConfig:
    return SceneConfig(
        name=f"bench_{grid_res_x}",
        domain=DomainConfig(bounds_min=(0.0, 0.0, 0.0), bounds_max=(1.0, 0.6, 0.72), grid_res_x=grid_res_x),
        solver=SolverConfig(kind="dense", dt=1.0e-4, frame_dt=1.0 / 30.0, num_frames=2),
        objects=[
            ObjectSpec(
                name="water",
                shape="box",
                center=(0.50, 0.30, 0.18),
                size=(0.86, 0.46, 0.24),
                particles_per_cell=8,
                material=MaterialSpec(kind="fluid", density=1000.0, bulk_modulus=1.2e5, viscosity=0.015),
            ),
            ObjectSpec(
                name="jelly",
                shape="sphere",
                center=(0.50, 0.30, 0.44),
                radius=0.13,
                particles_per_cell=8,
                material=MaterialSpec(kind="jelly", density=850.0, youngs_modulus=5.0e4, poissons_ratio=0.35),
            ),
        ],
    )


def run_case(grid_res_x: int, device: str, warmup: int, steps: int) -> Dict[str, float]:
    cfg = build_benchmark_scene(grid_res_x)
    state = build_particle_state(cfg, device=device)
    solver = DenseMPMSolver(cfg, state)

    for _ in range(warmup):
        solver.substep(cfg.solver.dt, profile=False)
    wp.synchronize_device(device)

    solver._stats.substeps = 0
    solver._stats.clear_ms = solver._stats.p2g_ms = solver._stats.grid_ms = solver._stats.g2p_ms = 0.0
    for _ in range(steps):
        solver.substep(cfg.solver.dt, profile=True)

    st = solver._stats
    n = max(1, st.substeps)
    return {
        "grid_res_x": grid_res_x,
        "n_particles": state.n_particles,
        "device": device,
        "clear_ms": st.clear_ms / n,
        "p2g_ms": st.p2g_ms / n,
        "grid_ms": st.grid_ms / n,
        "g2p_ms": st.g2p_ms / n,
        "total_ms": st.total_ms / n,
    }


def plot_results(records: List[Dict[str, float]], out_png: Path) -> None:
    devices = sorted({r["device"] for r in records})
    fig, ax = plt.subplots(figsize=(6.2, 3.6), dpi=220)
    palette = {"cpu": "#2B5B84", "cuda:0": "#E4572E"}
    markers = {"cpu": "o", "cuda:0": "s"}

    for dev in devices:
        sub = sorted([r for r in records if r["device"] == dev], key=lambda d: d["n_particles"])
        xs = [r["n_particles"] / 1e3 for r in sub]
        ys = [r["total_ms"] for r in sub]
        label = "Warp CPU (Single-Thread)" if dev == "cpu" else f"Warp GPU ({dev})"
        ax.plot(xs, ys, marker=markers.get(dev, "o"), linewidth=2.0, markersize=6, color=palette.get(dev, None), label=label)

    ax.set_xlabel("Active Particles (×1,000)", fontsize=10)
    ax.set_ylabel("Substep Wall Time (ms, log scale)", fontsize=10)
    ax.set_title("MLS-MPM Substep Scaling: Warp CPU (Single-Thread) vs. GPU", fontsize=11, fontweight="bold")
    ax.set_yscale("log")
    ax.grid(True, which="both", linestyle="--", alpha=0.35)
    ax.legend(frameon=True, fontsize=9)
    fig.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark Dense MLS-MPM across devices & particle counts")
    parser.add_argument("--grids", type=str, default="48,64,80,96", help="Comma-separated grid_res_x values")
    parser.add_argument("--devices", type=str, default="auto", help="Comma-separated devices or 'auto'")
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--out-dir", type=Path, default=Path("outputs/benchmarks"))
    args = parser.parse_args()

    wp.init()
    if args.devices == "auto":
        devices = ["cpu", "cuda:0"] if wp.is_cuda_available() else ["cpu"]
    else:
        devices = [d.strip() for d in args.devices.split(",") if d.strip()]

    grids = [int(g.strip()) for g in args.grids.split(",") if g.strip()]
    records: List[Dict[str, float]] = []

    for dev in devices:
        for g in grids:
            rec = run_case(g, dev, warmup=args.warmup, steps=args.steps)
            records.append(rec)
            print(
                f"[{dev:6s}] grid={g:3d} | particles={rec['n_particles']:8,d} | "
                f"total={rec['total_ms']:7.3f} ms (p2g={rec['p2g_ms']:.2f}, grid={rec['grid_ms']:.2f}, g2p={rec['g2p_ms']:.2f})"
            )

    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "bench_results.json").write_text(json.dumps(records, indent=2), encoding="utf-8")
    plot_results(records, args.out_dir / "bench_cpu_gpu.png")
    print(f"[Bench] Saved JSON & plot -> {args.out_dir}")


if __name__ == "__main__":
    main()
