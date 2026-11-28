# SparseMPM — Multi-Material GPU Physical Simulation & Photorealistic Rendering

Individual course project for **Advanced Computer Graphics (2026)** — Topic 3: Physical Simulation.

## Architecture

The project is organized into five strictly decoupled layers:

```text
acg-project/
├── configs/                # Declarative YAML scene & benchmark configurations
├── assets/                 # Public 3D meshes & CC0 HDRIs (fetched via scripts/download_assets.sh)
├── src/sparsempm/
│   ├── config.py           # Typed configuration schema & YAML loader
│   ├── core/               # Pure physics kernels (Warp): state, materials, dense/sparse MLS-MPM, rigid coupling
│   ├── geometry/           # OBJ loading, Warp winding-number SDF particle sampling, embedded surface meshes
│   └── io/                 # Standardized binary frame cache (manifest.json + compressed .npz)
├── scripts/                # Thin CLI entrypoints (simulation, surface reconstruction, benchmarks)
├── viewer/                 # Interactive real-time 3D web viewer (viser)
├── render/                 # Headless Blender 4.2 Cycles studio renderer & 4-GPU parallel launcher
└── report/                 # Official SIGGRAPH (acmart) midterm & final LaTeX reports
```

## Quick Start

### 1. Install Dependencies (Mac or Linux 4×A100)

```bash
export UV_DEFAULT_INDEX="https://pypi.tuna.tsinghua.edu.cn/simple"
uv sync
bash scripts/download_assets.sh
```

### 2. Run Simulation

```bash
# Fast local preview on Apple Silicon (Warp single-thread CPU)
uv run python scripts/run_sim.py --config configs/midterm_preview_fast.yaml --device cpu

# Full high-resolution run on NVIDIA A100
uv run python scripts/run_sim.py --config configs/midterm_jelly_water.yaml --device cuda:0
```

### 3. Reconstruct Fluid Surfaces & Whitewater

```bash
uv run python scripts/reconstruct.py --sim-dir outputs/midterm_jelly_water
```

### 4. Render Photorealistic Video (Blender 4.2.23 LTS Cycles)

```bash
# Single frame preview on Mac (Metal GPU)
/Applications/Blender.app/Contents/MacOS/Blender --background \
  --python render/render_frame.py -- \
  --sim-dir outputs/midterm_preview_fast --frame 24 --samples 64 --device METAL

# Full animation across 4×A100 in parallel + FFmpeg MP4 encoding
bash render/launch_4gpu.sh outputs/midterm_jelly_water ~/tools/blender-4.2.23-linux-x64/blender 128
```

### 5. Real-Time Interactive Viewer (Local or via VS Code Tunnel Port Forwarding)

```bash
uv run python viewer/live_viser.py --config configs/midterm_preview_fast.yaml --device cuda:0 --port 8080
```

## Credits

All core physics solvers (MLS-MPM, constitutive models, embedded mesh advection, sparse grid, and rigid-body coupling) are implemented from scratch using NVIDIA Warp. See `assets/CREDITS.md` for third-party 3D models, HDRI environments, and rendering tools.
