# External Assets & Tools Credits

All core physical simulation algorithms (MLS-MPM discretization, constitutive models, embedded surface advection, sparse block grid acceleration, Morton particle sorting, and two-way rigid-body coupling) are implemented from scratch.

## Third-Party 3D Meshes
- **Stanford Bunny** (`stanford-bunny.obj`): Stanford Computer Graphics Laboratory (via Alec Jacobson's `common-3d-test-models`).
- **Spot the Cow** (`spot.obj`): Keenan Crane, Carnegie Mellon University (Public Domain / CC0).
- **Stanford Armadillo** (`armadillo.obj`): Stanford Computer Graphics Laboratory.

## Third-Party HDRI Environments
- `studio_small_09_2k.hdr`: [Poly Haven](https://polyhaven.com/a/studio_small_09), License: CC0.
- `kloofendal_48d_partly_cloudy_puresky_2k.hdr`: [Poly Haven](https://polyhaven.com/a/kloofendal_48d_partly_cloudy_puresky), License: CC0.

## Frameworks & External Tools
- **NVIDIA Warp** (`warp-lang`): General-purpose GPU/CPU kernel compilation framework (no prebuilt physics solvers used).
- **Blender 4.2 LTS (Cycles)**: Industrial path-tracing renderer for offline visualization.
- **splashsurf / pysplashsurf**: Fluid particle surface reconstruction (Marching Cubes on isotropic/anisotropic density fields).
- **viser**: Lightweight browser-based 3D visualization library for real-time interactive demo.
- **trimesh / NumPy / SciPy / Matplotlib / FFmpeg**: Mesh I/O, numerical utilities, plotting, and video encoding.
