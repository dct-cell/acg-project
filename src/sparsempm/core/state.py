"""Structure-of-Arrays (SoA) Warp device state containers."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Tuple

import numpy as np
import warp as wp

MAT_FLUID = 0
MAT_JELLY = 1
MAT_SNOW = 2
MAT_SAND = 3

MATERIAL_NAME_TO_ID: Dict[str, int] = {
    "fluid": MAT_FLUID,
    "jelly": MAT_JELLY,
    "snow": MAT_SNOW,
    "sand": MAT_SAND,
}


@dataclass
class EmbeddedMesh:
    """High-resolution surface mesh driven by k-NN affine deformation of interior MPM particles."""

    name: str
    obj_id: int
    material_kind: str
    color: Tuple[float, float, float]
    rest_verts_np: np.ndarray     # (V, 3) float32 initial surface vertices
    faces_np: np.ndarray          # (M, 3) int32 triangle indices
    knn_indices: np.ndarray       # (V, K) int32 global particle indices
    knn_weights: np.ndarray       # (V, K) float32 normalized weights
    knn_offsets: np.ndarray       # (V, K, 3) float32 initial vectors (v_i^0 - x_p^0)
    spawn_frame: int = 0


@dataclass
class ParticleState:
    """SoA particle buffers on the active Warp device (CPU or CUDA)."""

    n_particles: int
    device: str
    x: wp.array          # wp.vec3
    v: wp.array          # wp.vec3
    C: wp.array          # wp.mat33 (APIC affine velocity matrix)
    F: wp.array          # wp.mat33 (deformation gradient)
    Jp: wp.array         # wp.float32 (plastic/fluid volume determinant)
    mass: wp.array       # wp.float32
    vol0: wp.array       # wp.float32
    mat_id: wp.array     # wp.int32
    obj_id: wp.array     # wp.int32
    mu: wp.array         # wp.float32 (Lamé mu or fluid viscosity)
    lam: wp.array        # wp.float32 (Lamé lambda or fluid bulk modulus)
    param_a: wp.array    # wp.float32 (snow theta_c / sand alpha / fluid gamma)
    param_b: wp.array    # wp.float32 (snow theta_s)
    param_c: wp.array    # wp.float32 (snow hardening)
    active: wp.array     # wp.int32 (1 if spawned & active, 0 if pending spawn)
    spawn_frame: np.ndarray  # host int32 per particle
    object_meta: List[Dict[str, object]] = field(default_factory=list)
    embedded_meshes: List[EmbeddedMesh] = field(default_factory=list)


@dataclass
class ProfileStats:
    """Per-stage wall-clock timing breakdown (milliseconds)."""

    substeps: int = 0
    clear_ms: float = 0.0
    p2g_ms: float = 0.0
    grid_ms: float = 0.0
    g2p_ms: float = 0.0
    mesh_advect_ms: float = 0.0
    sort_ms: float = 0.0

    @property
    def total_ms(self) -> float:
        return (
            self.clear_ms
            + self.p2g_ms
            + self.grid_ms
            + self.g2p_ms
            + self.mesh_advect_ms
            + self.sort_ms
        )
