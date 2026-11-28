"""Scene particle & embedded-mesh builder using Warp winding-number SDF queries."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import trimesh
import warp as wp
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from ..config import ObjectSpec, SceneConfig
from ..core.state import (
    MAT_FLUID,
    MAT_JELLY,
    MAT_SAND,
    MAT_SNOW,
    MATERIAL_NAME_TO_ID,
    EmbeddedMesh,
    ParticleState,
)


@wp.kernel
def _mesh_inside_winding_kernel(
    mesh: wp.uint64,
    query_pts: wp.array(dtype=wp.vec3),
    inside_mask: wp.array(dtype=int),
    max_dist: float,
):
    tid = wp.tid()
    p = query_pts[tid]
    q = wp.mesh_query_point_sign_winding_number(mesh, p, max_dist)
    if q.result and q.sign < 0.0:
        inside_mask[tid] = 1
    else:
        inside_mask[tid] = 0


def _sample_box(
    center: Tuple[float, float, float],
    size: Tuple[float, float, float],
    spacing: float,
    rng: np.random.Generator,
) -> np.ndarray:
    cx, cy, cz = center
    sx, sy, sz = size
    nx = max(1, int(round(sx / spacing)))
    ny = max(1, int(round(sy / spacing)))
    nz = max(1, int(round(sz / spacing)))

    xs = np.linspace(cx - 0.5 * sx + 0.5 * spacing, cx + 0.5 * sx - 0.5 * spacing, nx)
    ys = np.linspace(cy - 0.5 * sy + 0.5 * spacing, cy + 0.5 * sy - 0.5 * spacing, ny)
    zs = np.linspace(cz - 0.5 * sz + 0.5 * spacing, cz + 0.5 * sz - 0.5 * spacing, nz)
    gx, gy, gz = np.meshgrid(xs, ys, zs, indexing="ij")
    pts = np.stack([gx.ravel(), gy.ravel(), gz.ravel()], axis=-1).astype(np.float32)
    jitter = rng.uniform(-0.22 * spacing, 0.22 * spacing, size=pts.shape).astype(np.float32)
    return pts + jitter


def _sample_sphere(
    center: Tuple[float, float, float],
    radius: float,
    spacing: float,
    rng: np.random.Generator,
) -> np.ndarray:
    pts = _sample_box(center, (2.0 * radius, 2.0 * radius, 2.0 * radius), spacing, rng)
    c = np.asarray(center, dtype=np.float32)
    d2 = np.sum((pts - c) ** 2, axis=-1)
    return pts[d2 <= radius * radius]


def _load_transformed_mesh(spec: ObjectSpec, project_root: Path) -> trimesh.Trimesh:
    if not spec.mesh_path:
        raise ValueError(f"Object '{spec.name}' has shape='mesh' but no mesh_path")
    mesh_file = Path(spec.mesh_path)
    if not mesh_file.is_absolute():
        mesh_file = project_root / mesh_file
    loaded = trimesh.load(mesh_file, force="mesh")
    if isinstance(loaded, trimesh.Scene):
        loaded = trimesh.util.concatenate(list(loaded.geometry.values()))

    verts = np.asarray(loaded.vertices, dtype=np.float64)
    faces = np.asarray(loaded.faces, dtype=np.int32)

    # Center and normalize max bounding extent to spec.scale
    vmin, vmax = verts.min(axis=0), verts.max(axis=0)
    center_raw = 0.5 * (vmin + vmax)
    extent = float(np.max(vmax - vmin))
    verts = (verts - center_raw) * (spec.scale / max(extent, 1e-8))

    # Apply Euler XYZ rotation (degrees) and translation
    if any(abs(a) > 1e-6 for a in spec.rotation_deg):
        rot = Rotation.from_euler("xyz", spec.rotation_deg, degrees=True)
        verts = rot.apply(verts)
    verts = verts + np.asarray(spec.center, dtype=np.float64)

    return trimesh.Trimesh(vertices=verts.astype(np.float32), faces=faces, process=False)


def _sample_mesh(
    mesh: trimesh.Trimesh,
    spacing: float,
    device: str,
    rng: np.random.Generator,
) -> np.ndarray:
    vmin = mesh.vertices.min(axis=0)
    vmax = mesh.vertices.max(axis=0)
    center = tuple((0.5 * (vmin + vmax)).tolist())
    size = tuple((vmax - vmin).tolist())
    cand = _sample_box(center, size, spacing, rng)

    wp_mesh = wp.Mesh(
        points=wp.array(mesh.vertices.astype(np.float32), dtype=wp.vec3, device=device),
        indices=wp.array(mesh.faces.astype(np.int32).ravel(), dtype=int, device=device),
    )
    query_wp = wp.array(cand, dtype=wp.vec3, device=device)
    mask_wp = wp.zeros(len(cand), dtype=int, device=device)
    max_dist = float(np.linalg.norm(vmax - vmin)) + 0.1

    wp.launch(
        _mesh_inside_winding_kernel,
        dim=len(cand),
        inputs=[wp_mesh.id, query_wp, mask_wp, max_dist],
        device=device,
    )
    wp.synchronize_device(device)
    inside = mask_wp.numpy().astype(bool)
    return cand[inside]


def build_particle_state(
    cfg: SceneConfig,
    device: str,
    project_root: Path | None = None,
    seed: int = 42,
) -> ParticleState:
    """Instantiate all configured objects into unified SoA Warp buffers."""
    root = project_root or Path.cwd()
    rng = np.random.default_rng(seed)
    dx = cfg.domain.dx

    x_list: List[np.ndarray] = []
    v_list: List[np.ndarray] = []
    mass_list: List[np.ndarray] = []
    vol0_list: List[np.ndarray] = []
    mat_id_list: List[np.ndarray] = []
    obj_id_list: List[np.ndarray] = []
    mu_list: List[np.ndarray] = []
    lam_list: List[np.ndarray] = []
    pa_list: List[np.ndarray] = []
    pb_list: List[np.ndarray] = []
    pc_list: List[np.ndarray] = []
    spawn_list: List[np.ndarray] = []

    object_meta: List[Dict[str, object]] = []
    embedded_meshes: List[EmbeddedMesh] = []
    particle_offset = 0

    for obj_idx, spec in enumerate(cfg.objects):
        spacing = dx / (float(spec.particles_per_cell) ** (1.0 / 3.0))
        vol_p = spacing ** 3

        tri_mesh: trimesh.Trimesh | None = None
        if spec.shape == "box":
            pts = _sample_box(spec.center, spec.size, spacing, rng)
        elif spec.shape == "sphere":
            pts = _sample_sphere(spec.center, spec.radius, spacing, rng)
        elif spec.shape == "mesh":
            tri_mesh = _load_transformed_mesh(spec, root)
            pts = _sample_mesh(tri_mesh, spacing, device=device, rng=rng)
        else:
            raise ValueError(f"Unsupported shape '{spec.shape}' for object '{spec.name}'")

        n = len(pts)
        if n == 0:
            raise RuntimeError(f"Object '{spec.name}' sampled 0 particles; check scale/grid_res_x")

        mat = spec.material
        if mat.kind not in MATERIAL_NAME_TO_ID:
            raise ValueError(f"Unknown material kind '{mat.kind}'")
        mid = MATERIAL_NAME_TO_ID[mat.kind]

        # Material Lamé / EOS parameters in SI units (Pascals)
        if mid == MAT_FLUID:
            mu_val = mat.viscosity
            lam_val = mat.bulk_modulus
            pa_val = cfg.solver.fluid_eos_gamma
            pb_val = 0.0
            pc_val = 0.0
        else:
            E = mat.youngs_modulus
            nu = mat.poissons_ratio
            mu_val = E / (2.0 * (1.0 + nu))
            lam_val = E * nu / ((1.0 + nu) * (1.0 - 2.0 * nu))
            if mid == MAT_SNOW:
                pa_val = mat.theta_c
                pb_val = mat.theta_s
                pc_val = mat.hardening
            elif mid == MAT_SAND:
                phi = math.radians(mat.friction_angle_deg)
                sin_phi = math.sin(phi)
                pa_val = math.sqrt(2.0 / 3.0) * (2.0 * sin_phi) / (3.0 - sin_phi)
                pb_val = 0.0
                pc_val = 0.0
            else:  # MAT_JELLY
                pa_val = 0.0
                pb_val = 0.0
                pc_val = 0.0

        vel = np.tile(np.asarray(spec.velocity, dtype=np.float32), (n, 1))
        x_list.append(pts.astype(np.float32))
        v_list.append(vel)
        mass_list.append(np.full(n, mat.density * vol_p, dtype=np.float32))
        vol0_list.append(np.full(n, vol_p, dtype=np.float32))
        mat_id_list.append(np.full(n, mid, dtype=np.int32))
        obj_id_list.append(np.full(n, obj_idx, dtype=np.int32))
        mu_list.append(np.full(n, mu_val, dtype=np.float32))
        lam_list.append(np.full(n, lam_val, dtype=np.float32))
        pa_list.append(np.full(n, pa_val, dtype=np.float32))
        pb_list.append(np.full(n, pb_val, dtype=np.float32))
        pc_list.append(np.full(n, pc_val, dtype=np.float32))
        spawn_list.append(np.full(n, spec.spawn_frame, dtype=np.int32))

        has_embedded = bool(spec.embed_surface and tri_mesh is not None)
        if has_embedded and tri_mesh is not None:
            v_rest = tri_mesh.vertices.astype(np.float32)
            k_nn = min(8, n)
            tree = cKDTree(pts.astype(np.float64))
            dists, local_idx = tree.query(v_rest.astype(np.float64), k=k_nn)
            if k_nn == 1:
                dists = dists[:, None]
                local_idx = local_idx[:, None]
            # Smooth inverse-distance Gaussian-like weights
            sigma = max(spacing * 1.15, 1e-6)
            w = np.exp(-0.5 * (dists / sigma) ** 2) + 1e-8
            w = (w / np.sum(w, axis=1, keepdims=True)).astype(np.float32)
            offsets = (v_rest[:, None, :] - pts[local_idx]).astype(np.float32)
            global_idx = (local_idx + particle_offset).astype(np.int32)
            embedded_meshes.append(
                EmbeddedMesh(
                    name=spec.name,
                    obj_id=obj_idx,
                    material_kind=mat.kind,
                    color=mat.color,
                    rest_verts_np=v_rest,
                    faces_np=tri_mesh.faces.astype(np.int32),
                    knn_indices=global_idx,
                    knn_weights=w,
                    knn_offsets=offsets,
                    spawn_frame=spec.spawn_frame,
                )
            )

        particle_offset += n

        object_meta.append(
            {
                "obj_id": obj_idx,
                "name": spec.name,
                "shape": spec.shape,
                "material": mat.kind,
                "color": list(mat.color),
                "particle_count": n,
                "embed_surface": has_embedded,
                "spawn_frame": spec.spawn_frame,
            }
        )

    x_all = np.concatenate(x_list, axis=0)
    v_all = np.concatenate(v_list, axis=0)
    mass_all = np.concatenate(mass_list, axis=0)
    vol0_all = np.concatenate(vol0_list, axis=0)
    mat_id_all = np.concatenate(mat_id_list, axis=0)
    obj_id_all = np.concatenate(obj_id_list, axis=0)
    mu_all = np.concatenate(mu_list, axis=0)
    lam_all = np.concatenate(lam_list, axis=0)
    pa_all = np.concatenate(pa_list, axis=0)
    pb_all = np.concatenate(pb_list, axis=0)
    pc_all = np.concatenate(pc_list, axis=0)
    spawn_all = np.concatenate(spawn_list, axis=0)

    n_total = len(x_all)
    eye_all = np.broadcast_to(np.eye(3, dtype=np.float32), (n_total, 3, 3)).copy()
    zero_mat = np.zeros((n_total, 3, 3), dtype=np.float32)

    return ParticleState(
        n_particles=n_total,
        device=device,
        x=wp.array(x_all, dtype=wp.vec3, device=device),
        v=wp.array(v_all, dtype=wp.vec3, device=device),
        C=wp.array(zero_mat, dtype=wp.mat33, device=device),
        F=wp.array(eye_all, dtype=wp.mat33, device=device),
        Jp=wp.ones(n_total, dtype=float, device=device),
        mass=wp.array(mass_all, dtype=float, device=device),
        vol0=wp.array(vol0_all, dtype=float, device=device),
        mat_id=wp.array(mat_id_all, dtype=int, device=device),
        obj_id=wp.array(obj_id_all, dtype=int, device=device),
        mu=wp.array(mu_all, dtype=float, device=device),
        lam=wp.array(lam_all, dtype=float, device=device),
        param_a=wp.array(pa_all, dtype=float, device=device),
        param_b=wp.array(pb_all, dtype=float, device=device),
        param_c=wp.array(pc_all, dtype=float, device=device),
        active=wp.ones(n_total, dtype=int, device=device),
        spawn_frame=spawn_all,
        object_meta=object_meta,
        embedded_meshes=embedded_meshes,
    )
