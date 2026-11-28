"""Dense 3D MLS-MPM solver implemented from scratch in NVIDIA Warp.

Serves both as:
1. The clean, physically verified Midterm MVP solver (fluid + jelly + snow + sand
   with embedded high-resolution surface mesh advection), and
2. The exact dense GPU/CPU reference baseline for Week 2 sparse-block + Morton
   acceleration benchmarks.
"""

from __future__ import annotations

import time
from typing import Dict

import numpy as np
import warp as wp

from ..config import SceneConfig
from .materials import (
    compute_kirchhoff_fluid,
    compute_kirchhoff_jelly,
    compute_kirchhoff_sand,
    compute_kirchhoff_snow,
)
from .solver_base import MPMSolver
from .state import (
    MAT_FLUID,
    MAT_JELLY,
    MAT_SAND,
    MAT_SNOW,
    ParticleState,
    ProfileStats,
)


@wp.kernel
def _clear_grid_kernel(
    grid_mv: wp.array3d(dtype=wp.vec3),
    grid_m: wp.array3d(dtype=float),
):
    i, j, k = wp.tid()
    grid_mv[i, j, k] = wp.vec3(0.0, 0.0, 0.0)
    grid_m[i, j, k] = 0.0


@wp.kernel
def _p2g_kernel(
    x: wp.array(dtype=wp.vec3),
    v: wp.array(dtype=wp.vec3),
    C: wp.array(dtype=wp.mat33),
    F: wp.array(dtype=wp.mat33),
    Jp: wp.array(dtype=float),
    mass: wp.array(dtype=float),
    vol0: wp.array(dtype=float),
    mat_id: wp.array(dtype=int),
    mu_arr: wp.array(dtype=float),
    lam_arr: wp.array(dtype=float),
    param_a: wp.array(dtype=float),
    param_b: wp.array(dtype=float),
    param_c: wp.array(dtype=float),
    active: wp.array(dtype=int),
    grid_mv: wp.array3d(dtype=wp.vec3),
    grid_m: wp.array3d(dtype=float),
    origin: wp.vec3,
    dx: float,
    inv_dx: float,
    dt: float,
    nx: int,
    ny: int,
    nz: int,
):
    p = wp.tid()
    if active[p] == 0:
        return

    xp = x[p]
    vp = v[p]
    Cp = C[p]
    Fp = F[p]
    Jp_p = Jp[p]
    mp = mass[p]
    vp0 = vol0[p]
    mid = mat_id[p]

    # Constitutive stress evaluation (Kirchhoff stress tau = P * F^T)
    tau = wp.mat33(0.0)
    if mid == 0:  # MAT_FLUID
        tau = compute_kirchhoff_fluid(Jp_p, lam_arr[p], mu_arr[p], param_a[p], Cp)
    elif mid == 1:  # MAT_JELLY
        tau = compute_kirchhoff_jelly(Fp, mu_arr[p], lam_arr[p])
    elif mid == 2:  # MAT_SNOW
        F_new, Jp_new, tau_snow = compute_kirchhoff_snow(
            Fp, Jp_p, mu_arr[p], lam_arr[p], param_a[p], param_b[p], param_c[p]
        )
        F[p] = F_new
        Jp[p] = Jp_new
        tau = tau_snow
    elif mid == 3:  # MAT_SAND
        F_new, tau_sand = compute_kirchhoff_sand(Fp, mu_arr[p], lam_arr[p], param_a[p])
        F[p] = F_new
        tau = tau_sand

    # MLS-MPM affine momentum + stress matrix: (-dt * 4 * inv_dx^2 * vol0) * tau + m * C
    stress_coeff = -dt * 4.0 * inv_dx * inv_dx * vp0
    affine = stress_coeff * tau + mp * Cp

    # Quadratic B-spline base node & fractional offset
    rel = (xp - origin) * inv_dx
    bx = wp.clamp(int(wp.floor(rel[0] - 0.5)), 1, nx - 4)
    by = wp.clamp(int(wp.floor(rel[1] - 0.5)), 1, ny - 4)
    bz = wp.clamp(int(wp.floor(rel[2] - 0.5)), 1, nz - 4)

    fx = rel[0] - float(bx)
    fy = rel[1] - float(by)
    fz = rel[2] - float(bz)

    wx = wp.vec3(0.5 * (1.5 - fx) * (1.5 - fx), 0.75 - (fx - 1.0) * (fx - 1.0), 0.5 * (fx - 0.5) * (fx - 0.5))
    wy = wp.vec3(0.5 * (1.5 - fy) * (1.5 - fy), 0.75 - (fy - 1.0) * (fy - 1.0), 0.5 * (fy - 0.5) * (fy - 0.5))
    wz = wp.vec3(0.5 * (1.5 - fz) * (1.5 - fz), 0.75 - (fz - 1.0) * (fz - 1.0), 0.5 * (fz - 0.5) * (fz - 0.5))

    for i in range(3):
        w_i = wx[i]
        dx_i = (float(i) - fx) * dx
        for j in range(3):
            w_ij = w_i * wy[j]
            dx_j = (float(j) - fy) * dx
            for k in range(3):
                w = w_ij * wz[k]
                dpos = wp.vec3(dx_i, dx_j, (float(k) - fz) * dx)
                mom = w * (mp * vp + affine * dpos)
                wp.atomic_add(grid_mv, bx + i, by + j, bz + k, mom)
                wp.atomic_add(grid_m, bx + i, by + j, bz + k, w * mp)


@wp.kernel
def _grid_op_kernel(
    grid_mv: wp.array3d(dtype=wp.vec3),
    grid_m: wp.array3d(dtype=float),
    gravity: wp.vec3,
    dt: float,
    nx: int,
    ny: int,
    nz: int,
    pad: int,
    friction: float,
):
    i, j, k = wp.tid()
    m = grid_m[i, j, k]
    if m <= 1.0e-12:
        grid_mv[i, j, k] = wp.vec3(0.0, 0.0, 0.0)
        return

    vel = grid_mv[i, j, k] / m + dt * gravity

    # Slip / Coulomb-friction domain walls (Z-up: k < pad is the floor)
    if i < pad and vel[0] < 0.0:
        vel = wp.vec3(0.0, vel[1], vel[2])
    if i >= nx - pad and vel[0] > 0.0:
        vel = wp.vec3(0.0, vel[1], vel[2])
    if j < pad and vel[1] < 0.0:
        vel = wp.vec3(vel[0], 0.0, vel[2])
    if j >= ny - pad and vel[1] > 0.0:
        vel = wp.vec3(vel[0], 0.0, vel[2])
    if k < pad and vel[2] < 0.0:
        vn = -vel[2]
        vt = wp.vec3(vel[0], vel[1], 0.0)
        vt_norm = wp.length(vt)
        if vt_norm > 1.0e-8:
            scale = wp.max(0.0, 1.0 - friction * vn / vt_norm)
            vt = vt * scale
        vel = wp.vec3(vt[0], vt[1], 0.0)
    if k >= nz - pad and vel[2] > 0.0:
        vel = wp.vec3(vel[0], vel[1], 0.0)

    grid_mv[i, j, k] = vel


@wp.kernel
def _g2p_kernel(
    x: wp.array(dtype=wp.vec3),
    v: wp.array(dtype=wp.vec3),
    C: wp.array(dtype=wp.mat33),
    F: wp.array(dtype=wp.mat33),
    Jp: wp.array(dtype=float),
    mat_id: wp.array(dtype=int),
    active: wp.array(dtype=int),
    grid_v: wp.array3d(dtype=wp.vec3),
    origin: wp.vec3,
    bmin_clamp: wp.vec3,
    bmax_clamp: wp.vec3,
    dx: float,
    inv_dx: float,
    dt: float,
    damping: float,
    nx: int,
    ny: int,
    nz: int,
):
    p = wp.tid()
    if active[p] == 0:
        return

    xp = x[p]
    rel = (xp - origin) * inv_dx
    bx = wp.clamp(int(wp.floor(rel[0] - 0.5)), 1, nx - 4)
    by = wp.clamp(int(wp.floor(rel[1] - 0.5)), 1, ny - 4)
    bz = wp.clamp(int(wp.floor(rel[2] - 0.5)), 1, nz - 4)

    fx = rel[0] - float(bx)
    fy = rel[1] - float(by)
    fz = rel[2] - float(bz)

    wx = wp.vec3(0.5 * (1.5 - fx) * (1.5 - fx), 0.75 - (fx - 1.0) * (fx - 1.0), 0.5 * (fx - 0.5) * (fx - 0.5))
    wy = wp.vec3(0.5 * (1.5 - fy) * (1.5 - fy), 0.75 - (fy - 1.0) * (fy - 1.0), 0.5 * (fy - 0.5) * (fy - 0.5))
    wz = wp.vec3(0.5 * (1.5 - fz) * (1.5 - fz), 0.75 - (fz - 1.0) * (fz - 1.0), 0.5 * (fz - 0.5) * (fz - 0.5))

    new_v = wp.vec3(0.0, 0.0, 0.0)
    new_C = wp.mat33(0.0)
    c_coeff = 4.0 * inv_dx * inv_dx

    for i in range(3):
        w_i = wx[i]
        dx_i = (float(i) - fx) * dx
        for j in range(3):
            w_ij = w_i * wy[j]
            dx_j = (float(j) - fy) * dx
            for k in range(3):
                w = w_ij * wz[k]
                gv = grid_v[bx + i, by + j, bz + k]
                dpos = wp.vec3(dx_i, dx_j, (float(k) - fz) * dx)
                new_v = new_v + w * gv
                new_C = new_C + (c_coeff * w) * wp.outer(gv, dpos)

    if damping > 0.0:
        new_v = new_v * wp.exp(-damping * dt)

    new_x = xp + dt * new_v
    new_x = wp.vec3(
        wp.clamp(new_x[0], bmin_clamp[0], bmax_clamp[0]),
        wp.clamp(new_x[1], bmin_clamp[1], bmax_clamp[1]),
        wp.clamp(new_x[2], bmin_clamp[2], bmax_clamp[2]),
    )

    x[p] = new_x
    v[p] = new_v
    C[p] = new_C

    mid = mat_id[p]
    if mid == 0:  # MAT_FLUID: track scalar J directly to avoid shear distortion
        tr_C = new_C[0, 0] + new_C[1, 1] + new_C[2, 2]
        Jp[p] = wp.clamp(Jp[p] * (1.0 + dt * tr_C), 0.65, 1.25)
    else:
        eye = wp.identity(n=3, dtype=float)
        F[p] = (eye + dt * new_C) * F[p]


class DenseMPMSolver(MPMSolver):
    """Dense 3D MLS-MPM solver running on Warp CPU or NVIDIA CUDA."""

    def __init__(self, cfg: SceneConfig, state: ParticleState):
        self.cfg = cfg
        self.state = state
        self.device = state.device
        self.nx, self.ny, self.nz = cfg.domain.grid_dims
        self.dx = cfg.domain.dx
        self.inv_dx = 1.0 / self.dx
        self.origin = wp.vec3(*cfg.domain.bounds_min)
        self.gravity = wp.vec3(*cfg.domain.gravity)
        self.pad = cfg.domain.boundary_padding
        self.friction = cfg.domain.boundary_friction

        # Clamp bounds slightly inside padded grid walls
        eps = (self.pad + 0.05) * self.dx
        self.bmin_clamp = wp.vec3(
            cfg.domain.bounds_min[0] + eps,
            cfg.domain.bounds_min[1] + eps,
            cfg.domain.bounds_min[2] + eps,
        )
        self.bmax_clamp = wp.vec3(
            cfg.domain.bounds_min[0] + (self.nx - self.pad - 0.05) * self.dx,
            cfg.domain.bounds_min[1] + (self.ny - self.pad - 0.05) * self.dx,
            cfg.domain.bounds_min[2] + (self.nz - self.pad - 0.05) * self.dx,
        )

        # Background MAC/collocated dense grid buffers
        self.grid_mv = wp.zeros((self.nx, self.ny, self.nz), dtype=wp.vec3, device=self.device)
        self.grid_m = wp.zeros((self.nx, self.ny, self.nz), dtype=float, device=self.device)
        self._current_frame = -1
        self._stats = ProfileStats()
        self.activate_for_frame(0)

    def activate_for_frame(self, frame_idx: int) -> None:
        if frame_idx == self._current_frame:
            return
        self._current_frame = frame_idx
        active_np = (self.state.spawn_frame <= frame_idx).astype(np.int32)
        self.state.active = wp.array(active_np, dtype=int, device=self.device)

    def substep(self, dt: float, profile: bool = False) -> None:
        s = self.state
        if profile:
            wp.synchronize_device(self.device)
            t0 = time.perf_counter()

        wp.launch(
            _clear_grid_kernel,
            dim=(self.nx, self.ny, self.nz),
            inputs=[self.grid_mv, self.grid_m],
            device=self.device,
        )
        if profile:
            wp.synchronize_device(self.device)
            t1 = time.perf_counter()

        wp.launch(
            _p2g_kernel,
            dim=s.n_particles,
            inputs=[
                s.x, s.v, s.C, s.F, s.Jp, s.mass, s.vol0, s.mat_id,
                s.mu, s.lam, s.param_a, s.param_b, s.param_c, s.active,
                self.grid_mv, self.grid_m,
                self.origin, self.dx, self.inv_dx, dt,
                self.nx, self.ny, self.nz,
            ],
            device=self.device,
        )
        if profile:
            wp.synchronize_device(self.device)
            t2 = time.perf_counter()

        wp.launch(
            _grid_op_kernel,
            dim=(self.nx, self.ny, self.nz),
            inputs=[
                self.grid_mv, self.grid_m, self.gravity, dt,
                self.nx, self.ny, self.nz, self.pad, self.friction,
            ],
            device=self.device,
        )
        if profile:
            wp.synchronize_device(self.device)
            t3 = time.perf_counter()

        wp.launch(
            _g2p_kernel,
            dim=s.n_particles,
            inputs=[
                s.x, s.v, s.C, s.F, s.Jp, s.mat_id, s.active,
                self.grid_mv, self.origin, self.bmin_clamp, self.bmax_clamp,
                self.dx, self.inv_dx, dt, self.cfg.solver.damping,
                self.nx, self.ny, self.nz,
            ],
            device=self.device,
        )
        if profile:
            wp.synchronize_device(self.device)
            t4 = time.perf_counter()
            self._stats.substeps += 1
            self._stats.clear_ms += (t1 - t0) * 1e3
            self._stats.p2g_ms += (t2 - t1) * 1e3
            self._stats.grid_ms += (t3 - t2) * 1e3
            self._stats.g2p_ms += (t4 - t3) * 1e3

    def advance_frame(self, frame_idx: int, profile: bool = False) -> ProfileStats:
        self.activate_for_frame(frame_idx)
        self._stats = ProfileStats()
        dt_base = self.cfg.solver.dt
        frame_dt = self.cfg.solver.frame_dt
        n_substeps = max(1, int(round(frame_dt / dt_base)))
        dt = frame_dt / float(n_substeps)
        for _ in range(n_substeps):
            self.substep(dt, profile=profile)
        return self._stats

    def export_frame_arrays(self) -> Dict[str, np.ndarray]:
        wp.synchronize_device(self.device)
        s = self.state
        active = s.active.numpy().astype(bool)
        x_all = s.x.numpy()
        v_all = s.v.numpy()
        mat_all = s.mat_id.numpy()
        obj_all = s.obj_id.numpy()

        out: Dict[str, np.ndarray] = {
            "x": x_all[active].astype(np.float32),
            "v": v_all[active].astype(np.float32),
            "mat_id": mat_all[active].astype(np.int32),
            "obj_id": obj_all[active].astype(np.int32),
        }

        if s.embedded_meshes:
            F_all = s.F.numpy()
            bmin = np.array([self.bmin_clamp[0], self.bmin_clamp[1], self.bmin_clamp[2]], dtype=np.float32)
            bmax = np.array([self.bmax_clamp[0], self.bmax_clamp[1], self.bmax_clamp[2]], dtype=np.float32)
            for em in s.embedded_meshes:
                if em.spawn_frame <= self._current_frame:
                    # v_i(t) = sum_k w_ik * (x_pk(t) + F_pk(t) @ (v_i^0 - x_pk^0))
                    idx = em.knn_indices              # (V, K)
                    xk = x_all[idx]                   # (V, K, 3)
                    Fk = F_all[idx]                   # (V, K, 3, 3)
                    deformed = xk + np.einsum("vkij,vkj->vki", Fk, em.knn_offsets)
                    verts = np.sum(em.knn_weights[:, :, None] * deformed, axis=1)
                    verts = np.clip(verts, bmin, bmax)
                    out[f"mesh_{em.name}_verts"] = verts.astype(np.float32)
        return out
