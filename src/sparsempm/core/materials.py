"""Pure Warp device constitutive models for multi-material MLS-MPM.

All constitutive models return the Kirchhoff stress tensor tau = P * F^T
(such that MLS-MPM affine stress contribution is -dt * 4 * inv_dx^2 * vol0 * tau)
and update plastic state (F, Jp) where applicable.

Convention note on Warp's ``wp.svd3``:
    Warp computes the signed SVD where ``det(U) = det(V) = +1`` are guaranteed
    proper rotations and ``sig[2]`` carries the sign of ``det(F)`` (so ``sig[2] < 0``
    under element inversion). Every constitutive model below accounts for this
    signed convention explicitly.

References:
- Fluid: Weakly-compressible Tait-Murnaghan EOS + Newtonian shear viscosity.
- Elastic Jelly: Fixed Corotated Hyperelasticity (Stomakhin et al. 2012).
- Snow: Elastoplastic singular value clamping + hardening (Stomakhin et al. SIGGRAPH 2013).
- Sand: Drucker-Prager plasticity yield surface projection (Klár et al. SIGGRAPH 2016).
"""

from __future__ import annotations

import warp as wp


@wp.func
def compute_kirchhoff_fluid(
    Jp: float,
    bulk_modulus: float,
    viscosity: float,
    gamma: float,
    C: wp.mat33,
) -> wp.mat33:
    """Weakly-compressible fluid Kirchhoff stress with viscous damping."""
    J_clamped = wp.clamp(Jp, 0.65, 1.25)
    # Tait-Murnaghan EOS: p = K * (J^{-gamma} - 1), zero tension in expansion
    pressure = bulk_modulus * (wp.pow(J_clamped, -gamma) - 1.0)
    pressure = wp.max(pressure, 0.0)
    # Isotropic pressure + Newtonian viscous stress: tau = -p I + mu (C + C^T)
    sym_grad_v = C + wp.transpose(C)
    eye = wp.identity(n=3, dtype=float)
    return (-pressure) * eye + viscosity * sym_grad_v


@wp.func
def compute_kirchhoff_jelly(
    F: wp.mat33,
    mu: float,
    lam: float,
) -> wp.mat33:
    """Fixed Corotated Neo-Hookean Kirchhoff stress using Warp's signed 3x3 SVD."""
    U = wp.mat33(0.0)
    sig = wp.vec3(0.0)
    V = wp.mat33(0.0)
    wp.svd3(F, U, sig, V)

    # Warp guarantees det(U) = det(V) = +1, so R = U * V^T is always a proper rotation
    R = U * wp.transpose(V)

    # Signed determinant preserves inversion sign; clamp lower bound so strongly
    # compressed/inverted elements generate restoring outward pressure (J - 1 < 0)
    J_signed = sig[0] * sig[1] * sig[2]
    J = wp.clamp(J_signed, 0.15, 5.0)

    eye = wp.identity(n=3, dtype=float)
    # tau = 2*mu*(F - R)*F^T + lam*(J - 1)*J*I
    return 2.0 * mu * (F - R) * wp.transpose(F) + (lam * (J - 1.0) * J) * eye


@wp.func
def compute_kirchhoff_snow(
    F_in: wp.mat33,
    Jp_in: float,
    mu0: float,
    lam0: float,
    theta_c: float,
    theta_s: float,
    hardening: float,
):
    """Stomakhin et al. (SIGGRAPH 2013) elastoplastic snow with signed-SVD inversion safety."""
    U = wp.mat33(0.0)
    sig = wp.vec3(0.0)
    V = wp.mat33(0.0)
    wp.svd3(F_in, U, sig, V)

    # Use |sig| before clamping so mild inversion (sig[2] < 0) does not crush Jp to 0.1
    # and trigger a 148x hardening explosion.
    s0_old = wp.max(wp.abs(sig[0]), 1.0e-3)
    s1_old = wp.max(wp.abs(sig[1]), 1.0e-3)
    s2_old = wp.max(wp.abs(sig[2]), 1.0e-3)

    lo = 1.0 - theta_c
    hi = 1.0 + theta_s
    s0 = wp.clamp(s0_old, lo, hi)
    s1 = wp.clamp(s1_old, lo, hi)
    s2 = wp.clamp(s2_old, lo, hi)

    Jp_new = wp.clamp(Jp_in * (s0_old * s1_old * s2_old) / (s0 * s1 * s2), 0.1, 20.0)
    h = wp.exp(wp.clamp(hardening * (1.0 - Jp_new), -5.0, 5.0))
    mu = mu0 * h
    lam = lam0 * h

    S_mat = wp.mat33(
        s0, 0.0, 0.0,
        0.0, s1, 0.0,
        0.0, 0.0, s2,
    )
    Vt = wp.transpose(V)
    F_new = U * S_mat * Vt
    R = U * Vt
    J = s0 * s1 * s2
    eye = wp.identity(n=3, dtype=float)
    tau = 2.0 * mu * (F_new - R) * wp.transpose(F_new) + (lam * (J - 1.0) * J) * eye
    return F_new, Jp_new, tau


@wp.func
def compute_kirchhoff_sand(
    F_in: wp.mat33,
    mu: float,
    lam: float,
    alpha: float,
):
    """Klár et al. (SIGGRAPH 2016) Drucker-Prager granular sand with signed-SVD safety."""
    U = wp.mat33(0.0)
    sig = wp.vec3(0.0)
    V = wp.mat33(0.0)
    wp.svd3(F_in, U, sig, V)

    # Guard against negative sig[2] under inversion so log(|sig|) avoids -9.2 stress spikes
    e0 = wp.log(wp.clamp(wp.abs(sig[0]), 1.0e-3, 10.0))
    e1 = wp.log(wp.clamp(wp.abs(sig[1]), 1.0e-3, 10.0))
    e2 = wp.log(wp.clamp(wp.abs(sig[2]), 1.0e-3, 10.0))
    tr_e = e0 + e1 + e2

    if tr_e >= 0.0:
        # Tension: project onto cone tip (stress-free expansion)
        e0_p = 0.0
        e1_p = 0.0
        e2_p = 0.0
    else:
        mean_e = tr_e / 3.0
        d0 = e0 - mean_e
        d1 = e1 - mean_e
        d2 = e2 - mean_e
        norm_dev = wp.sqrt(d0 * d0 + d1 * d1 + d2 * d2)
        delta_gamma = norm_dev + (3.0 * lam + 2.0 * mu) / (2.0 * mu) * tr_e * alpha
        if delta_gamma <= 0.0 or norm_dev < 1.0e-7:
            e0_p = e0
            e1_p = e1
            e2_p = e2
        else:
            scale = 1.0 - delta_gamma / norm_dev
            e0_p = mean_e + scale * d0
            e1_p = mean_e + scale * d1
            e2_p = mean_e + scale * d2

    s0 = wp.exp(e0_p)
    s1 = wp.exp(e1_p)
    s2 = wp.exp(e2_p)
    S_mat = wp.mat33(
        s0, 0.0, 0.0,
        0.0, s1, 0.0,
        0.0, 0.0, s2,
    )
    Vt = wp.transpose(V)
    F_new = U * S_mat * Vt

    tr_ep = e0_p + e1_p + e2_p
    t0 = 2.0 * mu * e0_p + lam * tr_ep
    t1 = 2.0 * mu * e1_p + lam * tr_ep
    t2 = 2.0 * mu * e2_p + lam * tr_ep
    T_diag = wp.mat33(
        t0, 0.0, 0.0,
        0.0, t1, 0.0,
        0.0, 0.0, t2,
    )
    tau = U * T_diag * wp.transpose(U)
    return F_new, tau
