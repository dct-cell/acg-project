"""Sanity tests for multi-material constitutive models under Warp's signed SVD."""

from __future__ import annotations

import numpy as np
import warp as wp

from sparsempm.core.materials import (
    compute_kirchhoff_fluid,
    compute_kirchhoff_jelly,
    compute_kirchhoff_sand,
    compute_kirchhoff_snow,
)


@wp.kernel
def _test_inversion_kernel(
    out_fluid: wp.array(dtype=wp.mat33),
    out_jelly: wp.array(dtype=wp.mat33),
    out_snow: wp.array(dtype=wp.mat33),
    out_snow_jp: wp.array(dtype=float),
    out_sand: wp.array(dtype=wp.mat33),
):
    F_inv = wp.mat33(
        1.0, 0.0, 0.0,
        0.0, 1.2, 0.0,
        0.0, 0.0, -0.5,
    )
    out_fluid[0] = compute_kirchhoff_fluid(0.92, 1.2e5, 0.002, 7.0, wp.mat33(0.0))
    out_jelly[0] = compute_kirchhoff_jelly(F_inv, 2.0e4, 3.0e4)
    _, jpn, tau_s = compute_kirchhoff_snow(F_inv, 1.0, 2.0e4, 3.0e4, 2.5e-2, 7.5e-3, 10.0)
    out_snow[0] = tau_s
    out_snow_jp[0] = jpn
    _, tau_d = compute_kirchhoff_sand(F_inv, 2.0e4, 3.0e4, 0.3)
    out_sand[0] = tau_d


def test_constitutive_inversion_safety() -> None:
    wp.init()
    of = wp.zeros(1, dtype=wp.mat33, device="cpu")
    oj = wp.zeros(1, dtype=wp.mat33, device="cpu")
    os_ = wp.zeros(1, dtype=wp.mat33, device="cpu")
    ojp = wp.zeros(1, dtype=float, device="cpu")
    od = wp.zeros(1, dtype=wp.mat33, device="cpu")

    wp.launch(_test_inversion_kernel, dim=1, inputs=[of, oj, os_, ojp, od], device="cpu")
    wp.synchronize_device("cpu")

    f_np, j_np, s_np, d_np = of.numpy()[0], oj.numpy()[0], os_.numpy()[0], od.numpy()[0]
    jp_val = float(ojp.numpy()[0])

    assert np.isfinite(f_np).all() and f_np[0, 0] < 0.0
    assert np.isfinite(j_np).all()
    assert np.isfinite(s_np).all() and 0.3 < jp_val < 2.0, f"Unexpected snow Jp explosion: {jp_val}"
    assert np.isfinite(d_np).all() and np.abs(d_np).max() < 2.0e5, f"Unexpected sand stress spike: {np.abs(d_np).max()}"
    print(f"[PASS] fluid_p={-f_np[0,0]:.1f} Pa | snow Jp={jp_val:.3f} | sand max_tau={np.abs(d_np).max():.1f} Pa")


if __name__ == "__main__":
    test_constitutive_inversion_safety()
