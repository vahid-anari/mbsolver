"""Two-level Maxwell-Bloch equations in one dimension, second-order kernel (numba).

Same equations and loop order (z outer, t inner; memory O(nt)) as ``_kernel_1d``::

    dw/dt = A R - (w - w_eq) / T1 + Λ
    dR/dt = -A w - (R - R_eq) / T2
    dA/dz = -η R

with the initial values ``w0``, ``R0`` and the equilibrium values ``w_eq``, ``R_eq`` separate
arguments (equal by default).

Scheme (docs/two_level.pdf, section "Numerical Schemes"):

* z: trapezoid, ``A_i = A_{i-1} - (Δz/2) η (R_{i-1} + R_i)`` at the same time;
* t: RK4 for (w, R) with A linear in time over the step (A_j, (A_j + A_{j+1})/2, A_{j+1}),
  Λ, 1/T1, 1/T2 at the stage times (t_j, t_j + Δt/2, t_{j+1});
* the local coupling of A_i(t_{j+1}) and R_i(t_{j+1}) is solved by ``n_iter`` fixed-point
  sweeps (Bloch -> field), then a last Bloch step with the final field.

Second order in Δz and Δt.
"""

from __future__ import annotations

import numpy as np
from numba import njit


@njit(inline="always", nogil=True, cache=True)
def _rk4_linear_A(w, R, a0, a1, w_eq, R_eq, g1_0, g1_h, g1_1, g2_0, g2_h, g2_1,
                  l0, lh, l1, dt):
    """One RK4 step of (w, R) on [t_j, t_{j+1}], A linear from a0 to a1; returns (w, R)."""
    am = 0.5 * (a0 + a1)
    hdt = 0.5 * dt
    k1w = a0 * R - (w - w_eq) * g1_0 + l0
    k1R = -a0 * w - (R - R_eq) * g2_0
    wa = w + hdt * k1w
    Ra = R + hdt * k1R
    k2w = am * Ra - (wa - w_eq) * g1_h + lh
    k2R = -am * wa - (Ra - R_eq) * g2_h
    wa = w + hdt * k2w
    Ra = R + hdt * k2R
    k3w = am * Ra - (wa - w_eq) * g1_h + lh
    k3R = -am * wa - (Ra - R_eq) * g2_h
    wa = w + dt * k3w
    Ra = R + dt * k3R
    k4w = a1 * Ra - (wa - w_eq) * g1_1 + l1
    k4R = -a1 * wa - (Ra - R_eq) * g2_1
    dt6 = dt / 6.0
    return (w + dt6 * (k1w + 2.0 * k2w + 2.0 * k3w + k4w),
            R + dt6 * (k1R + 2.0 * k2R + 2.0 * k3R + k4R))


@njit(nogil=True, cache=True)
def solve_kernel(t, dt, z, dz, n_z_planes, w0, R0, w_eq, R_eq, A0, lambda_n, t1, t2, eta,
                 lambda_mid, t1_mid, t2_mid, n_iter):
    """Advance the system over the grid (second-order scheme).

    Args as ``_kernel_1d.solve_kernel``, plus:
        lambda_mid, t1_mid, t2_mid: Pump and relaxation times at the step midpoints
            ``t_j + dt/2``, shape ``(nt - 1,)``.
        n_iter: Fixed-point sweeps for the field-matter coupling at each point (2).

    Returns:
        ``(w, I, R)``, each of shape ``(n_z_planes, len(t))``.
    """
    nt = len(t)
    nz = len(z)
    z_planes = np.linspace(0.0, 1.0, n_z_planes)
    z_plane_indices = np.rint(z_planes * (nz - 1)).astype(np.int64)

    g1 = 1.0 / t1
    g2 = 1.0 / t2
    g1m = 1.0 / t1_mid
    g2m = 1.0 / t2_mid
    h_eta = 0.5 * dz * eta

    w_old = np.empty(nt, dtype=np.float64)
    R_old = np.empty(nt, dtype=np.float64)
    A_old = np.empty(nt, dtype=np.float64)
    w_new = np.empty_like(w_old)
    R_new = np.empty_like(R_old)
    A_new = np.empty_like(A_old)

    w_result = np.empty((n_z_planes, nt), dtype=np.float64)
    I_result = np.empty((n_z_planes, nt), dtype=np.float64)
    R_result = np.empty((n_z_planes, nt), dtype=np.float64)

    # plane 0: field given
    w_old[0], R_old[0] = w0[0], R0[0]
    A_old[0] = A0[0]
    w_eq_0 = w_eq[0]
    R_eq_0 = R_eq[0]
    for j in range(nt - 1):
        A_old[j + 1] = A0[j + 1]
        w_old[j + 1], R_old[j + 1] = _rk4_linear_A(
            w_old[j], R_old[j], A0[j], A0[j + 1], w_eq_0, R_eq_0,
            g1[j], g1m[j], g1[j + 1], g2[j], g2m[j], g2[j + 1],
            lambda_n[j], lambda_mid[j], lambda_n[j + 1], dt)

    w_result[0, :] = w_old
    I_result[0, :] = A_old * A_old
    R_result[0, :] = R_old
    p = 1

    for i in range(1, nz):
        R0_i = R0[i]
        w_new[0], R_new[0] = w0[i], R0_i
        A_new[0] = A_old[0] - h_eta * (R_old[0] + R0_i)
        w_eq_i = w_eq[i]
        R_eq_i = R_eq[i]

        for j in range(nt - 1):
            w = w_new[j]
            R = R_new[j]
            a0 = A_new[j]
            base = A_old[j + 1] - h_eta * R_old[j + 1]
            a1 = a0
            for _ in range(n_iter):
                wn, Rn = _rk4_linear_A(w, R, a0, a1, w_eq_i, R_eq_i,
                                       g1[j], g1m[j], g1[j + 1], g2[j], g2m[j], g2[j + 1],
                                       lambda_n[j], lambda_mid[j], lambda_n[j + 1], dt)
                a1 = base - h_eta * Rn
            wn, Rn = _rk4_linear_A(w, R, a0, a1, w_eq_i, R_eq_i,
                                   g1[j], g1m[j], g1[j + 1], g2[j], g2m[j], g2[j + 1],
                                   lambda_n[j], lambda_mid[j], lambda_n[j + 1], dt)
            w_new[j + 1] = wn
            R_new[j + 1] = Rn
            A_new[j + 1] = a1

        if p < n_z_planes and z_plane_indices[p] == i:
            w_result[p, :] = w_new
            I_result[p, :] = A_new * A_new
            R_result[p, :] = R_new
            p += 1

        w_old, w_new = w_new, w_old
        R_old, R_new = R_new, R_old
        A_old, A_new = A_new, A_old

    return w_result, I_result, R_result
