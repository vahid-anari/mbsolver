"""Two-level adiabatic (rate-equation) limit, second-order scheme, one dimension.

Same equations as ``_kernel_adiabatic_1d``::

    R = R_eq - T2 A w
    dw/dt = A R_eq - T2 A² w - (w - w_eq) / T1 + Λ
    dA/dz = -η R

In z the trapezoid rule, ``A_i = A_{i-1} - (Δz/2) η (R_{i-1} + R_i)``, with ``R_i`` from the
previous sweep (first sweep: ``R_i = R_{i-1}``), two sweeps per plane and a final march of
``w``, as in the second-order kernel of the full equations.

In t, ``w`` is advanced by the exact solution of ``dw/dt = a - b w`` with ``a`` and ``b`` the
averages of their values at the two ends of the step (``A``, ``Λ``, ``1/T1``, ``T2`` are
known there). This keeps the unconditional stability of the first-order step for a strong
field (``b = T2 A² + 1/T1`` large) and is second order in Δt.
"""

from __future__ import annotations

import numpy as np
from numba import njit


@njit(inline="always", nogil=True, cache=True)
def _coefficients(A, inv_t1, t2, w_eq, R_eq, lambda_n):
    """``a`` and ``b`` of ``dw/dt = a - b w`` at one time."""
    return A * R_eq + w_eq * inv_t1 + lambda_n, t2 * A * A + inv_t1


@njit(nogil=True, cache=True)
def _march_plane(w, R, A, w0, w_eq, R_eq, inv_t1, t2, lambda_n, dt):
    """Fill ``w`` (from ``w0``) and ``R`` on one z plane for the field ``A`` known there at all
    times."""
    nt = len(w)
    w[0] = w0
    R[0] = R_eq - t2[0] * A[0] * w[0]
    a_old, b_old = _coefficients(A[0], inv_t1[0], t2[0], w_eq, R_eq, lambda_n[0])
    for n in range(1, nt):
        a_new, b_new = _coefficients(A[n], inv_t1[n], t2[n], w_eq, R_eq, lambda_n[n])
        a = 0.5 * (a_old + a_new)
        b = 0.5 * (b_old + b_new)
        bdt = b * dt
        if bdt < 1e-12:
            w[n] = w[n - 1] + (a - b * w[n - 1]) * dt
        else:
            w[n] = w[n - 1] + (a - b * w[n - 1]) * (-np.expm1(-bdt)) / b
        R[n] = R_eq - t2[n] * A[n] * w[n]
        a_old, b_old = a_new, b_new


@njit(nogil=True, cache=True)
def solve_kernel(t, dt, z, dz, n_z_planes, w0, R0, w_eq, R_eq, A0, lambda_n, t1, t2, eta,
                 n_iter):
    """Advance the system over the grid (arguments as ``_kernel_adiabatic_1d.solve_kernel``,
    plus ``n_iter``, the number of field sweeps per plane).

    Returns:
        ``(w, I, R)``, each of shape ``(n_z_planes, len(t))``.
    """
    nt = len(t)
    nz = len(z)
    z_planes = np.linspace(0.0, 1.0, n_z_planes)
    z_plane_indices = np.rint(z_planes * (nz - 1)).astype(np.int64)
    inv_t1 = 1.0 / t1
    h = 0.5 * dz

    w_old = np.empty(nt, dtype=np.float64)
    R_old = np.empty(nt, dtype=np.float64)
    A_old = A0.copy()
    w_new = np.empty_like(w_old)
    R_new = np.empty_like(R_old)
    A_new = np.empty_like(A_old)

    w_result = np.empty((n_z_planes, nt), dtype=np.float64)
    I_result = np.empty((n_z_planes, nt), dtype=np.float64)
    R_result = np.empty((n_z_planes, nt), dtype=np.float64)

    _march_plane(w_old, R_old, A_old, w0[0], w_eq[0], R_eq[0], inv_t1, t2, lambda_n, dt)
    w_result[0, :] = w_old
    I_result[0, :] = A_old * A_old
    R_result[0, :] = R_old

    i = 1
    for z_idx in range(1, nz):
        for n in range(nt):
            R_new[n] = R_old[n]  # first guess for the plane's coherence
        for _ in range(n_iter):
            for n in range(nt):
                A_new[n] = A_old[n] - h * eta * (R_old[n] + R_new[n])
            _march_plane(w_new, R_new, A_new, w0[z_idx], w_eq[z_idx], R_eq[z_idx], inv_t1, t2,
                         lambda_n, dt)

        if i < n_z_planes and z_plane_indices[i] == z_idx:
            w_result[i, :] = w_new
            I_result[i, :] = A_new * A_new
            R_result[i, :] = R_new
            i += 1

        w_old, w_new = w_new, w_old
        R_old, R_new = R_new, R_old
        A_old, A_new = A_new, A_old

    return w_result, I_result, R_result
