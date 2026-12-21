"""Two-level Maxwell-Bloch equations with a detuning, one dimension (numba kernels).

With a detuning ``Δ`` between the carrier and the transition the coherence and the field are
complex::

    dw/dt = Re(A* R) - (w - w_eq) / T1 + Λ
    dR/dt = i Δ R - A w - (R - R_eq) / T2
    dA/dz = -η R

``solve_euler`` and ``solve_trapezoid`` are the schemes of ``_kernel_1d`` and
``_kernel_1d_trapezoid`` in complex arithmetic (same grids, same loop order, the detuning
term inside the RK4 stages). For ``Δ = 0`` and real data they give the results of the real
kernels to rounding. The real kernels stay the ones used for ``Δ = 0``: they are about
1.5 times as fast and reproduce earlier versions bit for bit.
"""

from __future__ import annotations

import numpy as np
from numba import njit


@njit(inline="always", nogil=True, cache=True)
def _rk4(w, R, a0, am, a1, delta, w_eq, R_eq, g1_0, g1_h, g1_1, g2_0, g2_h, g2_1,
         l0, lh, l1, dt):
    """One RK4 step of (w, R) with the field ``a0``, ``am``, ``a1`` at the three stage times."""
    hdt = 0.5 * dt
    i_delta = 1j * delta
    k1w = (a0.real * R.real + a0.imag * R.imag) - (w - w_eq) * g1_0 + l0
    k1R = i_delta * R - a0 * w - (R - R_eq) * g2_0
    wa = w + hdt * k1w
    Ra = R + hdt * k1R
    k2w = (am.real * Ra.real + am.imag * Ra.imag) - (wa - w_eq) * g1_h + lh
    k2R = i_delta * Ra - am * wa - (Ra - R_eq) * g2_h
    wa = w + hdt * k2w
    Ra = R + hdt * k2R
    k3w = (am.real * Ra.real + am.imag * Ra.imag) - (wa - w_eq) * g1_h + lh
    k3R = i_delta * Ra - am * wa - (Ra - R_eq) * g2_h
    wa = w + dt * k3w
    Ra = R + dt * k3R
    k4w = (a1.real * Ra.real + a1.imag * Ra.imag) - (wa - w_eq) * g1_1 + l1
    k4R = i_delta * Ra - a1 * wa - (Ra - R_eq) * g2_1
    dt6 = dt / 6.0
    return (w + dt6 * (k1w + 2.0 * k2w + 2.0 * k3w + k4w),
            R + dt6 * (k1R + 2.0 * k2R + 2.0 * k3R + k4R))


@njit(nogil=True, cache=True)
def solve_euler(t, dt, z, dz, n_z_planes, w0, R0, w_eq, R_eq, A0, lambda_n, t1, t2, eta, delta):
    """First-order scheme: explicit step in z, RK4 in t with A, Λ, T1, T2 held over the step.

    Arguments as ``_kernel_1d.solve_kernel`` plus the detuning ``delta``; ``R0``, ``R_eq`` and
    ``A0`` are complex arrays.

    Returns:
        ``(w, A, R)``, each of shape ``(n_z_planes, len(t))``; ``A`` and ``R`` complex.
    """
    nt = len(t)
    nz = len(z)
    z_planes = np.linspace(0.0, 1.0, n_z_planes)
    z_plane_indices = np.rint(z_planes * (nz - 1)).astype(np.int64)

    g1 = 1.0 / t1
    g2 = 1.0 / t2

    w_old = np.empty(nt, dtype=np.float64)
    R_old = np.empty(nt, dtype=np.complex128)
    A_old = np.empty(nt, dtype=np.complex128)
    w_new = np.empty_like(w_old)
    R_new = np.empty_like(R_old)
    A_new = np.empty_like(A_old)

    w_result = np.empty((n_z_planes, nt), dtype=np.float64)
    A_result = np.empty((n_z_planes, nt), dtype=np.complex128)
    R_result = np.empty((n_z_planes, nt), dtype=np.complex128)

    w_old[0], R_old[0] = w0[0], R0[0]
    for j in range(nt):
        A_old[j] = A0[j]
    for j in range(nt - 1):
        a = A_old[j]
        w_old[j + 1], R_old[j + 1] = _rk4(
            w_old[j], R_old[j], a, a, a, delta, w_eq[0], R_eq[0],
            g1[j], g1[j], g1[j], g2[j], g2[j], g2[j],
            lambda_n[j], lambda_n[j], lambda_n[j], dt)

    w_result[0, :] = w_old
    A_result[0, :] = A_old
    R_result[0, :] = R_old
    p = 1

    for i in range(1, nz):
        w_new[0], R_new[0] = w0[i], R0[i]
        for j in range(nt):
            A_new[j] = A_old[j] - eta * dz * R_old[j]
        for j in range(nt - 1):
            a = A_new[j]
            w_new[j + 1], R_new[j + 1] = _rk4(
                w_new[j], R_new[j], a, a, a, delta, w_eq[i], R_eq[i],
                g1[j], g1[j], g1[j], g2[j], g2[j], g2[j],
                lambda_n[j], lambda_n[j], lambda_n[j], dt)

        if p < n_z_planes and z_plane_indices[p] == i:
            w_result[p, :] = w_new
            A_result[p, :] = A_new
            R_result[p, :] = R_new
            p += 1

        w_old, w_new = w_new, w_old
        R_old, R_new = R_new, R_old
        A_old, A_new = A_new, A_old

    return w_result, A_result, R_result


@njit(nogil=True, cache=True)
def solve_trapezoid(t, dt, z, dz, n_z_planes, w0, R0, w_eq, R_eq, A0, lambda_n, t1, t2, eta,
                    lambda_mid, t1_mid, t2_mid, n_iter, delta):
    """Second-order scheme: trapezoid in z, RK4 in t with A linear over the step.

    Arguments as ``_kernel_1d_trapezoid.solve_kernel`` plus the detuning ``delta``; ``R0``,
    ``R_eq`` and ``A0`` are complex arrays.

    Returns:
        ``(w, A, R)``, each of shape ``(n_z_planes, len(t))``; ``A`` and ``R`` complex.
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
    R_old = np.empty(nt, dtype=np.complex128)
    A_old = np.empty(nt, dtype=np.complex128)
    w_new = np.empty_like(w_old)
    R_new = np.empty_like(R_old)
    A_new = np.empty_like(A_old)

    w_result = np.empty((n_z_planes, nt), dtype=np.float64)
    A_result = np.empty((n_z_planes, nt), dtype=np.complex128)
    R_result = np.empty((n_z_planes, nt), dtype=np.complex128)

    # plane 0: field given
    w_old[0], R_old[0] = w0[0], R0[0]
    A_old[0] = A0[0]
    for j in range(nt - 1):
        A_old[j + 1] = A0[j + 1]
        w_old[j + 1], R_old[j + 1] = _rk4(
            w_old[j], R_old[j], A0[j], 0.5 * (A0[j] + A0[j + 1]), A0[j + 1], delta,
            w_eq[0], R_eq[0], g1[j], g1m[j], g1[j + 1], g2[j], g2m[j], g2[j + 1],
            lambda_n[j], lambda_mid[j], lambda_n[j + 1], dt)

    w_result[0, :] = w_old
    A_result[0, :] = A_old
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
                wn, Rn = _rk4(w, R, a0, 0.5 * (a0 + a1), a1, delta, w_eq_i, R_eq_i,
                              g1[j], g1m[j], g1[j + 1], g2[j], g2m[j], g2[j + 1],
                              lambda_n[j], lambda_mid[j], lambda_n[j + 1], dt)
                a1 = base - h_eta * Rn
            wn, Rn = _rk4(w, R, a0, 0.5 * (a0 + a1), a1, delta, w_eq_i, R_eq_i,
                          g1[j], g1m[j], g1[j + 1], g2[j], g2m[j], g2[j + 1],
                          lambda_n[j], lambda_mid[j], lambda_n[j + 1], dt)
            w_new[j + 1] = wn
            R_new[j + 1] = Rn
            A_new[j + 1] = a1

        if p < n_z_planes and z_plane_indices[p] == i:
            w_result[p, :] = w_new
            A_result[p, :] = A_new
            R_result[p, :] = R_new
            p += 1

        w_old, w_new = w_new, w_old
        R_old, R_new = R_new, R_old
        A_old, A_new = A_new, A_old

    return w_result, A_result, R_result
