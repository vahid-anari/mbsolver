"""Two-level adiabatic (rate-equation) limit with a detuning, one dimension (numba kernels).

With ``dR/dt = 0`` in ``dR/dt = i Δ R - A w - (R - R_eq) / T2`` the coherence is::

    R = ℓ (R_eq - T2 A w),      ℓ = 1 / (1 - i Δ T2)

and two equations remain, for the real ``w`` and the complex ``A``::

    dw/dt = Re(A* ℓ R_eq) - Re(ℓ) T2 |A|² w - (w - w_eq) / T1 + Λ
    dA/dz = -η R

``Re(ℓ) = 1 / (1 + Δ² T2²)`` is the Lorentzian line shape of the gain, ``Im(ℓ)`` its
dispersion. ``solve_euler`` and ``solve_trapezoid`` are the schemes of
``_kernel_adiabatic_1d`` and ``_kernel_adiabatic_1d_trapezoid`` (exact step of the linear
equation for ``w``) with these coefficients; for ``Δ = 0`` they give the results of the real
kernels to rounding.
"""

from __future__ import annotations

import numpy as np
from numba import njit


@njit(inline="always", nogil=True, cache=True)
def _coefficients(A, inv_t1, t2, delta, w_eq, R_eq, lambda_n):
    """``a`` and ``b`` of ``dw/dt = a - b w`` at one time."""
    ell = 1.0 / (1.0 - 1j * delta * t2)
    s = ell * R_eq
    a = (A.real * s.real + A.imag * s.imag) + w_eq * inv_t1 + lambda_n
    b = t2 * ell.real * (A.real * A.real + A.imag * A.imag) + inv_t1
    return a, b


@njit(inline="always", nogil=True, cache=True)
def _slaved(A, w, t2, delta, R_eq):
    """The coherence that follows the field ``A`` and the inversion ``w``."""
    return (R_eq - t2 * A * w) / (1.0 - 1j * delta * t2)


@njit(inline="always", nogil=True, cache=True)
def _exact(w, a, b, dt):
    """Exact step of ``dw/dt = a - b w`` over ``dt`` (stable for any ``b dt``)."""
    bdt = b * dt
    if bdt < 1e-12:
        return w + (a - b * w) * dt
    return w + (a - b * w) * (-np.expm1(-bdt)) / b


@njit(nogil=True, cache=True)
def _march_plane(w, R, A, w0, w_eq, R_eq, inv_t1, t2, lambda_n, dt, delta, second_order):
    """Fill ``w`` (from ``w0``) and ``R`` on one z plane for the field ``A`` known there."""
    nt = len(w)
    w[0] = w0
    R[0] = _slaved(A[0], w[0], t2[0], delta, R_eq)
    a_old, b_old = _coefficients(A[0], inv_t1[0], t2[0], delta, w_eq, R_eq, lambda_n[0])
    for n in range(1, nt):
        a_new, b_new = _coefficients(A[n], inv_t1[n], t2[n], delta, w_eq, R_eq, lambda_n[n])
        if second_order:
            w[n] = _exact(w[n - 1], 0.5 * (a_old + a_new), 0.5 * (b_old + b_new), dt)
        else:
            w[n] = _exact(w[n - 1], a_old, b_old, dt)
        R[n] = _slaved(A[n], w[n], t2[n], delta, R_eq)
        a_old, b_old = a_new, b_new


@njit(nogil=True, cache=True)
def _solve(t, dt, z, dz, n_z_planes, w0, w_eq, R_eq, A0, lambda_n, t1, t2, eta, delta, n_iter):
    """Both schemes: ``n_iter = 0`` is the explicit step in z, otherwise the trapezoid rule
    with ``n_iter`` sweeps per plane."""
    nt = len(t)
    nz = len(z)
    z_planes = np.linspace(0.0, 1.0, n_z_planes)
    z_plane_indices = np.rint(z_planes * (nz - 1)).astype(np.int64)
    inv_t1 = 1.0 / t1
    second_order = n_iter > 0
    h = 0.5 * dz

    w_old = np.empty(nt, dtype=np.float64)
    R_old = np.empty(nt, dtype=np.complex128)
    A_old = A0.copy()
    w_new = np.empty_like(w_old)
    R_new = np.empty_like(R_old)
    A_new = np.empty_like(A_old)

    w_result = np.empty((n_z_planes, nt), dtype=np.float64)
    A_result = np.empty((n_z_planes, nt), dtype=np.complex128)
    R_result = np.empty((n_z_planes, nt), dtype=np.complex128)

    _march_plane(w_old, R_old, A_old, w0[0], w_eq[0], R_eq[0], inv_t1, t2, lambda_n, dt, delta,
                 second_order)
    w_result[0, :] = w_old
    A_result[0, :] = A_old
    R_result[0, :] = R_old

    p = 1
    for i in range(1, nz):
        if second_order:
            for n in range(nt):
                R_new[n] = R_old[n]  # first guess for the plane's coherence
            for _ in range(n_iter):
                for n in range(nt):
                    A_new[n] = A_old[n] - h * eta * (R_old[n] + R_new[n])
                _march_plane(w_new, R_new, A_new, w0[i], w_eq[i], R_eq[i], inv_t1, t2,
                             lambda_n, dt, delta, True)
        else:
            for n in range(nt):
                A_new[n] = A_old[n] - eta * dz * R_old[n]
            _march_plane(w_new, R_new, A_new, w0[i], w_eq[i], R_eq[i], inv_t1, t2, lambda_n,
                         dt, delta, False)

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
def solve_euler(t, dt, z, dz, n_z_planes, w0, w_eq, R_eq, A0, lambda_n, t1, t2, eta, delta):
    """First-order scheme (as ``_kernel_adiabatic_1d``); ``R_eq`` and ``A0`` complex arrays.

    Returns:
        ``(w, A, R)``, each of shape ``(n_z_planes, len(t))``; ``A`` and ``R`` complex.
    """
    return _solve(t, dt, z, dz, n_z_planes, w0, w_eq, R_eq, A0, lambda_n, t1, t2, eta, delta, 0)


@njit(nogil=True, cache=True)
def solve_trapezoid(t, dt, z, dz, n_z_planes, w0, w_eq, R_eq, A0, lambda_n, t1, t2, eta, delta,
                    n_iter):
    """Second-order scheme (as ``_kernel_adiabatic_1d_trapezoid``, ``n_iter`` sweeps per plane).

    Returns:
        ``(w, A, R)``, each of shape ``(n_z_planes, len(t))``; ``A`` and ``R`` complex.
    """
    return _solve(t, dt, z, dz, n_z_planes, w0, w_eq, R_eq, A0, lambda_n, t1, t2, eta, delta,
                  n_iter)
