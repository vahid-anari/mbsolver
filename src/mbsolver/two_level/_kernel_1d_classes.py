"""Two-level Maxwell-Bloch equations with detuning classes, one dimension (numba kernels).

The medium is a set of classes ``k`` (for example velocity classes of a Doppler-broadened
line) with detunings ``Δ_k`` and weights ``g_k`` (``Σ g_k = 1``), coupled by one field::

    dw_k/dt = Re(A* R_k) - (w_k - w_eq) / T1 + Λ
    dR_k/dt = i Δ_k R_k - A w_k - (R_k - R_eq) / T2
    dA/dz   = -η Σ_k g_k R_k

``solve_euler`` and ``solve_trapezoid`` are the schemes of ``_kernel_1d_detuned`` with the
coherence in the field equation replaced by the weighted sum; with one class they give its
results. Returned are the field and the weighted means ``Σ g_k w_k``, ``Σ g_k R_k``, and, when
``store_classes`` is set, ``w_k`` and ``R_k`` of every class on the stored planes.
Working memory is ``O(nt + K)``.
"""

from __future__ import annotations

import numpy as np
from numba import njit

from mbsolver.two_level._kernel_1d_detuned import _rk4


@njit(nogil=True, cache=True)
def solve_euler(t, dt, z, dz, n_z_planes, w0, R0, w_eq, R_eq, A0, lambda_n, t1, t2, eta,
                deltas, weights, store_classes):
    """First-order scheme: explicit step in z, RK4 in t with A, Λ, T1, T2 held over the step.

    Arguments as ``_kernel_1d_detuned.solve_euler`` with the detunings ``deltas`` and weights
    ``weights`` of the classes, shape ``(K,)``.

    Returns:
        ``(w, A, R, w_k, R_k)``: the means and the field, shape ``(n_z_planes, nt)``, and the
        classes, shape ``(K, n_z_planes, nt)`` (``(0, 0, 0)`` unless ``store_classes``).
    """
    nt = len(t)
    nz = len(z)
    n_k = len(deltas)
    z_planes = np.linspace(0.0, 1.0, n_z_planes)
    z_plane_indices = np.rint(z_planes * (nz - 1)).astype(np.int64)

    g1 = 1.0 / t1
    g2 = 1.0 / t2

    A = np.empty(nt, dtype=np.complex128)
    w_mean = np.empty(nt, dtype=np.float64)
    R_mean = np.empty(nt, dtype=np.complex128)

    w_result = np.empty((n_z_planes, nt), dtype=np.float64)
    A_result = np.empty((n_z_planes, nt), dtype=np.complex128)
    R_result = np.empty((n_z_planes, nt), dtype=np.complex128)
    if store_classes:
        w_classes = np.empty((n_k, n_z_planes, nt), dtype=np.float64)
        R_classes = np.empty((n_k, n_z_planes, nt), dtype=np.complex128)
    else:
        w_classes = np.empty((0, 0, 0), dtype=np.float64)
        R_classes = np.empty((0, 0, 0), dtype=np.complex128)

    for j in range(nt):
        A[j] = A0[j]
    p = 0
    for i in range(nz):
        if i > 0:
            for j in range(nt):
                A[j] = A[j] - eta * dz * R_mean[j]
        stored = p < n_z_planes and z_plane_indices[p] == i
        keep = stored and store_classes
        for j in range(nt):
            w_mean[j] = 0.0
            R_mean[j] = 0.0
        for k in range(n_k):
            delta = deltas[k]
            g = weights[k]
            w = w0[i]
            R = R0[i]
            w_mean[0] += g * w
            R_mean[0] += g * R
            if keep:
                w_classes[k, p, 0] = w
                R_classes[k, p, 0] = R
            for j in range(nt - 1):
                a = A[j]
                w, R = _rk4(w, R, a, a, a, delta, w_eq[i], R_eq[i],
                            g1[j], g1[j], g1[j], g2[j], g2[j], g2[j],
                            lambda_n[j], lambda_n[j], lambda_n[j], dt)
                w_mean[j + 1] += g * w
                R_mean[j + 1] += g * R
                if keep:
                    w_classes[k, p, j + 1] = w
                    R_classes[k, p, j + 1] = R
        if stored:
            w_result[p, :] = w_mean
            A_result[p, :] = A
            R_result[p, :] = R_mean
            p += 1

    return w_result, A_result, R_result, w_classes, R_classes


@njit(nogil=True, cache=True)
def solve_trapezoid(t, dt, z, dz, n_z_planes, w0, R0, w_eq, R_eq, A0, lambda_n, t1, t2, eta,
                    lambda_mid, t1_mid, t2_mid, n_iter, deltas, weights, store_classes):
    """Second-order scheme: trapezoid in z, RK4 in t with A linear over the step.

    Arguments as ``_kernel_1d_detuned.solve_trapezoid`` with the detunings ``deltas`` and
    weights ``weights`` of the classes. At each point the field and the weighted coherence
    are coupled by ``n_iter`` fixed-point sweeps over all classes.

    Returns:
        As ``solve_euler``.
    """
    nt = len(t)
    nz = len(z)
    n_k = len(deltas)
    z_planes = np.linspace(0.0, 1.0, n_z_planes)
    z_plane_indices = np.rint(z_planes * (nz - 1)).astype(np.int64)

    g1 = 1.0 / t1
    g2 = 1.0 / t2
    g1m = 1.0 / t1_mid
    g2m = 1.0 / t2_mid
    h_eta = 0.5 * dz * eta

    A_old = np.empty(nt, dtype=np.complex128)
    A_new = np.empty(nt, dtype=np.complex128)
    S_old = np.empty(nt, dtype=np.complex128)   # Σ g_k R_k on the previous plane
    S_new = np.empty(nt, dtype=np.complex128)
    w_mean = np.empty(nt, dtype=np.float64)
    w_k = np.empty(n_k, dtype=np.float64)
    R_k = np.empty(n_k, dtype=np.complex128)
    wn_k = np.empty(n_k, dtype=np.float64)
    Rn_k = np.empty(n_k, dtype=np.complex128)

    w_result = np.empty((n_z_planes, nt), dtype=np.float64)
    A_result = np.empty((n_z_planes, nt), dtype=np.complex128)
    R_result = np.empty((n_z_planes, nt), dtype=np.complex128)
    if store_classes:
        w_classes = np.empty((n_k, n_z_planes, nt), dtype=np.float64)
        R_classes = np.empty((n_k, n_z_planes, nt), dtype=np.complex128)
    else:
        w_classes = np.empty((0, 0, 0), dtype=np.float64)
        R_classes = np.empty((0, 0, 0), dtype=np.complex128)

    p = 0
    for i in range(nz):
        stored = p < n_z_planes and z_plane_indices[p] == i
        keep = stored and store_classes
        w_eq_i = w_eq[i]
        R_eq_i = R_eq[i]
        for k in range(n_k):
            w_k[k] = w0[i]
            R_k[k] = R0[i]
            if keep:
                w_classes[k, p, 0] = w0[i]
                R_classes[k, p, 0] = R0[i]
        w_mean[0] = w0[i]
        S_new[0] = R0[i]
        if i == 0:
            A_new[0] = A0[0]
        else:
            A_new[0] = A_old[0] - h_eta * (S_old[0] + S_new[0])

        for j in range(nt - 1):
            a0 = A_new[j]
            if i == 0:
                a1 = A0[j + 1]
                sweeps = 0
                base = a1
            else:
                base = A_old[j + 1] - h_eta * S_old[j + 1]
                a1 = a0
                sweeps = n_iter
            for _ in range(sweeps):
                s = 0.0j
                am = 0.5 * (a0 + a1)
                for k in range(n_k):
                    wn, Rn = _rk4(w_k[k], R_k[k], a0, am, a1, deltas[k], w_eq_i, R_eq_i,
                                  g1[j], g1m[j], g1[j + 1], g2[j], g2m[j], g2[j + 1],
                                  lambda_n[j], lambda_mid[j], lambda_n[j + 1], dt)
                    s += weights[k] * Rn
                a1 = base - h_eta * s
            s = 0.0j
            wm = 0.0
            am = 0.5 * (a0 + a1)
            for k in range(n_k):
                wn, Rn = _rk4(w_k[k], R_k[k], a0, am, a1, deltas[k], w_eq_i, R_eq_i,
                              g1[j], g1m[j], g1[j + 1], g2[j], g2m[j], g2[j + 1],
                              lambda_n[j], lambda_mid[j], lambda_n[j + 1], dt)
                wn_k[k] = wn
                Rn_k[k] = Rn
                s += weights[k] * Rn
                wm += weights[k] * wn
                if keep:
                    w_classes[k, p, j + 1] = wn
                    R_classes[k, p, j + 1] = Rn
            w_k, wn_k = wn_k, w_k
            R_k, Rn_k = Rn_k, R_k
            A_new[j + 1] = a1
            S_new[j + 1] = s
            w_mean[j + 1] = wm

        if stored:
            w_result[p, :] = w_mean
            A_result[p, :] = A_new
            R_result[p, :] = S_new
            p += 1
        A_old, A_new = A_new, A_old
        S_old, S_new = S_new, S_old

    return w_result, A_result, R_result, w_classes, R_classes
