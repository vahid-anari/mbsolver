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

Both kernels march in time with all classes side by side: the state of the classes is kept
as three real arrays (``w_k``, ``Re R_k``, ``Im R_k``) and one RK4 step of all classes is a
single loop without branches (``_step_all``), which the compiler turns into SIMD
instructions (several classes per instruction). The arithmetic of each class is that of
``_kernel_1d_detuned._rk4`` written out in real and imaginary parts, and the sums over the
classes are taken in order, so the results do not depend on the vector width.
"""

from __future__ import annotations

import numpy as np
from numba import njit


@njit(inline="always", nogil=True, cache=True)
def _step_all(w, Rr, Ri, wn, Rnr, Rni, deltas, a0r, a0i, amr, ami, a1r, a1i, w_eq, Rer, Rei,
              g1_0, g1_h, g1_1, g2_0, g2_h, g2_1, l0, lh, l1, dt):
    """One RK4 step of every class, from ``(w, Rr, Ri)`` into ``(wn, Rnr, Rni)``.

    The field at the three stage times is ``a0``, ``am``, ``a1`` (real and imaginary parts),
    the equilibrium coherence ``Rer + i Rei``.
    """
    hdt = 0.5 * dt
    dt6 = dt / 6.0
    for k in range(len(w)):
        d = deltas[k]
        w_ = w[k]
        rr = Rr[k]
        ri = Ri[k]
        k1w = (a0r * rr + a0i * ri) - (w_ - w_eq) * g1_0 + l0
        k1r = -d * ri - a0r * w_ - (rr - Rer) * g2_0
        k1i = d * rr - a0i * w_ - (ri - Rei) * g2_0
        wa = w_ + hdt * k1w
        ra = rr + hdt * k1r
        ia = ri + hdt * k1i
        k2w = (amr * ra + ami * ia) - (wa - w_eq) * g1_h + lh
        k2r = -d * ia - amr * wa - (ra - Rer) * g2_h
        k2i = d * ra - ami * wa - (ia - Rei) * g2_h
        wa = w_ + hdt * k2w
        ra = rr + hdt * k2r
        ia = ri + hdt * k2i
        k3w = (amr * ra + ami * ia) - (wa - w_eq) * g1_h + lh
        k3r = -d * ia - amr * wa - (ra - Rer) * g2_h
        k3i = d * ra - ami * wa - (ia - Rei) * g2_h
        wa = w_ + dt * k3w
        ra = rr + dt * k3r
        ia = ri + dt * k3i
        k4w = (a1r * ra + a1i * ia) - (wa - w_eq) * g1_1 + l1
        k4r = -d * ia - a1r * wa - (ra - Rer) * g2_1
        k4i = d * ra - a1i * wa - (ia - Rei) * g2_1
        wn[k] = w_ + dt6 * (k1w + 2.0 * k2w + 2.0 * k3w + k4w)
        Rnr[k] = rr + dt6 * (k1r + 2.0 * k2r + 2.0 * k3r + k4r)
        Rni[k] = ri + dt6 * (k1i + 2.0 * k2i + 2.0 * k3i + k4i)


@njit(inline="always", nogil=True, cache=True)
def _means(weights, wn, Rnr, Rni):
    """``Σ g_k w_k`` and ``Σ g_k R_k`` (summed in the order of the classes)."""
    sr = 0.0
    si = 0.0
    wm = 0.0
    for k in range(len(weights)):
        sr += weights[k] * Rnr[k]
        si += weights[k] * Rni[k]
        wm += weights[k] * wn[k]
    return wm, complex(sr, si)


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
    w_k = np.empty(n_k, dtype=np.float64)
    Rr = np.empty(n_k, dtype=np.float64)
    Ri = np.empty(n_k, dtype=np.float64)
    wn = np.empty(n_k, dtype=np.float64)
    Rnr = np.empty(n_k, dtype=np.float64)
    Rni = np.empty(n_k, dtype=np.float64)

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
        w_eq_i = w_eq[i]
        Rer = R_eq[i].real
        Rei = R_eq[i].imag
        for k in range(n_k):
            w_k[k] = w0[i]
            Rr[k] = R0[i].real
            Ri[k] = R0[i].imag
            if keep:
                w_classes[k, p, 0] = w0[i]
                R_classes[k, p, 0] = R0[i]
        w_mean[0], R_mean[0] = _means(weights, w_k, Rr, Ri)
        for j in range(nt - 1):
            ar = A[j].real
            ai = A[j].imag
            _step_all(w_k, Rr, Ri, wn, Rnr, Rni, deltas, ar, ai, ar, ai, ar, ai, w_eq_i, Rer,
                      Rei, g1[j], g1[j], g1[j], g2[j], g2[j], g2[j],
                      lambda_n[j], lambda_n[j], lambda_n[j], dt)
            w_mean[j + 1], R_mean[j + 1] = _means(weights, wn, Rnr, Rni)
            if keep:
                for k in range(n_k):
                    w_classes[k, p, j + 1] = wn[k]
                    R_classes[k, p, j + 1] = complex(Rnr[k], Rni[k])
            w_k, wn = wn, w_k
            Rr, Rnr = Rnr, Rr
            Ri, Rni = Rni, Ri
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
    Rr = np.empty(n_k, dtype=np.float64)
    Ri = np.empty(n_k, dtype=np.float64)
    wn = np.empty(n_k, dtype=np.float64)
    Rnr = np.empty(n_k, dtype=np.float64)
    Rni = np.empty(n_k, dtype=np.float64)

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
        Rer = R_eq[i].real
        Rei = R_eq[i].imag
        for k in range(n_k):
            w_k[k] = w0[i]
            Rr[k] = R0[i].real
            Ri[k] = R0[i].imag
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
                am = 0.5 * (a0 + a1)
                _step_all(w_k, Rr, Ri, wn, Rnr, Rni, deltas, a0.real, a0.imag, am.real,
                          am.imag, a1.real, a1.imag, w_eq_i, Rer, Rei,
                          g1[j], g1m[j], g1[j + 1], g2[j], g2m[j], g2[j + 1],
                          lambda_n[j], lambda_mid[j], lambda_n[j + 1], dt)
                wm, s = _means(weights, wn, Rnr, Rni)
                a1 = base - h_eta * s
            am = 0.5 * (a0 + a1)
            _step_all(w_k, Rr, Ri, wn, Rnr, Rni, deltas, a0.real, a0.imag, am.real, am.imag,
                      a1.real, a1.imag, w_eq_i, Rer, Rei,
                      g1[j], g1m[j], g1[j + 1], g2[j], g2m[j], g2[j + 1],
                      lambda_n[j], lambda_mid[j], lambda_n[j + 1], dt)
            w_mean[j + 1], S_new[j + 1] = _means(weights, wn, Rnr, Rni)
            A_new[j + 1] = a1
            if keep:
                for k in range(n_k):
                    w_classes[k, p, j + 1] = wn[k]
                    R_classes[k, p, j + 1] = complex(Rnr[k], Rni[k])
            w_k, wn = wn, w_k
            Rr, Rnr = Rnr, Rr
            Ri, Rni = Rni, Ri

        if stored:
            w_result[p, :] = w_mean
            A_result[p, :] = A_new
            R_result[p, :] = S_new
            p += 1
        A_old, A_new = A_new, A_old
        S_old, S_new = S_new, S_old

    return w_result, A_result, R_result, w_classes, R_classes
