"""Three-level Maxwell-Bloch equations in one dimension, second-order kernel (numba).

Same equations, variables and loop order (z outer, t inner) as ``_kernel_1d``. Scheme as the
two-level second-order kernel (``mbsolver.two_level._kernel_1d_trapezoid``):

* z: trapezoid, ``E_ij,i = E_ij,i-1 + (Δz/2) η_ij (R_ij,i-1 + R_ij,i)`` at the same time;
* t: RK4 for ``(na, nb, R21, R31, R32)`` with the three fields linear in time over the step
  (E_j, (E_j + E_{j+1})/2, E_{j+1}) and the pumps and relaxation times at the stage times
  (t_j, t_j + Δt/2, t_{j+1});
* the local coupling of the fields and coherences at t_{j+1} is solved by ``n_iter``
  fixed-point sweeps (Bloch -> fields), then a last Bloch step with the final fields.

Second order in Δz and Δt.
"""

from __future__ import annotations

import numpy as np
from numba import njit

from mbsolver.three_level._kernel_1d import LAMBDA, V


@njit(inline="always", nogil=True, cache=True)
def _derivs(config, na, nb, R21, R31, R32, kna, knb, kR21, kR31, kR32,
            na_0, nb_0, R21_0, R31_0, R32_0, E21, E31, E32,
            pump_a, pump_b, g1_a, g1_b, g2_21, g2_31, g2_32):
    """Right-hand sides as ``_kernel_1d._derivs``, with relaxation *rates* (1/T) instead of
    times, so that the stage-dependent relaxation needs no division."""
    xa = na + kna
    xb = nb + knb
    x21 = R21 + kR21
    x31 = R31 + kR31
    x32 = R32 + kR32
    W21 = 0.5 * E21 * x21
    W31 = 0.5 * E31 * x31
    W32 = 0.5 * E32 * x32
    if config == LAMBDA:
        n31, n32 = xa, xb
        n21 = xa - xb
        coh_a = -(2.0 * W31 + W32)
        coh_b = -(W31 + 2.0 * W32)
    elif config == V:
        n21, n31 = xa, xb
        n32 = xb - xa
        coh_a = -(2.0 * W21 + W31)
        coh_b = -(W21 + 2.0 * W31)
    else:
        n21, n32 = xa, xb
        n31 = xa + xb
        coh_a = -(2.0 * W21 - W32)
        coh_b = -(2.0 * W32 - W21)
    return (
        coh_a - (xa - na_0) * g1_a + pump_a,
        coh_b - (xb - nb_0) * g1_b + pump_b,
        E21 * n21 + 0.5 * (E31 * x32 + E32 * x31) - (x21 - R21_0) * g2_21,
        E31 * n31 + 0.5 * (E21 * x32 - E32 * x21) - (x31 - R31_0) * g2_31,
        E32 * n32 - 0.5 * (E21 * x31 + E31 * x21) - (x32 - R32_0) * g2_32,
    )


@njit(inline="always", nogil=True, cache=True)
def _step(config, v, j, init, e21a, e31a, e32a, e21b, e31b, e32b, pa, pa_m, pb, pb_m, ta, ta_m, tb, tb_m, t2, t2_m, dt):
    """One RK4 step from column ``j`` of ``v`` = (na, nb, R21, R31, R32) to ``j + 1``.

    The fields are linear from ``(e21a, e31a, e32a)`` to ``(e21b, e31b, e32b)`` = (E21, E31, E32) over the step; pumps
    ``pa``, ``pb``, relaxation *rates* ``ta``, ``tb`` (1/T1) and dephasing rates ``t2`` (1/T2,
    3 rows) are taken at the stage times: index ``j``, the midpoint arrays (``*_m``) and ``j + 1``.
    Returns the five new values.
    """
    x0, x1, x2, x3, x4 = v[0, j], v[1, j], v[2, j], v[3, j], v[4, j]
    n_a0, n_b0, r21_0, r31_0, r32_0 = init[0], init[1], init[2], init[3], init[4]
    m21 = 0.5 * (e21a + e21b)
    m31 = 0.5 * (e31a + e31b)
    m32 = 0.5 * (e32a + e32b)
    h = 0.5 * dt
    a1, b1, c1, d1, f1 = _derivs(config, x0, x1, x2, x3, x4, 0.0, 0.0, 0.0, 0.0, 0.0,
                                 n_a0, n_b0, r21_0, r31_0, r32_0, e21a, e31a, e32a,
                                 pa[j], pb[j], ta[j], tb[j], t2[0, j], t2[1, j], t2[2, j])
    a2, b2, c2, d2, f2 = _derivs(config, x0, x1, x2, x3, x4,
                                 h * a1, h * b1, h * c1, h * d1, h * f1,
                                 n_a0, n_b0, r21_0, r31_0, r32_0, m21, m31, m32,
                                 pa_m[j], pb_m[j], ta_m[j], tb_m[j], t2_m[0, j], t2_m[1, j], t2_m[2, j])
    a3, b3, c3, d3, f3 = _derivs(config, x0, x1, x2, x3, x4,
                                 h * a2, h * b2, h * c2, h * d2, h * f2,
                                 n_a0, n_b0, r21_0, r31_0, r32_0, m21, m31, m32,
                                 pa_m[j], pb_m[j], ta_m[j], tb_m[j], t2_m[0, j], t2_m[1, j], t2_m[2, j])
    k = j + 1
    a4, b4, c4, d4, f4 = _derivs(config, x0, x1, x2, x3, x4,
                                 dt * a3, dt * b3, dt * c3, dt * d3, dt * f3,
                                 n_a0, n_b0, r21_0, r31_0, r32_0, e21b, e31b, e32b,
                                 pa[k], pb[k], ta[k], tb[k], t2[0, k], t2[1, k], t2[2, k])
    dt6 = dt / 6.0
    return (x0 + dt6 * (a1 + 2.0 * a2 + 2.0 * a3 + a4),
            x1 + dt6 * (b1 + 2.0 * b2 + 2.0 * b3 + b4),
            x2 + dt6 * (c1 + 2.0 * c2 + 2.0 * c3 + c4),
            x3 + dt6 * (d1 + 2.0 * d2 + 2.0 * d3 + d4),
            x4 + dt6 * (f1 + 2.0 * f2 + 2.0 * f3 + f4))


@njit(nogil=True, cache=True)
def solve_kernel(config, t, dt, z, dz, n_z_planes, init, field_in, pump_a, pump_b,
                 t1_a, t1_b, t2, eta, pump_a_mid, pump_b_mid, t1_a_mid, t1_b_mid, t2_mid,
                 n_iter):
    """Advance the system over the grid (second-order scheme).

    Args as ``_kernel_1d.solve_kernel``, plus the pumps and relaxation times at the step
    midpoints ``t_j + dt/2`` (shape ``(nt - 1,)``, ``t2_mid`` ``(3, nt - 1)``) and ``n_iter``,
    the fixed-point sweeps for the field-matter coupling at each point (2).

    Returns:
        ``(v, E)`` as ``_kernel_1d.solve_kernel``.
    """
    nt = len(t)
    nz = len(z)
    z_planes = np.linspace(0.0, 1.0, n_z_planes)
    z_plane_indices = np.rint(z_planes * (nz - 1)).astype(np.int64)
    h = 0.5 * dz
    # rates instead of times: no division inside the RK4 stages
    t1_a, t1_b, t2 = 1.0 / t1_a, 1.0 / t1_b, 1.0 / t2
    t1_a_mid, t1_b_mid, t2_mid = 1.0 / t1_a_mid, 1.0 / t1_b_mid, 1.0 / t2_mid

    v_old = np.empty((5, nt), dtype=np.float64)
    v_new = np.empty((5, nt), dtype=np.float64)
    E_old = field_in.copy()
    E_new = np.empty((3, nt), dtype=np.float64)
    e0 = np.empty(3, dtype=np.float64)
    e1 = np.empty(3, dtype=np.float64)
    base = np.empty(3, dtype=np.float64)

    v_result = np.empty((n_z_planes, 5, nt), dtype=np.float64)
    E_result = np.empty((n_z_planes, 3, nt), dtype=np.float64)

    # plane 0: fields given
    v_old[:, 0] = init
    for j in range(nt - 1):
        for k in range(3):
            e0[k] = E_old[k, j]
            e1[k] = E_old[k, j + 1]
        s = _step(config, v_old, j, init, e0[0], e0[1], e0[2], e1[0], e1[1], e1[2], pump_a, pump_a_mid, pump_b, pump_b_mid,
                  t1_a, t1_a_mid, t1_b, t1_b_mid, t2, t2_mid, dt)
        for m in range(5):
            v_old[m, j + 1] = s[m]
    v_result[0] = v_old
    E_result[0] = E_old
    p = 1

    for i in range(1, nz):
        v_new[:, 0] = init
        for k in range(3):
            E_new[k, 0] = E_old[k, 0] + h * eta[k] * (v_old[2 + k, 0] + init[2 + k])

        for j in range(nt - 1):
            for k in range(3):
                e0[k] = E_new[k, j]
                base[k] = E_old[k, j + 1] + h * eta[k] * v_old[2 + k, j + 1]
                e1[k] = e0[k]
            for _ in range(n_iter):
                s = _step(config, v_new, j, init, e0[0], e0[1], e0[2], e1[0], e1[1], e1[2], pump_a, pump_a_mid, pump_b, pump_b_mid,
                          t1_a, t1_a_mid, t1_b, t1_b_mid, t2, t2_mid, dt)
                for k in range(3):
                    e1[k] = base[k] + h * eta[k] * s[2 + k]
            s = _step(config, v_new, j, init, e0[0], e0[1], e0[2], e1[0], e1[1], e1[2], pump_a, pump_a_mid, pump_b, pump_b_mid,
                      t1_a, t1_a_mid, t1_b, t1_b_mid, t2, t2_mid, dt)
            for m in range(5):
                v_new[m, j + 1] = s[m]
            for k in range(3):
                E_new[k, j + 1] = e1[k]

        if p < n_z_planes and z_plane_indices[p] == i:
            v_result[p] = v_new
            E_result[p] = E_new
            p += 1

        v_old, v_new = v_new, v_old
        E_old, E_new = E_new, E_old

    return v_result, E_result
