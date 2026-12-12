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

from mbsolver.three_level._kernel_1d import _derivs


@njit(inline="always", nogil=True, cache=True)
def _rk4_linear_E(config, v0, v1, v2, v3, v4, init, e0, e1,
                  pa0, pah, pa1, pb0, pbh, pb1, ta0, tah, ta1, tb0, tbh, tb1,
                  t2_0, t2_h, t2_1, dt):
    """One RK4 step on [t_j, t_{j+1}] with the fields linear from ``e0`` to ``e1``.

    ``v0..v4`` = (na, nb, R21, R31, R32) at t_j; ``e0``, ``e1`` = (E21, E31, E32) at the
    two ends; ``t2_*`` = the three dephasing times at the stage time. Returns the new values.
    """
    n_a0, n_b0, r21_0, r31_0, r32_0 = init[0], init[1], init[2], init[3], init[4]
    m21 = 0.5 * (e0[0] + e1[0])
    m31 = 0.5 * (e0[1] + e1[1])
    m32 = 0.5 * (e0[2] + e1[2])
    h = 0.5 * dt
    a1, b1, c1, d1, f1 = _derivs(config, v0, v1, v2, v3, v4, 0.0, 0.0, 0.0, 0.0, 0.0,
                                 n_a0, n_b0, r21_0, r31_0, r32_0, e0[0], e0[1], e0[2],
                                 pa0, pb0, ta0, tb0, t2_0[0], t2_0[1], t2_0[2])
    a2, b2, c2, d2, f2 = _derivs(config, v0, v1, v2, v3, v4,
                                 h * a1, h * b1, h * c1, h * d1, h * f1,
                                 n_a0, n_b0, r21_0, r31_0, r32_0, m21, m31, m32,
                                 pah, pbh, tah, tbh, t2_h[0], t2_h[1], t2_h[2])
    a3, b3, c3, d3, f3 = _derivs(config, v0, v1, v2, v3, v4,
                                 h * a2, h * b2, h * c2, h * d2, h * f2,
                                 n_a0, n_b0, r21_0, r31_0, r32_0, m21, m31, m32,
                                 pah, pbh, tah, tbh, t2_h[0], t2_h[1], t2_h[2])
    a4, b4, c4, d4, f4 = _derivs(config, v0, v1, v2, v3, v4,
                                 dt * a3, dt * b3, dt * c3, dt * d3, dt * f3,
                                 n_a0, n_b0, r21_0, r31_0, r32_0, e1[0], e1[1], e1[2],
                                 pa1, pb1, ta1, tb1, t2_1[0], t2_1[1], t2_1[2])
    dt6 = dt / 6.0
    return (v0 + dt6 * (a1 + 2.0 * a2 + 2.0 * a3 + a4),
            v1 + dt6 * (b1 + 2.0 * b2 + 2.0 * b3 + b4),
            v2 + dt6 * (c1 + 2.0 * c2 + 2.0 * c3 + c4),
            v3 + dt6 * (d1 + 2.0 * d2 + 2.0 * d3 + d4),
            v4 + dt6 * (f1 + 2.0 * f2 + 2.0 * f3 + f4))


@njit(nogil=True, cache=True)
def _step(config, v, j, init, e0, e1, pump_a, pump_b, t1_a, t1_b, t2,
          pump_a_mid, pump_b_mid, t1_a_mid, t1_b_mid, t2_mid, dt):
    """RK4 step from column ``j`` of ``v`` with the fields ``e0`` -> ``e1``; returns the 5 values."""
    return _rk4_linear_E(config, v[0, j], v[1, j], v[2, j], v[3, j], v[4, j], init, e0, e1,
                         pump_a[j], pump_a_mid[j], pump_a[j + 1],
                         pump_b[j], pump_b_mid[j], pump_b[j + 1],
                         t1_a[j], t1_a_mid[j], t1_a[j + 1],
                         t1_b[j], t1_b_mid[j], t1_b[j + 1],
                         t2[:, j], t2_mid[:, j], t2[:, j + 1], dt)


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
        s = _step(config, v_old, j, init, e0, e1, pump_a, pump_b, t1_a, t1_b, t2,
                  pump_a_mid, pump_b_mid, t1_a_mid, t1_b_mid, t2_mid, dt)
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
                s = _step(config, v_new, j, init, e0, e1, pump_a, pump_b, t1_a, t1_b, t2,
                          pump_a_mid, pump_b_mid, t1_a_mid, t1_b_mid, t2_mid, dt)
                for k in range(3):
                    e1[k] = base[k] + h * eta[k] * s[2 + k]
            s = _step(config, v_new, j, init, e0, e1, pump_a, pump_b, t1_a, t1_b, t2,
                      pump_a_mid, pump_b_mid, t1_a_mid, t1_b_mid, t2_mid, dt)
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
