"""Tests for the numerical schemes of mbsolver.two_level.solve_1d ("euler" and "trapezoid")."""

import math
from pathlib import Path

import numpy as np
import pytest

from mbsolver import Pulse, Steps
from mbsolver import three_level
from mbsolver.two_level import solve_1d

DATA = Path(__file__).parent / "data"

# A superradiant burst with ringing, a pump train and a smooth drop of T1.
PUMPED = dict(t_max=60.0, eta=10.0, theta0=1e-3, t2=15.0,
              t1=Steps(y=[30.0, 5.0], x0=[30.0], w=[1.0]),
              pump=Pulse(a=[0.05, 0.05], x0=[10.0, 25.0], w=[2.0, 2.0]))
# The same medium without pump, relaxing at constant T1.
PLAIN = dict(t_max=60.0, eta=10.0, theta0=1e-3, t1=30.0, t2=15.0)
# Only its first burst (peak at t ≈ 2.7): cheap enough for Euler on fine grids.
FIRST_BURST = dict(PLAIN, t_max=8.0)


def _exit(case, nz, nt, scheme="trapezoid"):
    return solve_1d(**case, nz=nz, nt=nt, scheme=scheme).intensity[-1]


def _orders(runs, stride):
    """log2 of the ratio of successive differences of three runs (common points via ``stride``)."""
    a, b, c = (r[::s] for r, s in zip(runs, stride))
    return math.log2(np.max(np.abs(a - b)) / np.max(np.abs(b - c)))


# --------------------------------------------------------------------------------------------
# Euler: unchanged
# --------------------------------------------------------------------------------------------
def test_euler_is_the_default():
    """scheme="euler" is the default, bit for bit (8.13 match: test_two_level)."""
    default = solve_1d(**PUMPED, nz=31, nt=301, n_planes=4)
    euler = solve_1d(**PUMPED, nz=31, nt=301, n_planes=4, scheme="euler")
    for name in ("intensity", "w", "R"):
        np.testing.assert_array_equal(getattr(euler, name), getattr(default, name))


# --------------------------------------------------------------------------------------------
# Trapezoid
# --------------------------------------------------------------------------------------------
def test_trapezoid_matches_stored_reference():
    """Regression: a stored trapezoid run (checked against an independent implementation)."""
    ref = np.load(DATA / "reference_two_level_trapezoid.npz")
    res = solve_1d(**PUMPED, nt=401, nz=41, field_in=Pulse(a=1e-3, x0=5.0, w=2.0), n_planes=3,
                   scheme="trapezoid")
    for name in ("intensity", "w", "R"):
        np.testing.assert_allclose(getattr(res, name), ref[name], rtol=1e-12, atol=1e-14,
                                   err_msg=name)


@pytest.mark.parametrize("case", [PLAIN, PUMPED], ids=["plain", "pumped"])
def test_trapezoid_second_order_in_z(case):
    runs = [_exit(case, nz, 801) for nz in (41, 81, 161)]
    assert _orders(runs, (1, 1, 1)) == pytest.approx(2.0, abs=0.15)


@pytest.mark.parametrize("case", [PLAIN, PUMPED], ids=["plain", "pumped"])
def test_trapezoid_second_order_in_t(case):
    runs = [_exit(case, 121, nt) for nt in (401, 801, 1601)]
    assert _orders(runs, (1, 2, 4)) == pytest.approx(2.0, abs=0.15)


def test_euler_first_order():
    runs = [_exit(FIRST_BURST, nz, 401, "euler") for nz in (201, 401, 801)]
    assert _orders(runs, (1, 1, 1)) == pytest.approx(1.0, abs=0.1)
    runs = [_exit(FIRST_BURST, 401, nt, "euler") for nt in (401, 801, 1601)]
    assert _orders(runs, (1, 2, 4)) == pytest.approx(1.0, abs=0.1)


def test_schemes_converge_to_the_same_answer():
    """Euler's error against a trapezoid run halves with each doubling of both grids, and its
    Richardson extrapolation (first order) approaches the trapezoid run four times faster."""
    ref = _exit(FIRST_BURST, 401, 3201)
    peak = ref.max()
    grids = [(201, 401), (401, 801), (801, 1601), (1601, 3201)]
    euler = [_exit(FIRST_BURST, nz, nt, "euler") for nz, nt in grids]
    err = [np.max(np.abs(e - ref[::3200 // (nt - 1)])) / peak for e, (_, nt) in zip(euler, grids)]
    for coarse, fine in zip(err, err[1:]):
        assert coarse / fine == pytest.approx(2.0, rel=0.05)
    limit = 2.0 * euler[-1][::2] - euler[-2]
    assert np.max(np.abs(limit - ref[::2])) / peak < 1.5e-3
    assert err[-1] < 0.015


def test_trapezoid_entrance_is_a_bloch_rotation():
    """At z = 0 without relaxation (t1 = t2 = inf) the field rotates the Bloch angle by its area."""
    theta0, a, x0, width = 0.2, 0.05, 40.0, 8.0
    res = solve_1d(t_max=100, nt=2001, nz=3, eta=1.0, theta0=theta0, t1=math.inf, t2=math.inf,
                   field_in=Pulse(a=a, x0=x0, w=width), scheme="trapezoid")
    area = a * width * (np.tanh((res.time - x0) / width) + np.tanh(x0 / width))
    np.testing.assert_allclose(res.w[0], np.cos(theta0 - area), atol=1e-6)
    np.testing.assert_allclose(res.R[0], np.sin(theta0 - area), atol=1e-6)


def test_trapezoid_entrance_field_and_planes():
    """Plane 0 carries the given field exactly; planes and shapes as with Euler."""
    kw = dict(**PUMPED, nz=21, nt=201, field_in=Pulse(a=0.01, x0=5.0, w=2.0), n_planes=5)
    trap = solve_1d(**kw, scheme="trapezoid")
    euler = solve_1d(**kw)
    np.testing.assert_array_equal(trap.intensity[0], trap.field_in ** 2)
    np.testing.assert_array_equal(trap.z, euler.z)
    assert trap.intensity.shape == trap.w.shape == trap.R.shape == (5, 201)


def test_trapezoid_no_coupling_and_relaxation_balance():
    res = solve_1d(t_max=50, nt=501, nz=11, eta=0.0, theta0=0.1, t1=10, t2=5,
                   field_in=Pulse(a=0.1, x0=20, w=5), n_planes=4, scheme="trapezoid")
    for plane in res.intensity:
        np.testing.assert_allclose(plane, res.field_in ** 2, rtol=0, atol=1e-15)
    res = solve_1d(t_max=200, nt=2001, nz=2, eta=1.0, w0=0.0, R0=0.0, t1=10.0, t2=5.0,
                   pump=[0.004, 0.006], scheme="trapezoid")
    assert res.w[-1, -1] == pytest.approx(0.1, rel=1e-6)


def test_trapezoid_small_signal_gain():
    """A weak field grows by ((1 + h) / (1 - h))² per z step, h = η T2 w0 Δz / 2 (second order)."""
    def gain(nz):
        res = solve_1d(t_max=20, nt=1001, nz=nz, eta=4.0, w0=1.0, R0=0.0, field_in=1e-6,
                       t1=50.0, t2=0.5, scheme="trapezoid")
        return res.intensity[-1, -1] / res.intensity[0, -1]
    h = 2.0 / 100 / 2
    assert gain(101) == pytest.approx(((1 + h) / (1 - h)) ** 200, rel=1e-8)
    exact = math.exp(4.0)
    assert abs(gain(51) / exact - 1) / abs(gain(101) / exact - 1) == pytest.approx(4.0, rel=0.02)


# --------------------------------------------------------------------------------------------
# Validation
# --------------------------------------------------------------------------------------------
@pytest.mark.parametrize("scheme", ["Euler", "rk4", "", None])
def test_unknown_scheme(scheme):
    with pytest.raises(ValueError, match="scheme must be"):
        solve_1d(t_max=10, nt=11, nz=11, eta=1.0, theta0=0.0, t1=1.0, t2=1.0, scheme=scheme)


def test_trapezoid_checks_relaxation_times_between_grid_points():
    """A relaxation time that turns non-positive only between grid points is caught as well."""
    with pytest.raises(ValueError, match="t1 must be positive"):
        solve_1d(t_max=10, nt=11, nz=5, eta=1.0, theta0=0.0, t2=1.0,
                 t1=Steps(y=[1.0, -1.0, 1.0], x0=[4.25, 4.75], w=[0.0, 0.0]), scheme="trapezoid")


def test_three_level_checks_its_scheme():
    with pytest.raises(ValueError):
        three_level.solve_1d(config="lambda", t_max=10, nt=11, nz=5, n_init=(0.1, 0.1, 0.8),
                             eta31=1.0, eta32=1.0, t1_31=1.0, t1_32=1.0, t2_31=1.0, t2_32=1.0,
                             scheme="rk4")
