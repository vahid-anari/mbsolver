"""Tests for the relaxation targets ``w_eq`` and ``R_eq`` of mbsolver.two_level (0.11.0)."""

import math
from pathlib import Path

import numpy as np
import pytest

from mbsolver import Pulse, Steps
from mbsolver.two_level import estimate_error, solve_1d, solve_1d_adiabatic, suggest_grid

DATA = Path(__file__).parent / "data"
SCHEMES = ["euler", "trapezoid"]

# The two cases of tests/data/reference_two_level_0_10.npz, computed with mbsolver 0.10.0.
REFERENCE_CASES = {
    "pumped_steps": dict(t_max=80.0, eta=12.0, theta0=0.02, nz=41, nt=401, n_planes=3,
                         t1=Steps(y=[40.0, 8.0, 20.0], x0=[30.0, 60.0], w=[2.0, 0.0]),
                         t2=Steps(y=[6.0, 2.0], x0=[45.0], w=[3.0]),
                         pump=[Pulse(a=[0.02, 0.01], x0=[15.0, 50.0], w=[4.0, 6.0]), 1e-3],
                         field_in=Pulse(a=1e-3, x0=10.0, w=2.0)),
    "w0R0": dict(t_max=60.0, eta=8.0, w0=0.7, R0=0.05, nz=31, nt=601, n_planes=4,
                 t1=25.0, t2=4.0, pump=Pulse(a=0.01, x0=20.0, w=5.0)),
}
SOLVERS = {"full": solve_1d, "adiabatic": solve_1d_adiabatic}

# A maser that relaxes to an empty medium (w_eq = R_eq = 0): pump train, a smooth T1 step and
# a weak seed field.
EMPTY = dict(t_max=60.0, eta=10.0, theta0=1e-3, t2=15.0, w_eq=0.0, R_eq=0.0,
             t1=Steps(y=[30.0, 5.0], x0=[30.0], w=[1.0]),
             pump=Pulse(a=[0.05, 0.05], x0=[10.0, 25.0], w=[2.0, 2.0]),
             field_in=Pulse(a=1e-4, x0=3.0, w=1.0))


# --------------------------------------------------------------------------------------------
# Defaults: results of 0.10.0, bit for bit
# --------------------------------------------------------------------------------------------
@pytest.mark.parametrize("scheme", SCHEMES)
@pytest.mark.parametrize("solver", SOLVERS)
@pytest.mark.parametrize("case", REFERENCE_CASES)
def test_defaults_reproduce_0_10_0(case, solver, scheme):
    """Without w_eq/R_eq the results are those of mbsolver 0.10.0, bit for bit.

    Compared to 1e-13 of each array's largest value: the last bits may differ between machines
    (fused multiply-add, the math library's expm1); on the machine that made the file the
    runs agree exactly.
    """
    ref = np.load(DATA / "reference_two_level_0_10.npz")
    res = SOLVERS[solver](**REFERENCE_CASES[case], scheme=scheme)
    for name in ("intensity", "w", "R"):
        expected = ref[f"{case}__{solver}__{scheme}__{name}"]
        # stored on Linux/x86: another machine's compiler may fuse a multiply and an add
        # (FMA) and round differently; the differences then grow to ~1e-16 of the array's
        # size over the run (relative to small values near zero they look large, so the
        # tolerance is relative to the largest value); exact equality of the default and
        # the explicit targets on one machine is tested below
        scale = float(np.max(np.abs(expected)))
        np.testing.assert_allclose(getattr(res, name), expected, rtol=0, atol=1e-13 * scale,
                                   err_msg=name)


@pytest.mark.parametrize("scheme", SCHEMES)
@pytest.mark.parametrize("solver", SOLVERS)
def test_initial_values_given_as_targets_change_nothing(solver, scheme):
    """w_eq = w0 and R_eq = R0 given explicitly is the default, bit for bit."""
    case = REFERENCE_CASES["pumped_steps"]
    default = SOLVERS[solver](**case, scheme=scheme)
    theta0 = case["theta0"]
    explicit = SOLVERS[solver](**case, scheme=scheme, w_eq=math.cos(theta0),
                               R_eq=math.sin(theta0))
    for name in ("intensity", "w", "R"):
        np.testing.assert_array_equal(getattr(explicit, name), getattr(default, name))


@pytest.mark.parametrize("solver", SOLVERS)
def test_targets_change_the_result(solver):
    case = REFERENCE_CASES["w0R0"]
    default = SOLVERS[solver](**case)
    for kw in (dict(w_eq=0.0), dict(R_eq=0.0)):
        assert not np.array_equal(SOLVERS[solver](**case, **kw).w, default.w)


# --------------------------------------------------------------------------------------------
# Relaxation without a field
# --------------------------------------------------------------------------------------------
@pytest.mark.parametrize("scheme", SCHEMES)
@pytest.mark.parametrize("w_eq, R_eq", [(0.0, 0.0), (-0.3, 0.1)])
def test_free_relaxation_to_the_targets(scheme, w_eq, R_eq):
    """With no field anywhere (η = 0), w and R decay exponentially to w_eq, R_eq with T1, T2."""
    w0, R0, t1, t2 = 0.8, 0.3, 7.0, 3.0
    res = solve_1d(t_max=30.0, nt=601, nz=5, eta=0.0, w0=w0, R0=R0, t1=t1, t2=t2,
                   w_eq=w_eq, R_eq=R_eq, n_planes=3, scheme=scheme)
    t = res.time
    for p in range(3):
        np.testing.assert_allclose(res.w[p], w_eq + (w0 - w_eq) * np.exp(-t / t1), atol=1e-9)
        np.testing.assert_allclose(res.R[p], R_eq + (R0 - R_eq) * np.exp(-t / t2), atol=1e-9)


@pytest.mark.parametrize("scheme", SCHEMES)
def test_default_targets_hold_the_initial_state(scheme):
    """Without field or pump, the default targets keep the medium where it started."""
    res = solve_1d(t_max=30.0, nt=301, nz=5, eta=0.0, w0=0.8, R0=0.3, t1=7.0, t2=3.0,
                   scheme=scheme)
    np.testing.assert_array_equal(res.w, 0.8)
    np.testing.assert_array_equal(res.R, 0.3)


@pytest.mark.parametrize("scheme, atol", [("euler", 1e-3), ("trapezoid", 1e-8)])
def test_relaxation_with_step_profiles(scheme, atol):
    """T1 and T2 as Steps: w - w_eq and R - R_eq decay as exp(-∫ dt / T).

    Euler holds T at the start of each step (first order in Δt), hence its wider tolerance.
    """
    w0, R0, w_eq, R_eq = 0.9, -0.2, 0.0, 0.05
    t1 = Steps(y=[10.0, 2.0, 6.0], x0=[8.0, 16.0], w=[1.0, 2.0])
    t2 = Steps(y=[1.5, 4.0], x0=[5.0], w=[0.5])
    res = solve_1d(t_max=25.0, nt=2501, nz=3, eta=0.0, w0=w0, R0=R0, t1=t1, t2=t2,
                   w_eq=w_eq, R_eq=R_eq, scheme=scheme)
    fine = np.linspace(0.0, 25.0, 250001)

    def decay(steps):
        rate = 1.0 / steps.evaluate(fine)
        integral = np.concatenate(([0.0], np.cumsum(0.5 * (rate[1:] + rate[:-1]) * np.diff(fine))))
        return np.exp(-integral[::100])

    np.testing.assert_allclose(res.w[-1], w_eq + (w0 - w_eq) * decay(t1), atol=atol)
    np.testing.assert_allclose(res.R[-1], R_eq + (R0 - R_eq) * decay(t2), atol=atol)


@pytest.mark.parametrize("scheme", SCHEMES)
def test_pump_balance_with_target(scheme):
    """For a constant pump, w settles at w_eq + T1 Λ."""
    res = solve_1d(t_max=200, nt=2001, nz=2, eta=1.0, w0=0.5, R0=0.0, w_eq=-0.2, t1=10.0,
                   t2=5.0, pump=0.01, scheme=scheme)
    assert res.w[-1, -1] == pytest.approx(-0.2 + 0.1, rel=1e-6)


def test_infinite_relaxation_times_ignore_the_targets():
    """With T1 = T2 = inf the targets are never reached: results equal the defaults."""
    kw = dict(t_max=40.0, nt=401, nz=21, eta=10.0, theta0=1e-3, t1=math.inf, t2=math.inf,
              field_in=Pulse(a=1e-3, x0=5.0, w=1.0))
    for scheme in SCHEMES:
        a = solve_1d(**kw, scheme=scheme)
        b = solve_1d(**kw, scheme=scheme, w_eq=0.0, R_eq=0.0)
        np.testing.assert_array_equal(a.intensity, b.intensity)


# --------------------------------------------------------------------------------------------
# Adiabatic limit: R = R_eq - T2 A w
# --------------------------------------------------------------------------------------------
@pytest.mark.parametrize("scheme", SCHEMES)
def test_adiabatic_free_relaxation(scheme):
    """No field: R = R_eq at all times, w relaxes exactly as exp(-t/T1) to w_eq."""
    res = solve_1d_adiabatic(t_max=30.0, nt=301, nz=5, eta=0.0, w0=0.8, R0=0.3, t1=7.0,
                             t2=0.5, w_eq=-0.1, R_eq=0.02, n_planes=3, scheme=scheme)
    for plane in res.w:
        np.testing.assert_allclose(plane, -0.1 + 0.9 * np.exp(-res.time / 7.0), rtol=0, atol=1e-13)
    np.testing.assert_array_equal(res.R, 0.02)


@pytest.mark.parametrize("scheme", SCHEMES)
def test_adiabatic_coherence_follows_R_eq(scheme):
    res = solve_1d_adiabatic(t_max=50, nt=501, nz=11, eta=2.0, w0=0.9, R0=0.01, t1=10.0, t2=0.3,
                             R_eq=-0.02, w_eq=0.0, field_in=Pulse(a=0.05, x0=20, w=5),
                             n_planes=11, scheme=scheme)
    np.testing.assert_allclose(res.R[0], -0.02 - 0.3 * res.field_in * res.w[0], rtol=1e-12,
                               atol=1e-15)


@pytest.mark.parametrize("scheme", SCHEMES)
def test_adiabatic_matches_full_solver_with_targets(scheme):
    """With T2 much shorter than everything else, both solvers agree after a few T2."""
    case = dict(t_max=300, nt=6001, nz=201, eta=40.0, theta0=0.003, t1=50.0, t2=0.05,
                w_eq=0.0, R_eq=0.0, pump=Pulse(a=4e-3, x0=100, w=20), scheme=scheme)
    full = solve_1d(**case)
    adiabatic = solve_1d_adiabatic(**case)
    later = full.time > 1.0
    np.testing.assert_allclose(adiabatic.w[:, later], full.w[:, later], atol=2e-3)
    peak = full.intensity[-1].max()
    assert peak > 1e-6
    np.testing.assert_allclose(adiabatic.intensity[-1, later], full.intensity[-1, later],
                               atol=2e-2 * peak)


# --------------------------------------------------------------------------------------------
# Order of the trapezoid scheme with targets
# --------------------------------------------------------------------------------------------
def _orders(runs, stride):
    a, b, c = (r[::s] for r, s in zip(runs, stride))
    return math.log2(np.max(np.abs(a - b)) / np.max(np.abs(b - c)))


def _exit(nz, nt, **extra):
    return solve_1d(**EMPTY, **extra, nz=nz, nt=nt, scheme="trapezoid").intensity[-1]


def test_trapezoid_second_order_in_z_with_targets():
    runs = [_exit(nz, 801) for nz in (41, 81, 161)]
    assert _orders(runs, (1, 1, 1)) == pytest.approx(2.0, abs=0.15)


def test_trapezoid_second_order_in_t_with_targets():
    runs = [_exit(121, nt) for nt in (401, 801, 1601)]
    assert _orders(runs, (1, 2, 4)) == pytest.approx(2.0, abs=0.15)


def test_adiabatic_trapezoid_second_order_with_targets():
    case = dict(t_max=200, eta=5.0, theta0=0.01, t1=1.0, t2=0.5, w_eq=0.0, R_eq=0.0,
                pump=Pulse(a=0.4, x0=50, w=10), field_in=1e-4, scheme="trapezoid")
    runs = [solve_1d_adiabatic(**case, nz=nz, nt=2001).intensity[-1] for nz in (51, 101, 201)]
    assert _orders(runs, (1, 1, 1)) == pytest.approx(2.0, abs=0.15)
    runs = [solve_1d_adiabatic(**case, nz=201, nt=nt).intensity[-1] for nt in (501, 1001, 2001)]
    assert _orders(runs, (1, 2, 4)) == pytest.approx(2.0, abs=0.15)


def test_error_tools_pass_the_targets_on():
    est = estimate_error(**EMPTY, nz=101, nt=801, scheme="trapezoid")
    default = estimate_error(**{k: v for k, v in EMPTY.items() if k not in ("w_eq", "R_eq")},
                             nz=101, nt=801, scheme="trapezoid")
    assert np.isfinite(est.error) and est.error != default.error
    g = suggest_grid(**EMPTY, nz=33, nt=201, tol=0.01)
    assert g.converged


# --------------------------------------------------------------------------------------------
# Validation
# --------------------------------------------------------------------------------------------
@pytest.mark.parametrize("solver", SOLVERS)
@pytest.mark.parametrize("name", ["w_eq", "R_eq"])
@pytest.mark.parametrize("value, error", [
    (math.nan, ValueError), (math.inf, ValueError), (-math.inf, ValueError),
    ("0", TypeError), (True, TypeError), ([0.0], TypeError), (1j, TypeError),
])
def test_invalid_targets(solver, name, value, error):
    with pytest.raises(error, match=name):
        SOLVERS[solver](t_max=10, nt=11, nz=11, eta=1.0, theta0=0.0, t1=1.0, t2=1.0,
                        **{name: value})


@pytest.mark.parametrize("value", [0, 0.0, -1, np.float64(0.25), np.int64(0)])
def test_valid_target_types(value):
    res = solve_1d(t_max=10, nt=1001, nz=3, eta=0.0, w0=1.0, R0=0.0, t1=1.0, t2=1.0,
                   w_eq=value, R_eq=value)
    assert res.w[-1, -1] == pytest.approx(float(value) + (1.0 - float(value)) * math.exp(-10),
                                          abs=1e-6)
