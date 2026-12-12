"""Tests for mbsolver.two_level.suggest_grid."""

import numpy as np
import pytest

from mbsolver import Pulse, Steps
from mbsolver.two_level import solve_1d, suggest_grid

# A superradiant burst and its first ringing lobes, with a pump pulse and a drop of T1.
CASE = dict(t_max=12.0, eta=10.0, theta0=1e-3, t2=15.0,
            t1=Steps(y=[30.0, 5.0], x0=[6.0], w=[0.5]), pump=Pulse(a=0.05, x0=5.0, w=1.0))


def _error(scheme, nz, nt, ref):
    """Actual error of a run: max |I - I_ref| / max I_ref at the exit (ref on a finer grid)."""
    t_ref, i_ref = ref
    res = solve_1d(**CASE, nz=nz, nt=nt, scheme=scheme)
    return np.max(np.abs(res.intensity[-1] - np.interp(res.time, t_ref, i_ref))) / i_ref.max()


@pytest.fixture(scope="module")
def reference():
    res = solve_1d(**CASE, nz=801, nt=6401, scheme="trapezoid")
    return res.time, res.intensity[-1]


@pytest.mark.parametrize("tol", [0.01, 0.001])
def test_suggested_grid_meets_tolerance(tol, reference):
    g = suggest_grid(nz=17, nt=65, tol=tol, **CASE)
    assert g.converged
    assert g.nz % 2 == 1 and g.nt % 2 == 1
    assert g.runs % 3 == 0
    assert g.error_z == pytest.approx(0.4 * tol, rel=0.1)
    assert g.error_t == pytest.approx(0.4 * tol, rel=0.1)
    assert _error("trapezoid", g.nz, g.nt, reference) <= tol
    # not wastefully fine: halving both grids exceeds the tolerance
    assert _error("trapezoid", (g.nz + 1) // 2, (g.nt + 1) // 2, reference) > tol


def test_suggestion_does_not_depend_much_on_the_first_probe():
    a = suggest_grid(nz=9, nt=33, **CASE)
    b = suggest_grid(nz=201, nt=1601, **CASE)
    assert a.nz == pytest.approx(b.nz, rel=0.15)
    assert a.nt == pytest.approx(b.nt, rel=0.15)
    # a first probe much finer than needed is re-probed near the suggestion (no extrapolation
    # beyond the measured grids), once
    assert b.runs == 6
    assert b.converged


def test_grid_scales_with_the_order():
    """Ten times smaller tol: sqrt(10) more steps per direction (trapezoid), 10 times (euler)."""
    loose = suggest_grid(nz=33, nt=129, tol=0.01, **CASE)
    tight = suggest_grid(nz=33, nt=129, tol=0.001, **CASE)
    assert (tight.nz - 1) / (loose.nz - 1) == pytest.approx(10 ** 0.5, rel=0.15)
    assert (tight.nt - 1) / (loose.nt - 1) == pytest.approx(10 ** 0.5, rel=0.15)


def test_euler(reference):
    g = suggest_grid(nz=33, nt=129, tol=0.1, scheme="euler", **CASE)
    assert g.converged
    assert _error("euler", g.nz, g.nt, reference) <= 0.1
    trap = suggest_grid(nz=33, nt=129, tol=0.1, **CASE)
    assert g.nz * g.nt > 20 * trap.nz * trap.nt


def test_single_round_reports_not_converged():
    g = suggest_grid(nz=5, nt=9, max_rounds=1, **CASE)
    assert g.runs == 3
    assert not g.converged
    assert (g.probe_nz, g.probe_nt) == (5, 9)


def test_no_emission_gives_the_smallest_grid():
    g = suggest_grid(nz=9, nt=9, t_max=10.0, eta=1.0, theta0=0.0, t1=1.0, t2=1.0)
    assert (g.nz, g.nt) == (3, 3)
    assert g.error_z == g.error_t == 0.0
    assert g.converged


def test_ignores_n_planes_and_grid_in_params():
    g = suggest_grid(nz=17, nt=65, n_planes=7, **CASE)
    assert g.converged


@pytest.mark.parametrize("kwargs, message", [
    (dict(tol=0.0), "tol must be positive"),
    (dict(scheme="rk4"), "scheme must be"),
    (dict(max_rounds=0), "max_rounds"),
])
def test_invalid_input(kwargs, message):
    with pytest.raises(ValueError, match=message):
        suggest_grid(nz=9, nt=9, **CASE, **kwargs)


def test_unstable_probe_is_refined():
    """A probe whose run blows up (RK4 step too long for the field) doubles the grid."""
    case = dict(t_max=100.0, eta=1.0, theta0=0.1, t1=1e9, t2=1e9,
                field_in=Pulse(a=5.0, x0=50.0, w=20.0))
    g = suggest_grid(nz=5, nt=9, max_rounds=2, **case)
    assert not g.converged
    assert g.probe_error_t == np.inf
    assert (g.probe_nz, g.probe_nt) == (9, 17)
    g = suggest_grid(nz=5, nt=9, max_rounds=8, **case)
    assert g.converged
    assert np.isfinite(g.error_t)


# estimate_error ---------------------------------------------------------------

from mbsolver.two_level import estimate_error  # noqa: E402


@pytest.mark.parametrize("scheme, nz, nt", [("trapezoid", 33, 257), ("trapezoid", 40, 300),
                                            ("trapezoid", 65, 513), ("euler", 201, 1601)])
def test_estimate_error_is_close_to_the_true_error(scheme, nz, nt, reference):
    est = estimate_error(**CASE, nz=nz, nt=nt, scheme=scheme)
    true = _error(scheme, nz, nt, reference)
    assert est.error == pytest.approx(est.error_z + est.error_t)
    assert 0.7 * true <= est.error <= 3.0 * true


def test_estimate_error_with_the_runs_own_intensity():
    res = solve_1d(**CASE, nz=40, nt=300, scheme="trapezoid")
    a = estimate_error(**CASE, nz=40, nt=300, scheme="trapezoid")
    b = estimate_error(**CASE, nz=40, nt=300, scheme="trapezoid", intensity_exit=res.intensity[-1])
    assert a == b
    with pytest.raises(ValueError):
        estimate_error(**CASE, nz=40, nt=300, scheme="trapezoid", intensity_exit=res.intensity[-1][:-1])
    with pytest.raises(ValueError):
        estimate_error(**CASE, nz=4, nt=300)


def test_estimate_error_halves_as_expected_for_second_order():
    coarse = estimate_error(**CASE, nz=33, nt=257, scheme="trapezoid")
    fine = estimate_error(**CASE, nz=65, nt=513, scheme="trapezoid")
    assert coarse.error / fine.error == pytest.approx(4, rel=0.3)


def test_estimate_error_near_the_stability_limit(reference):
    """nt = 21 is stable but nt = 11 is not: the t part is taken from a run at twice the steps."""
    assert not np.all(np.isfinite(solve_1d(**CASE, nz=65, nt=11, scheme="trapezoid").intensity[-1]))
    est = estimate_error(**CASE, nz=65, nt=21, scheme="trapezoid")
    true = _error("trapezoid", 65, 21, reference)
    assert np.isfinite(est.error)
    assert 0.5 * true <= est.error <= 3.0 * true
    assert np.isnan(estimate_error(**CASE, nz=65, nt=9, scheme="trapezoid").error)  # the run itself
