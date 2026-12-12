"""Second-order scheme, error estimate and grid suggestion of mbsolver.three_level."""

import math

import numpy as np
import pytest

from mbsolver import Pulse
from mbsolver.three_level import CONFIGS, estimate_error, solve_1d, suggest_grid

CASES = {
    "ladder": dict(config="ladder", t_max=200, n_init=(0.05, 0.05, 0.9), eta21=10.0, eta32=10.0,
                   c21=1e-3, c32=1e-3, t1_21=math.inf, t1_32=math.inf, t2_21=30.0, t2_32=30.0),
    "lambda": dict(config="lambda", t_max=200, n_init=(0.3, 0.1, 0.6), eta31=8.0, eta32=12.0,
                   c31=1e-3, c32=1e-3, t1_31=60.0, t1_32=60.0, t2_31=20.0, t2_32=20.0,
                   pump32=Pulse(a=0.01, x0=60, w=10)),
    "v": dict(config="v", t_max=200, n_init=(0.1, 0.4, 0.5), eta21=8.0, eta31=10.0, c21=1e-3,
              c31=1e-3, t1_21=80.0, t1_31=80.0, t2_21=25.0, t2_31=25.0),
}
REF_NT = 6401


@pytest.fixture(scope="module")
def references():
    return {name: solve_1d(**case, nz=401, nt=REF_NT, scheme="trapezoid") for name, case in CASES.items()}


def _error(name, scheme, nz, nt, references):
    ref = references[name]
    res = solve_1d(**CASES[name], nz=nz, nt=nt, scheme=scheme)
    k = (REF_NT - 1) // (nt - 1)
    return max(np.max(np.abs(getattr(res, f"e{p}")[-1] ** 2 - getattr(ref, f"e{p}")[-1][::k] ** 2))
               / np.max(getattr(ref, f"e{p}")[-1] ** 2) for p in CONFIGS[CASES[name]["config"]])


@pytest.mark.parametrize("name", sorted(CASES))
def test_second_order(name, references):
    e1 = _error(name, "trapezoid", 51, 801, references)
    e2 = _error(name, "trapezoid", 101, 1601, references)
    assert math.log2(e1 / e2) == pytest.approx(2.0, abs=0.25)


@pytest.mark.parametrize("name", sorted(CASES))
def test_far_more_accurate_than_euler(name, references):
    assert _error(name, "trapezoid", 51, 801, references) < \
        0.2 * _error(name, "euler", 51, 801, references)


def test_default_is_unchanged():
    a = solve_1d(**CASES["lambda"], nz=31, nt=401)
    b = solve_1d(**CASES["lambda"], nz=31, nt=401, scheme="euler")
    np.testing.assert_array_equal(a.e31, b.e31)
    np.testing.assert_array_equal(a.n32, b.n32)


def test_forbidden_field_stays_zero():
    res = solve_1d(**CASES["v"], nz=31, nt=401, scheme="trapezoid")
    assert np.all(res.e32 == 0.0)


@pytest.mark.parametrize("name", sorted(CASES))
def test_estimate_error(name, references):
    est = estimate_error(**CASES[name], nz=101, nt=1601, scheme="trapezoid")
    true = _error(name, "trapezoid", 101, 1601, references)
    assert est.error == pytest.approx(est.error_z + est.error_t)
    assert 0.7 * true <= est.error <= 3.0 * true


def test_estimate_error_with_the_runs_own_intensities():
    case = CASES["lambda"]
    res = solve_1d(**case, nz=51, nt=801, scheme="trapezoid")
    own = [res.e31[-1] ** 2, res.e32[-1] ** 2]
    assert estimate_error(**case, nz=51, nt=801, scheme="trapezoid", exit_intensities=own) == \
        estimate_error(**case, nz=51, nt=801, scheme="trapezoid")
    with pytest.raises(ValueError):
        estimate_error(**case, nz=51, nt=801, scheme="trapezoid", exit_intensities=own[:1])


def test_suggest_grid_meets_the_tolerance(references):
    g = suggest_grid(**CASES["lambda"], nz=33, nt=201, tol=0.01)
    res = solve_1d(**CASES["lambda"], nz=g.nz, nt=g.nt, scheme="trapezoid")
    ref = references["lambda"]
    t_ref = np.linspace(0.0, 200.0, REF_NT)
    for p in ("31", "32"):
        exact = np.interp(res.time, t_ref, getattr(ref, f"e{p}")[-1] ** 2)
        assert np.max(np.abs(getattr(res, f"e{p}")[-1] ** 2 - exact)) / exact.max() <= 0.01
    assert g.converged
