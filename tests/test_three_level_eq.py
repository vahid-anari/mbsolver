"""Separate relaxation targets n_ij_eq and r_ij_eq in mbsolver.three_level."""

import math

import numpy as np
import pytest

from mbsolver import Pulse
from mbsolver.three_level import CONFIGS, estimate_error, solve_1d
from mbsolver.two_level import solve_1d as solve_two_level

ALL = pytest.mark.parametrize("config", sorted(CONFIGS))
SCHEMES = pytest.mark.parametrize("scheme", ["euler", "trapezoid"])
FORBIDDEN = {c: ({"21", "31", "32"} - set(CONFIGS[c])).pop() for c in CONFIGS}
N_INIT = (0.2, 0.3, 0.5)
DIFF = {"21": N_INIT[1] - N_INIT[0], "31": N_INIT[2] - N_INIT[0], "32": N_INIT[2] - N_INIT[1]}


def _base(config, **kw):
    a, b = CONFIGS[config]
    args = dict(config=config, t_max=50, nt=501, nz=11, n_init=N_INIT,
                **{f"eta{a}": 2.0, f"eta{b}": 1.5, f"t1_{a}": 10.0, f"t1_{b}": 20.0,
                   f"t2_{a}": 5.0, f"t2_{b}": 8.0})
    args.update(kw)
    return args


@ALL
@SCHEMES
def test_default_targets_are_the_initial_values(config, scheme):
    """Giving the initial values as targets changes nothing."""
    a, b = CONFIGS[config]
    kw = _base(config, **{f"c{a}": 1e-3, f"c{b}": 2e-3}, scheme=scheme,
               **{f"pump{a}": Pulse(a=1e-3, x0=20, w=5)})
    plain = solve_1d(**kw)
    r0 = {p: {"21": 0.0, "31": 0.0, "32": 0.0}[p] for p in DIFF}
    pops = dict(zip("123", N_INIT))
    r0[a] = 1e-3 * 2 * math.sqrt(pops[a[0]] * pops[a[1]])
    r0[b] = 2e-3 * 2 * math.sqrt(pops[b[0]] * pops[b[1]])
    explicit = solve_1d(**kw, **{f"n{a}_eq": DIFF[a], f"n{b}_eq": DIFF[b]},
                        **{f"r{p}_eq": r0[p] for p in DIFF})
    for name in ("e21", "e31", "e32", "n21", "n31", "n32", "r21", "r31", "r32"):
        assert np.array_equal(getattr(plain, name), getattr(explicit, name)), name


@ALL
@SCHEMES
def test_populations_relax_to_their_targets(config, scheme):
    """Without fields, each allowed difference tends to n_eq + T1 · Λ for a constant pump."""
    a, b = CONFIGS[config]
    res = solve_1d(**_base(config, t_max=400, nt=4001, nz=2, scheme=scheme),
                   **{f"n{a}_eq": -0.25, f"n{b}_eq": 0.0, f"pump{a}": 1e-3, f"pump{b}": 2e-3})
    assert getattr(res, f"n{a}")[-1, -1] == pytest.approx(-0.25 + 10 * 1e-3, rel=1e-6)
    assert getattr(res, f"n{b}")[-1, -1] == pytest.approx(0.0 + 20 * 2e-3, abs=1e-8)
    assert getattr(res, f"n{a}")[-1, 0] == pytest.approx(DIFF[a])


@ALL
@SCHEMES
def test_coherences_relax_to_their_targets(config, scheme):
    """Without fields, every coherence decays exponentially from R⁰ to r_eq with its T2."""
    a, b = CONFIGS[config]
    f = FORBIDDEN[config]
    t2 = {a: 5.0, b: 8.0, f: 3.0}
    targets = {a: 0.0, b: -0.02, f: 0.01}
    res = solve_1d(**_base(config, **{f"eta{a}": 0.0, f"eta{b}": 0.0}, nt=2001, nz=2, scheme=scheme),
                   c21=0.05, c31=0.05, c32=0.05, **{f"t2_{f}": t2[f]},
                   **{f"r{p}_eq": targets[p] for p in DIFF})
    pops = dict(zip("123", N_INIT))
    for p in DIFF:
        r0 = 0.05 * 2 * math.sqrt(pops[p[0]] * pops[p[1]])
        exact = targets[p] + (r0 - targets[p]) * np.exp(-res.time / t2[p])
        np.testing.assert_allclose(getattr(res, f"r{p}")[0], exact, rtol=1e-9, atol=1e-13, err_msg=p)


@ALL
@SCHEMES
@pytest.mark.parametrize("which", [0, 1])
def test_reduces_to_two_level_with_targets(config, scheme, which):
    """With one allowed transition idle, the other follows the two-level model with w_eq, R_eq."""
    a, b = CONFIGS[config]
    p, idle = (a, b) if which == 0 else (b, a)
    pops = dict(zip("123", N_INIT))
    c_p = 1e-3
    r0 = c_p * 2 * math.sqrt(pops[p[0]] * pops[p[1]])
    pump = Pulse(a=2e-3, x0=20, w=6)
    res = solve_1d(**_base(config, **{f"eta{p}": 6.0}, t_max=60, nt=1201, nz=41, scheme=scheme),
                   n_planes=3, **{f"c{p}": c_p, f"pump{p}": pump, f"field{p}_in": 1e-4,
                                  f"n{p}_eq": -0.1, f"r{p}_eq": 2e-4})
    two = solve_two_level(t_max=60, nt=1201, nz=41, eta=6.0, w0=DIFF[p], R0=r0,
                          w_eq=-0.1, R_eq=2e-4,
                          t1=10.0 if p == a else 20.0, t2=5.0 if p == a else 8.0,
                          pump=pump, field_in=-1e-4, n_planes=3, scheme=scheme)
    np.testing.assert_allclose(getattr(res, f"n{p}"), two.w, rtol=1e-9, atol=1e-13)
    np.testing.assert_allclose(getattr(res, f"r{p}"), two.R, rtol=1e-9, atol=1e-13)
    np.testing.assert_allclose(getattr(res, f"e{p}") ** 2, two.intensity, rtol=1e-9, atol=1e-16)
    assert np.all(getattr(res, f"e{idle}") == 0.0)
    assert np.all(getattr(res, f"r{idle}") == 0.0)
    assert np.all(getattr(res, f"r{FORBIDDEN[config]}") == 0.0)


@pytest.mark.parametrize("kwargs, message", [
    (dict(n21_eq=0.0), "n21_eq is not allowed"),
    (dict(n31_eq=math.nan), "must be finite"),
    (dict(r21_eq=math.inf), "must be finite"),
])
def test_invalid_targets(kwargs, message):
    with pytest.raises(ValueError, match=message):
        solve_1d(**_base("lambda"), **kwargs)


def test_targets_pass_through_estimate_error():
    """estimate_error runs solve_1d with the same targets."""
    kw = _base("ladder", n_init=(0.05, 0.05, 0.9), c21=1e-3, c32=1e-3, t_max=20,
               n21_eq=0.0, n32_eq=0.0, r32_eq=0.0)
    kw.pop("nt")
    kw.pop("nz")
    est = estimate_error(nz=21, nt=401, scheme="trapezoid", **kw)
    assert math.isfinite(est.error) and est.error > 0
