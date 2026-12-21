"""Tests for the detuning of mbsolver.two_level (complex coherence and field)."""

import math

import numpy as np
import pytest

from mbsolver import Pulse, Steps
from mbsolver.two_level import estimate_error, solve_1d, solve_1d_adiabatic, suggest_grid

SCHEMES = ("euler", "trapezoid")
SOLVERS = (solve_1d, solve_1d_adiabatic)

# A pumped medium with an entrance pulse and a step in T1 (every term of the equations).
CASE = dict(t_max=30.0, eta=3.0, theta0=1e-3, t2=2.0,
            t1=Steps(y=[30.0, 5.0], x0=[15.0], w=[1.0]),
            pump=Pulse(a=[0.05, 0.05], x0=[10.0, 20.0], w=[2.0, 2.0]),
            field_in=Pulse(a=1e-2, x0=5.0, w=2.0))
# An entrance pulse off resonance through an amplifier; no source at the carrier (R_eq = 0).
PULSE = dict(t_max=12.0, eta=6.0, w0=1.0, R0=0.0, t1=20.0, t2=1.0,
             field_in=Pulse(a=0.05, x0=4.0, w=1.0), detuning=1.5)


# --------------------------------------------------------------------------------------------
# Δ = 0: unchanged
# --------------------------------------------------------------------------------------------
@pytest.mark.parametrize("solver", SOLVERS)
@pytest.mark.parametrize("scheme", SCHEMES)
def test_zero_detuning_is_the_default(solver, scheme):
    """detuning=0 is the real solver, bit for bit, with real R and A."""
    default = solver(**CASE, nz=21, nt=301, n_planes=3, scheme=scheme)
    zero = solver(**CASE, nz=21, nt=301, n_planes=3, scheme=scheme, detuning=0.0)
    for name in ("intensity", "w", "R", "A"):
        np.testing.assert_array_equal(getattr(zero, name), getattr(default, name))
    assert default.R.dtype == np.float64 and default.A.dtype == np.float64
    assert default.detuning == 0.0


@pytest.mark.parametrize("solver", SOLVERS)
@pytest.mark.parametrize("scheme", SCHEMES)
def test_field_is_returned_with_its_sign(solver, scheme):
    """A is the field itself: A² is the intensity, and A at z = 0 is field_in."""
    res = solver(**CASE, nz=21, nt=301, n_planes=3, scheme=scheme)
    np.testing.assert_array_equal(res.A * res.A, res.intensity)
    np.testing.assert_array_equal(res.A[0], res.field_in)
    assert res.A[-1].min() < 0.0 < res.A[-1].max()


@pytest.mark.parametrize("solver", SOLVERS)
@pytest.mark.parametrize("scheme", SCHEMES)
def test_complex_kernel_tends_to_the_real_one(solver, scheme):
    """A vanishing detuning runs the complex kernel and gives the real result to rounding."""
    real = solver(**CASE, nz=21, nt=301, n_planes=3, scheme=scheme)
    tiny = solver(**CASE, nz=21, nt=301, n_planes=3, scheme=scheme, detuning=1e-300)
    assert tiny.R.dtype == np.complex128 and tiny.A.dtype == np.complex128
    assert tiny.w.dtype == np.float64 and tiny.intensity.dtype == np.float64
    for name in ("intensity", "w", "R", "A"):
        scale = np.max(np.abs(getattr(real, name)))
        np.testing.assert_allclose(getattr(tiny, name), getattr(real, name), rtol=0,
                                   atol=1e-12 * scale, err_msg=name)


# --------------------------------------------------------------------------------------------
# Physics of the full equations
# --------------------------------------------------------------------------------------------
@pytest.mark.parametrize("scheme", SCHEMES)
def test_generalized_rabi_oscillation(scheme):
    """Constant field, no relaxation: w = 1 - (A²/Ω²)(1 - cos Ω t), Ω² = A² + Δ²."""
    a, delta = 1.3, 2.1
    omega = math.hypot(a, delta)
    res = solve_1d(t_max=10.0, nt=2001, nz=3, eta=0.0, w0=1.0, R0=0.0, t1=math.inf,
                   t2=math.inf, field_in=a, detuning=delta, scheme=scheme)
    exact = 1.0 - (a / omega) ** 2 * (1.0 - np.cos(omega * res.time))
    for plane in (0, -1):
        np.testing.assert_allclose(res.w[plane], exact, atol=1e-7)
    assert res.w.min() == pytest.approx(1.0 - 2.0 * (a / omega) ** 2, abs=1e-4)


@pytest.mark.parametrize("sign", (1.0, -1.0))
def test_free_coherence_turns_at_the_detuning(sign):
    """Without field and relaxation R(t) = R0 exp(iΔt): the medium is at ω0, not at the carrier."""
    delta = sign * 0.7
    res = solve_1d(t_max=5.0, nt=501, nz=3, eta=0.0, w0=0.6, R0=0.8, t1=math.inf, t2=math.inf,
                   detuning=delta)
    np.testing.assert_allclose(res.R[0], 0.8 * np.exp(1j * delta * res.time), atol=1e-9)
    np.testing.assert_allclose(res.w, 0.6, atol=1e-12)


@pytest.mark.parametrize("scheme", SCHEMES)
def test_bloch_vector_length_is_conserved(scheme):
    """Without relaxation and pump w² + |R|² stays 1 on every plane."""
    res = solve_1d(t_max=8.0, nt=3201, nz=81, eta=10.0, theta0=1e-3, t1=math.inf, t2=math.inf,
                   field_in=Pulse(a=0.3, x0=2.0, w=0.5), detuning=1.0, n_planes=5,
                   scheme=scheme)
    assert res.intensity[-1].max() > 1.0
    np.testing.assert_allclose(res.w ** 2 + np.abs(res.R) ** 2, 1.0, atol=1e-6)


def test_detuning_alone_only_turns_the_phases():
    """No entrance field and no source at the carrier (R_eq = 0): the carrier is arbitrary, so
    intensity and w do not depend on Δ, and A, R carry the factor exp(iΔt)."""
    kw = dict(t_max=8.0, eta=10.0, theta0=1e-3, w_eq=1.0, R_eq=0.0, t1=30.0, t2=15.0,
              nz=201, nt=6401, scheme="trapezoid")
    on = solve_1d(**kw)
    off = solve_1d(**kw, detuning=3.0)
    phase = np.exp(3.0j * on.time)
    peak = on.intensity[-1].max()
    np.testing.assert_allclose(off.intensity[-1], on.intensity[-1], atol=2e-5 * peak)
    np.testing.assert_allclose(off.w[-1], on.w[-1], atol=2e-5)
    np.testing.assert_allclose(off.A[-1], on.A[-1] * phase, atol=2e-5 * math.sqrt(peak))
    np.testing.assert_allclose(off.R[-1], on.R[-1] * phase, atol=2e-5)


def test_emitted_frequency_is_the_transition():
    """The burst of the medium is at ω0: -d(arg A)/dt = -Δ relative to the carrier."""
    delta = 2.0
    res = solve_1d(t_max=6.0, eta=10.0, theta0=1e-3, w_eq=1.0, R_eq=0.0, t1=30.0, t2=15.0,
                   nz=101, nt=3001, scheme="trapezoid", detuning=delta)
    strong = res.intensity[-1] > 0.05 * res.intensity[-1].max()
    shift = -np.gradient(np.unwrap(np.angle(res.A[-1])), res.time)
    # between phase jumps of π at the zeros of the ringing
    assert np.median(shift[strong]) == pytest.approx(-delta, abs=1e-3)


@pytest.mark.parametrize("delta", (1.5, -1.5))
def test_sign_of_the_detuning(delta):
    """Δ → -Δ conjugates R and A (real entrance field and targets); w and the intensity keep."""
    kw = dict(PULSE, nz=41, nt=801, scheme="trapezoid")
    kw.pop("detuning")
    plus = solve_1d(**kw, detuning=delta)
    minus = solve_1d(**kw, detuning=-delta)
    np.testing.assert_allclose(minus.A, np.conj(plus.A), rtol=0, atol=1e-13)
    np.testing.assert_allclose(minus.R, np.conj(plus.R), rtol=0, atol=1e-13)
    np.testing.assert_allclose(minus.w, plus.w, rtol=0, atol=1e-13)
    assert np.abs(plus.A[-1].imag).max() > 1e-3


# --------------------------------------------------------------------------------------------
# Small-signal gain: a Lorentzian line with its dispersion
# --------------------------------------------------------------------------------------------
@pytest.mark.parametrize("solver", SOLVERS)
@pytest.mark.parametrize("delta", (0.5, 2.0, -4.0))
def test_small_signal_gain_is_lorentzian(solver, delta):
    """A weak steady field leaves the medium as A_in exp(η T2 w / (1 - iΔT2))."""
    eta, t2, a_in = 4.0, 0.5, 1e-6
    res = solver(t_max=20.0, nt=2001, nz=201, eta=eta, w0=1.0, R0=0.0, t1=50.0, t2=t2,
                 field_in=a_in, detuning=delta, scheme="trapezoid")
    exact = np.exp(eta * t2 / (1.0 - 1j * delta * t2))
    assert res.A[-1, -1] / a_in == pytest.approx(exact, rel=1e-4)
    gain = eta * t2 / (1.0 + (delta * t2) ** 2)
    assert math.log(res.intensity[-1, -1] / a_in ** 2) == pytest.approx(2.0 * gain, rel=1e-4)
    assert np.angle(res.A[-1, -1]) == pytest.approx(gain * delta * t2, rel=1e-4)


@pytest.mark.parametrize("solver", SOLVERS)
def test_gain_falls_off_resonance(solver):
    """The exit intensity of a weak field decreases with |Δ|."""
    exits = [solver(t_max=20.0, nt=801, nz=101, eta=4.0, w0=1.0, R0=0.0, t1=50.0, t2=0.5,
                    field_in=1e-6, detuning=d, scheme="trapezoid").intensity[-1, -1]
             for d in (0.0, 1.0, 2.0, 4.0)]
    assert all(a > b for a, b in zip(exits, exits[1:]))


# --------------------------------------------------------------------------------------------
# Order of accuracy
# --------------------------------------------------------------------------------------------
def _order(make, grids):
    a, b, c = (make(n) for n in grids)
    return math.log2(np.max(np.abs(a - b[::2])) / np.max(np.abs(b[::2] - c[::4])))


@pytest.mark.parametrize("solver", SOLVERS)
@pytest.mark.parametrize("scheme, order", (("euler", 1.0), ("trapezoid", 2.0)))
def test_order_in_time(solver, scheme, order):
    """Halving Δt divides the error of the complex exit field by 2 (Euler) or 4 (trapezoid)."""
    def make(nt):
        return solver(**PULSE, nz=41, nt=nt, scheme=scheme).A[-1]

    assert _order(make, (801, 1601, 3201)) == pytest.approx(order, abs=0.15)


@pytest.mark.parametrize("solver", SOLVERS)
@pytest.mark.parametrize("scheme, order", (("euler", 1.0), ("trapezoid", 2.0)))
def test_order_in_z(solver, scheme, order):
    """Halving Δz divides the error of the complex exit field by 2 (Euler) or 4 (trapezoid)."""
    def make(nz):
        return solver(**PULSE, nz=nz, nt=801, scheme=scheme).A[-1]

    a, b, c = (make(n) for n in (41, 81, 161))
    measured = math.log2(np.max(np.abs(a - b)) / np.max(np.abs(b - c)))
    assert measured == pytest.approx(order, abs=0.15)


# --------------------------------------------------------------------------------------------
# Adiabatic limit
# --------------------------------------------------------------------------------------------
@pytest.mark.parametrize("scheme", SCHEMES)
def test_adiabatic_coherence_is_slaved(scheme):
    """The returned R is (R_eq - T2 A w) / (1 - iΔT2) at every stored point."""
    delta = 0.8
    res = solve_1d_adiabatic(**CASE, nz=21, nt=301, n_planes=3, scheme=scheme, detuning=delta)
    r_eq = math.sin(CASE["theta0"])
    expected = (r_eq - res.t2 * res.A * res.w) / (1.0 - 1j * delta * res.t2)
    np.testing.assert_allclose(res.R, expected, rtol=1e-12, atol=1e-15)


def test_adiabatic_matches_full_equations_for_short_t2():
    """With T2 short against the pulse, the limit follows the full equations off resonance."""
    kw = dict(t_max=40.0, eta=40.0, w0=1.0, R0=0.0, t1=20.0, t2=0.05,
              field_in=Pulse(a=0.02, x0=15.0, w=4.0), detuning=12.0, nz=81, nt=8001,
              scheme="trapezoid")
    full = solve_1d(**kw)
    limit = solve_1d_adiabatic(**kw)
    peak = np.abs(full.A[-1]).max()
    assert peak > 2.0 * 0.02
    np.testing.assert_allclose(limit.A[-1], full.A[-1], atol=0.02 * peak)
    np.testing.assert_allclose(limit.w[-1], full.w[-1], atol=0.02)


def test_adiabatic_is_stable_for_a_strong_field():
    """The exact step of w keeps the limit stable where T2 |A|² Δt is large, also off resonance."""
    res = solve_1d_adiabatic(t_max=20.0, nt=201, nz=21, eta=2.0, w0=1.0, R0=0.0, t1=5.0, t2=2.0,
                             field_in=30.0, detuning=0.3)
    assert np.all(np.isfinite(res.A)) and np.all(np.isfinite(res.w))
    assert np.all(np.abs(res.w) <= 1.0 + 1e-12)


# --------------------------------------------------------------------------------------------
# Arguments and the grid tools
# --------------------------------------------------------------------------------------------
@pytest.mark.parametrize("solver", SOLVERS)
@pytest.mark.parametrize("bad, error", ((math.inf, ValueError), (math.nan, ValueError),
                                        ("1", TypeError), (None, TypeError), (True, TypeError),
                                        (1j, TypeError)))
def test_invalid_detuning(solver, bad, error):
    with pytest.raises(error, match="detuning"):
        solver(**CASE, nz=5, nt=11, detuning=bad)


@pytest.mark.parametrize("solver", SOLVERS)
def test_result_records_the_detuning(solver):
    res = solver(**CASE, nz=11, nt=301, detuning=2)
    assert res.detuning == 2.0 and isinstance(res.detuning, float)
    np.testing.assert_allclose(res.intensity, np.abs(res.A) ** 2, rtol=1e-14)


@pytest.mark.parametrize("adiabatic", (False, True))
def test_estimate_error_and_suggest_grid_pass_the_detuning(adiabatic):
    params = dict(PULSE)
    est = estimate_error(nz=41, nt=401, scheme="trapezoid", adiabatic=adiabatic, **params)
    solver = solve_1d_adiabatic if adiabatic else solve_1d
    run = solver(nz=41, nt=401, scheme="trapezoid", **params).intensity[-1]
    fine = solver(nz=161, nt=1601, scheme="trapezoid", **params).intensity[-1][::4]
    true = np.max(np.abs(run - fine)) / fine.max()
    assert 0.3 * true < est.error < 4.0 * true
    on_resonance = estimate_error(nz=41, nt=401, scheme="trapezoid", adiabatic=adiabatic,
                                  **dict(params, detuning=0.0))
    assert est.error != on_resonance.error
    grid = suggest_grid(nz=21, nt=101, tol=0.01, scheme="trapezoid", adiabatic=adiabatic,
                        **params)
    final = solver(nz=grid.nz, nt=grid.nt, scheme="trapezoid", **params).intensity[-1]
    ref = solver(nz=4 * (grid.nz - 1) + 1, nt=4 * (grid.nt - 1) + 1, scheme="trapezoid",
                 **params).intensity[-1][::4]
    assert np.max(np.abs(final - ref)) / ref.max() < 0.01
