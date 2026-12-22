"""Tests for detuning classes in mbsolver.two_level.solve_1d (inhomogeneous broadening)."""

import math
import warnings

import numpy as np
import pytest

from mbsolver import Pulse
from mbsolver.two_level import (doppler_classes, estimate_error, solve_1d, solve_1d_adiabatic,
                                suggest_grid)

SCHEMES = ("euler", "trapezoid")
# An entrance pulse off resonance through an amplifier.
PULSE = dict(t_max=12.0, eta=6.0, w0=1.0, R0=0.0, t1=20.0, t2=1.0,
             field_in=Pulse(a=0.05, x0=4.0, w=1.0))
# A superradiant burst without relaxation.
BURST = dict(t_max=8.0, eta=20.0, theta0=1e-3, t1=math.inf, t2=math.inf)


# --------------------------------------------------------------------------------------------
# doppler_classes
# --------------------------------------------------------------------------------------------
def test_doppler_classes_values():
    detuning, weights = doppler_classes(sigma=2.0, n=5, span=3.0, center=1.0)
    np.testing.assert_allclose(detuning, [-5.0, -2.0, 1.0, 4.0, 7.0])
    shape = np.exp(-0.5 * np.array([-3.0, -1.5, 0.0, 1.5, 3.0]) ** 2)
    np.testing.assert_allclose(weights, shape / shape.sum())
    assert weights.sum() == pytest.approx(1.0)


def test_doppler_classes_moments():
    detuning, weights = doppler_classes(sigma=1.5, n=201, span=6.0, center=-0.4)
    mean = np.sum(weights * detuning)
    assert mean == pytest.approx(-0.4, abs=1e-12)
    assert np.sum(weights * (detuning - mean) ** 2) == pytest.approx(1.5 ** 2, rel=1e-6)


@pytest.mark.parametrize("bad", (dict(sigma=0.0), dict(sigma=-1.0), dict(sigma=math.inf),
                                 dict(n=1), dict(n=2.5), dict(n=True), dict(span=0.0),
                                 dict(center=math.nan)))
def test_doppler_classes_invalid(bad):
    with pytest.raises((ValueError, TypeError)):
        doppler_classes(**{**dict(sigma=1.0, n=11), **bad})


# --------------------------------------------------------------------------------------------
# Reduction to one detuning
# --------------------------------------------------------------------------------------------
@pytest.mark.parametrize("scheme", SCHEMES)
def test_one_class_is_the_detuned_solver(scheme):
    single = solve_1d(**PULSE, nz=41, nt=801, n_planes=3, scheme=scheme, detuning=1.5)
    one = solve_1d(**PULSE, nz=41, nt=801, n_planes=3, scheme=scheme, detuning=[1.5])
    for name in ("intensity", "w", "R", "A"):
        np.testing.assert_allclose(getattr(one, name), getattr(single, name), rtol=0,
                                   atol=1e-14, err_msg=name)
    np.testing.assert_array_equal(one.detuning, [1.5])
    np.testing.assert_array_equal(one.weights, [1.0])
    assert one.w_classes is None and one.R_classes is None and single.weights is None


@pytest.mark.parametrize("scheme", SCHEMES)
def test_one_class_on_resonance_is_the_real_solver(scheme):
    real = solve_1d(**BURST, nz=41, nt=801, scheme=scheme)
    one = solve_1d(**BURST, nz=41, nt=801, scheme=scheme, detuning=[0.0])
    np.testing.assert_allclose(one.A, real.A, rtol=0, atol=1e-12 * np.abs(real.A).max())
    np.testing.assert_allclose(one.w, real.w, rtol=0, atol=1e-12)


@pytest.mark.parametrize("scheme", SCHEMES)
def test_equal_classes_are_one_class(scheme):
    """Splitting a class into parts with the same detuning changes nothing."""
    single = solve_1d(**PULSE, nz=41, nt=801, scheme=scheme, detuning=1.5)
    split = solve_1d(**PULSE, nz=41, nt=801, scheme=scheme, detuning=[1.5, 1.5, 1.5],
                     weights=[1.0, 2.0, 3.0], store_classes=True)
    for name in ("A", "w", "R"):
        np.testing.assert_allclose(getattr(split, name), getattr(single, name), rtol=0,
                                   atol=1e-13, err_msg=name)
    np.testing.assert_allclose(split.weights, [1 / 6, 2 / 6, 3 / 6])
    for k in range(3):
        np.testing.assert_allclose(split.w_classes[k], single.w, rtol=0, atol=1e-13)
        np.testing.assert_allclose(split.R_classes[k], single.R, rtol=0, atol=1e-13)


@pytest.mark.parametrize("scheme", SCHEMES)
def test_order_and_default_weights(scheme):
    """Classes can be given in any order; without weights they are equal."""
    kw = dict(PULSE, nz=21, nt=401, scheme=scheme)
    a = solve_1d(**kw, detuning=[-1.0, 0.5, 2.0], weights=[1.0, 1.0, 1.0])
    b = solve_1d(**kw, detuning=np.array([2.0, -1.0, 0.5]))
    np.testing.assert_allclose(b.A, a.A, rtol=0, atol=1e-13)
    np.testing.assert_allclose(b.weights, [1 / 3] * 3)


# --------------------------------------------------------------------------------------------
# Physics
# --------------------------------------------------------------------------------------------
@pytest.mark.parametrize("scheme", SCHEMES)
def test_free_polarization_decays_as_a_gaussian(scheme):
    """Without field the polarization Σ g_k R_k dephases as exp(-σ²t²/2) (inhomogeneous T2*)."""
    sigma = 2.0
    detuning, weights = doppler_classes(sigma=sigma, n=81, span=5.0)
    res = solve_1d(t_max=3.0, nt=601, nz=3, eta=0.0, w0=0.0, R0=1.0, t1=math.inf, t2=math.inf,
                   detuning=detuning, weights=weights, store_classes=True, scheme=scheme)
    np.testing.assert_allclose(res.R[0], np.exp(-0.5 * (sigma * res.time) ** 2), atol=1e-5)
    np.testing.assert_allclose(np.abs(res.R_classes), 1.0, atol=1e-8)  # each class keeps |R|


def test_discrete_classes_rephase():
    """Evenly spaced classes come back in phase at t = 2π/δ: the artefact the warning is for."""
    detuning, weights = doppler_classes(sigma=2.0, n=13, span=3.0)
    period = 2 * math.pi / (detuning[1] - detuning[0])
    with pytest.warns(RuntimeWarning, match="rephase"):
        res = solve_1d(t_max=period, nt=2001, nz=3, eta=0.0, w0=0.0, R0=1.0, t1=math.inf,
                       t2=math.inf, detuning=detuning, weights=weights)
    assert abs(res.R[0, 1000]) < 1e-2
    assert abs(res.R[0, -1]) == pytest.approx(1.0, abs=1e-6)


def test_rephasing_warning_only_when_it_matters():
    detuning, weights = doppler_classes(sigma=2.0, n=13, span=3.0)
    period = 2 * math.pi / (detuning[1] - detuning[0])
    kw = dict(nt=201, nz=3, eta=0.0, w0=0.0, R0=1.0, t1=math.inf, detuning=detuning,
              weights=weights)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        solve_1d(t_max=0.4 * period, t2=math.inf, **kw)       # short run
        solve_1d(t_max=2.0 * period, t2=period / 6.0, **kw)   # damped before it rephases
        solve_1d(t_max=2.0 * period, t2=math.inf, **dict(kw, detuning=[0.0, 1.0, 3.0],
                                                         weights=None))  # a few components
        uneven = np.sort(detuning) + 0.01 * np.arange(13) ** 2
        solve_1d(t_max=2.0 * period, t2=math.inf, **dict(kw, detuning=uneven))
    with pytest.warns(RuntimeWarning, match="Use more classes"):
        solve_1d(t_max=0.6 * period, t2=math.inf, **kw)


@pytest.mark.parametrize("scheme", SCHEMES)
def test_small_signal_gain_is_the_sum_of_lorentzians(scheme):
    """A weak steady field leaves as A_in exp(η T2 w Σ g_k / (1 - iΔ_k T2)) (a Voigt line)."""
    eta, t2, a_in = 4.0, 0.5, 1e-6
    detuning, weights = doppler_classes(sigma=1.5, n=61, span=4.0, center=0.7)
    res = solve_1d(t_max=20.0, nt=2001, nz=401, eta=eta, w0=1.0, R0=0.0, t1=50.0, t2=t2,
                   field_in=a_in, detuning=detuning, weights=weights, scheme=scheme)
    exact = np.exp(eta * t2 * np.sum(weights / (1.0 - 1j * detuning * t2)))
    assert res.A[-1, -1] / a_in == pytest.approx(exact, rel=5e-3 if scheme == "euler" else 1e-4)


def test_broadening_lowers_the_gain():
    exits = []
    for sigma in (0.5, 2.0, 8.0):
        detuning, weights = doppler_classes(sigma=sigma, n=81, span=4.0)
        exits.append(solve_1d(t_max=20.0, nt=801, nz=101, eta=4.0, w0=1.0, R0=0.0, t1=50.0,
                              t2=0.5, field_in=1e-6, detuning=detuning, weights=weights,
                              scheme="trapezoid").intensity[-1, -1])
    assert exits[0] > exits[1] > exits[2] > 1e-12


def test_broadening_delays_and_weakens_the_burst():
    """A line wider than the burst rate spoils the superradiant burst."""
    peaks, times = [], []
    for sigma in (None, 1.0, 3.0):
        extra = {}
        if sigma is not None:
            detuning, weights = doppler_classes(sigma=sigma, n=81, span=4.0)
            extra = dict(detuning=detuning, weights=weights)
        res = solve_1d(**BURST, nz=81, nt=3201, scheme="trapezoid", **extra)
        peaks.append(res.intensity[-1].max())
        times.append(res.time[res.intensity[-1].argmax()])
    assert peaks[0] > peaks[1] > peaks[2]
    assert times[0] < times[1] < times[2]


def test_symmetric_line_keeps_the_field_real():
    """Classes symmetric about the carrier: the imaginary parts cancel, A stays real."""
    detuning, weights = doppler_classes(sigma=1.0, n=41, span=4.0)
    res = solve_1d(**BURST, nz=41, nt=1601, scheme="trapezoid", detuning=detuning,
                   weights=weights, store_classes=True)
    assert np.abs(res.A.imag).max() < 1e-12 * np.abs(res.A).max()
    np.testing.assert_allclose(res.w_classes[::-1], res.w_classes, rtol=0, atol=1e-12)
    np.testing.assert_allclose(res.R_classes[::-1], np.conj(res.R_classes), rtol=0, atol=1e-12)


@pytest.mark.parametrize("scheme", SCHEMES)
def test_means_and_conservation(scheme):
    """res.w, res.R are the weighted means; without relaxation each class keeps w² + |R|² = 1."""
    detuning, weights = doppler_classes(sigma=1.0, n=21, span=3.0, center=0.5)
    res = solve_1d(**BURST, nz=81, nt=3201, n_planes=3, scheme=scheme, detuning=detuning,
                   weights=weights, store_classes=True)
    assert res.w_classes.shape == res.R_classes.shape == (21, 3, 3201)
    np.testing.assert_allclose(np.tensordot(weights, res.w_classes, 1), res.w, atol=1e-13)
    np.testing.assert_allclose(np.tensordot(weights, res.R_classes, 1), res.R, atol=1e-13)
    np.testing.assert_allclose(res.w_classes ** 2 + np.abs(res.R_classes) ** 2, 1.0, atol=1e-5)
    assert res.w[-1].min() < 0.9  # a real burst
    np.testing.assert_array_equal(res.intensity, res.A.real ** 2 + res.A.imag ** 2)


def test_strong_pulse_burns_a_hole():
    """A long weak pulse saturates the classes near its frequency and leaves the wings."""
    detuning, weights = doppler_classes(sigma=4.0, n=81, span=3.0)
    res = solve_1d(t_max=40.0, nt=4001, nz=3, eta=0.0, w0=1.0, R0=0.0, t1=math.inf, t2=2.0,
                   field_in=Pulse(a=0.3, x0=20.0, w=8.0), detuning=detuning, weights=weights,
                   store_classes=True, scheme="trapezoid")
    final = res.w_classes[:, 0, -1]
    centre, wing = final[40], final[[0, -1]]
    assert centre < 0.5 and np.all(wing > 0.97)
    assert np.all(np.diff(final[:41]) < 1e-9)  # deepest at the pulse frequency


# --------------------------------------------------------------------------------------------
# Order of accuracy
# --------------------------------------------------------------------------------------------
@pytest.mark.parametrize("scheme, order", (("euler", 1.0), ("trapezoid", 2.0)))
def test_order_in_time_and_z(scheme, order):
    detuning, weights = doppler_classes(sigma=1.0, n=9, span=3.0, center=0.5)
    kw = dict(PULSE, scheme=scheme, detuning=detuning, weights=weights)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        a, b, c = (solve_1d(**kw, nz=41, nt=nt).A[-1][::s]
                   for nt, s in ((801, 1), (1601, 2), (3201, 4)))
        assert math.log2(np.abs(a - b).max() / np.abs(b - c).max()) == pytest.approx(order, abs=0.15)
        a, b, c = (solve_1d(**kw, nz=nz, nt=801).A[-1] for nz in (41, 81, 161))
        assert math.log2(np.abs(a - b).max() / np.abs(b - c).max()) == pytest.approx(order, abs=0.15)


# --------------------------------------------------------------------------------------------
# Arguments and the grid tools
# --------------------------------------------------------------------------------------------
@pytest.mark.parametrize("bad, match", (
        (dict(detuning=[]), "non-empty"),
        (dict(detuning=[[0.0, 1.0]]), "one-dimensional"),
        (dict(detuning=[0.0, math.nan]), "detuning"),
        (dict(detuning=[0.0, "1"]), "detuning"),
        (dict(detuning=[0.0, 1.0], weights=[1.0]), "one value per detuning"),
        (dict(detuning=[0.0, 1.0], weights=[1.0, 0.0]), "positive"),
        (dict(detuning=[0.0, 1.0], weights=[1.0, -2.0]), "positive"),
        (dict(detuning=[0.0, 1.0], weights=[1.0, math.inf]), "weights"),
        (dict(detuning=1.0, weights=[1.0]), "sequence of detunings"),
        (dict(detuning=1.0, store_classes=True), "sequence of detunings"),
        (dict(store_classes=True), "sequence of detunings"),
))
def test_invalid_classes(bad, match):
    with pytest.raises((ValueError, TypeError), match=match):
        solve_1d(**PULSE, nz=5, nt=21, **bad)


def test_adiabatic_refuses_classes():
    with pytest.raises(ValueError, match="solve_1d"):
        solve_1d_adiabatic(**PULSE, nz=5, nt=21, detuning=[0.0, 1.0])
    with pytest.raises(TypeError, match="weights"):
        solve_1d_adiabatic(**PULSE, nz=5, nt=21, weights=[1.0])


def test_estimate_error_and_suggest_grid_with_classes():
    detuning, weights = doppler_classes(sigma=1.0, n=9, span=3.0, center=0.5)
    params = dict(PULSE, detuning=detuning, weights=weights)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        est = estimate_error(nz=41, nt=401, scheme="trapezoid", **params)
        run = solve_1d(nz=41, nt=401, scheme="trapezoid", **params).intensity[-1]
        fine = solve_1d(nz=161, nt=1601, scheme="trapezoid", **params).intensity[-1][::4]
        true = np.max(np.abs(run - fine)) / fine.max()
        assert 0.3 * true < est.error < 4.0 * true
        grid = suggest_grid(nz=21, nt=101, tol=0.01, scheme="trapezoid", **params)
        final = solve_1d(nz=grid.nz, nt=grid.nt, scheme="trapezoid", **params).intensity[-1]
        ref = solve_1d(nz=4 * (grid.nz - 1) + 1, nt=4 * (grid.nt - 1) + 1, scheme="trapezoid",
                       **params).intensity[-1][::4]
    assert np.max(np.abs(final - ref)) / ref.max() < 0.01
