"""Two-level Maxwell-Bloch model.

Dimensionless equations for population inversion ``w``, coherence ``R`` and
field ``A`` along a 1-D medium ``0 <= z <= 1``::

    dw/dt = A R - (w - w_eq) / T1 + Λ(t)
    dR/dt = -A w - (R - R_eq) / T2
    dA/dz = -η R

with the field ``A(t, z=0)`` given at the entrance (:func:`solve_1d`), and their adiabatic
limit ``R = R_eq - T2 A w`` (:func:`solve_1d_adiabatic`). The medium starts from ``w0``, ``R0``
and relaxes to ``w_eq``, ``R_eq``, which are the initial values unless given.

With a detuning ``Δ = (ω - ω0) T0`` between the carrier and the transition (``detuning=``),
``R`` and ``A`` are complex::

    dw/dt = Re(A* R) - (w - w_eq) / T1 + Λ(t)
    dR/dt = i Δ R - A w - (R - R_eq) / T2
    dA/dz = -η R

A list of detunings ``Δ_k`` with weights ``g_k`` (``detuning=[...], weights=[...]``) makes
the medium a set of classes coupled by the one field, ``dA/dz = -η Σ g_k R_k``: an
inhomogeneously broadened line, for example the velocity classes of a Doppler-broadened
medium (:func:`doppler_classes`).

:func:`solve_1d` has two numerical schemes: ``"euler"`` (default, first order) and
``"trapezoid"`` (second order in z and t, much smaller grids for the same accuracy);
:func:`suggest_grid` estimates the smallest grid for a given accuracy.
"""

from __future__ import annotations

import dataclasses
import math
import numbers
import warnings
from dataclasses import dataclass
from typing import Optional, Sequence, Union

import numpy as np

from mbsolver import _grid_error
from mbsolver._grid_error import ErrorEstimate, GridSuggestion
from mbsolver.grids import grids_1d
from mbsolver.profiles import Pulse, Steps, evaluate
from mbsolver.two_level import (_kernel_1d_classes, _kernel_1d_detuned,
                                _kernel_adiabatic_1d_detuned)
from mbsolver.two_level._kernel_1d import solve_kernel
from mbsolver.two_level._kernel_1d_trapezoid import solve_kernel as _solve_kernel_trapezoid
from mbsolver.two_level._kernel_adiabatic_1d import solve_kernel as _solve_kernel_adiabatic
from mbsolver.two_level._kernel_adiabatic_1d_trapezoid import solve_kernel as _solve_kernel_adiabatic_trapezoid
from mbsolver.two_level.scales import scaling

__all__ = ["ErrorEstimate", "GridSuggestion", "Result", "doppler_classes", "estimate_error",
           "scaling", "solve_1d",
           "solve_1d_adiabatic",
           "suggest_grid"]


@dataclass(frozen=True)
class Result:
    """Output of :func:`solve_1d`.

    Attributes:
        time: Time grid, shape ``(nt,)``.
        z: Positions of the stored planes, shape ``(n_planes,)``, from 0 to 1.
        intensity: ``|A|²`` on the stored planes, shape ``(n_planes, nt)``.
        w: Population inversion on the stored planes, shape ``(n_planes, nt)``.
        pump: Total pump ``Λ(t)``.
        field_in: Boundary field ``A(t, z=0)``.
        t1, t2: Relaxation times on the time grid.
        R: Coherence on the stored planes, shape ``(n_planes, nt)`` (from both solvers;
            ``None`` only for a hand-built result). Real for ``detuning = 0``, complex
            otherwise.
        A: Field on the stored planes, shape ``(n_planes, nt)``, with its sign (``None`` only
            for a hand-built result). Real for ``detuning = 0``, complex otherwise:
            ``np.abs(A)`` is the amplitude and ``np.angle(A)`` the phase relative to the
            carrier.
        detuning: The detuning ``Δ`` of the run; with classes the array of ``Δ_k``, and then
            ``w`` and ``R`` are the weighted means ``Σ g_k w_k`` and ``Σ g_k R_k`` (``R`` is
            the polarization that drives the field).
        weights: Weights ``g_k`` of the classes (sum 1); ``None`` without classes.
        w_classes, R_classes: ``w_k`` and ``R_k`` of each class on the stored planes, shape
            ``(K, n_planes, nt)``; ``None`` unless ``store_classes=True``.
    """

    time: np.ndarray
    z: np.ndarray
    intensity: np.ndarray
    w: np.ndarray
    pump: np.ndarray
    field_in: np.ndarray
    t1: np.ndarray
    t2: np.ndarray
    R: Optional[np.ndarray] = None
    A: Optional[np.ndarray] = None
    detuning: Union[float, np.ndarray] = 0.0
    weights: Optional[np.ndarray] = None
    w_classes: Optional[np.ndarray] = None
    R_classes: Optional[np.ndarray] = None


Profile = Union[None, float, Pulse, Steps]

_ORDER = _grid_error.ORDER  # order of accuracy in Δz and Δt


def solve_1d(
        *,
        t_max: float,
        nt: int,
        nz: int,
        eta: float,
        t1: Union[float, Steps],
        t2: Union[float, Steps],
        theta0: Optional[float] = None,
        w0: Optional[float] = None,
        R0: Optional[float] = None,
        w_eq: Optional[float] = None,
        R_eq: Optional[float] = None,
        pump: Union[Profile, Sequence[Profile]] = None,
        field_in: Profile = None,
        n_planes: int = 2,
        scheme: str = "euler",
        detuning: Union[float, Sequence[float]] = 0.0,
        weights: Optional[Sequence[float]] = None,
        store_classes: bool = False,
) -> Result:
    """Solve the two-level Maxwell-Bloch equations in one dimension.

    Args:
        t_max: Duration; the time grid runs from 0 to ``t_max``.
        nt: Number of time points (>= 2).
        nz: Number of z points (>= 2).
        eta: Coupling coefficient ``η``.
        t1: Population relaxation time, a number or :class:`Steps` (> 0; ``inf`` = none).
        t2: Coherence relaxation time, a number or :class:`Steps` (> 0; ``inf`` = none).
        theta0: Initial Bloch angle: ``w0 = cos θ0``, ``R0 = sin θ0``.
        w0, R0: Initial population and coherence, instead of ``theta0``.
        w_eq: Population the medium relaxes to with ``T1`` (a finite number, e.g. 0);
            ``None`` (default): the initial population ``w0``.
        R_eq: Coherence the medium relaxes to with ``T2`` (a finite number, e.g. 0);
            ``None`` (default): the initial coherence ``R0``.
        pump: Pump ``Λ(t)``: a :class:`Pulse`, a number, or a list of them (summed).
        field_in: Field ``A(t)`` entering at ``z = 0``: a :class:`Pulse`, a number or ``None``.
        n_planes: Number of evenly spaced z planes to return, from 0 to 1 (<= ``nz``).
        scheme: Numerical scheme, ``"euler"`` (default) or ``"trapezoid"``.
            ``"euler"``: explicit Euler step in z, ``A_i = A_{i-1} - η R_{i-1} Δz``, and RK4
            in t with A, Λ, T1, T2 held at the start of each step; first order in Δz and
            Δt. The scheme of all earlier versions (results unchanged).
            ``"trapezoid"``: trapezoid rule in z,
            ``A_i = A_{i-1} - (Δz/2) η (R_{i-1} + R_i)``, and RK4 in t with A linear over
            the step and Λ, 1/T1, 1/T2 at the RK4 stage times; the field-coherence coupling
            at each point is solved by two fixed-point sweeps. Second order in Δz and Δt:
            about 2.6× the cost per grid point, but typically 10-100× fewer points per
            direction for the same accuracy. A sharp step (width 0) in ``t1``/``t2``/``pump``
            or a zero-width pulse lowers the order in t to one; give them a width of a few Δt.
            See :func:`suggest_grid` for choosing ``nz`` and ``nt``.
        detuning: Detuning ``Δ = (ω - ω0) T0`` of the carrier ``ω`` from the transition
            ``ω0``, in units of ``1/T0`` (a finite number; default 0, exact resonance). With
            ``Δ ≠ 0`` the equations are ``dw/dt = Re(A* R) - ...``,
            ``dR/dt = i Δ R - A w - ...`` and ``R``, ``A`` in the result are complex; the same
            two schemes in complex arithmetic, about 1.5 times the cost. ``field_in`` and ``R_eq``
            are at the carrier frequency, the medium radiates at its own: a free coherence
            turns as ``exp(i Δ t)``, and the frequency of the emitted field relative to the
            carrier is ``-d(arg A)/dt``. Without ``field_in`` and with ``R_eq = 0`` the
            detuning only turns the phases, ``A, R ∝ exp(i Δ t)``; intensity and ``w`` do not
            depend on it. The time step must resolve ``Δ``: ``|Δ| Δt`` well below 1.

            A sequence of numbers ``Δ_k`` instead makes the medium a set of ``K`` classes,
            each with its own ``w_k``, ``R_k`` (same initial and equilibrium values, pump and
            relaxation times), coupled by the one field: ``dA/dz = -η Σ g_k R_k``. ``η`` is
            that of the whole medium. This is an inhomogeneously broadened line;
            :func:`doppler_classes` gives ``Δ_k`` and ``g_k`` for a Gaussian velocity
            distribution. The cost grows in proportion to ``K`` (a class costs a fraction
            of one detuned run: the classes are advanced with SIMD instructions). Evenly
            spaced classes with spacing ``δ`` rephase at ``t = 2π/δ`` (an artefact of the
            discrete classes); for 8 or more classes a warning is given when ``t_max``
            exceeds half of that, unless ``T2`` is shorter than a fifth of it (the coherences
            have decayed by then).
        weights: Weights ``g_k`` of the classes (positive numbers, normalised to sum 1);
            ``None``: equal weights. Only with a sequence ``detuning``.
        store_classes: Also return ``w_k`` and ``R_k`` of every class
            (``res.w_classes``, ``res.R_classes``; ``K`` times the memory). Only with classes.

    Returns:
        A :class:`Result`. With classes ``res.w`` and ``res.R`` are the weighted means.

    Example:
        >>> res = solve_1d(t_max=200, nt=4000, nz=200, eta=5.0, theta0=0.01,
        ...                t1=1.0, t2=0.5, pump=Pulse(a=0.1, x0=50, w=10))
        >>> exit_intensity, exit_coherence = res.intensity[-1], res.R[-1]
    """
    _check_scheme(scheme)
    g = _prepare(t_max=t_max, nt=nt, nz=nz, t1=t1, t2=t2, theta0=theta0, w0=w0, R0=R0,
                 w_eq=w_eq, R_eq=R_eq, pump=pump, field_in=field_in, n_planes=n_planes)
    classes = _classes(detuning, weights, store_classes, float(t_max), float(g["t2_t"].max()))
    delta = 0.0 if classes else _finite("detuning", detuning, or_none=False)
    args = [g["t"], g["dt"], g["z"], g["dz"], g["n_planes"], g["w_z"], g["R_z"], g["w_eq_z"],
            g["R_eq_z"], g["field_t"], g["pump_t"], g["t1_t"], g["t2_t"], float(eta)]
    if scheme == "trapezoid":
        t = g["t"]
        args += [*_profiles(0.5 * (t[1:] + t[:-1]), pump, t1, t2), 2]
    if classes:
        deltas, g_k = classes
        kernel = (_kernel_1d_classes.solve_euler if scheme == "euler"
                  else _kernel_1d_classes.solve_trapezoid)
        for k in (6, 8, 9):  # R0, R_eq and the entrance field as complex arrays
            args[k] = args[k].astype(np.complex128)
        w, A, R, w_k, R_k = kernel(*args, deltas, g_k, bool(store_classes))
        extra = dict(w_classes=w_k, R_classes=R_k) if store_classes else {}
        return dataclasses.replace(_result(g, w, A, R, 0.0), detuning=deltas, weights=g_k,
                                   **extra)
    if delta == 0.0:
        kernel = solve_kernel if scheme == "euler" else _solve_kernel_trapezoid
    else:
        kernel = (_kernel_1d_detuned.solve_euler if scheme == "euler"
                  else _kernel_1d_detuned.solve_trapezoid)
        for k in (6, 8, 9):  # R0, R_eq and the entrance field as complex arrays
            args[k] = args[k].astype(np.complex128)
        args.append(delta)
    w, A, R = kernel(*args)
    return _result(g, w, A, R, delta)


def solve_1d_adiabatic(
        *,
        t_max: float,
        nt: int,
        nz: int,
        eta: float,
        t1: Union[float, Steps],
        t2: Union[float, Steps],
        theta0: Optional[float] = None,
        w0: Optional[float] = None,
        R0: Optional[float] = None,
        w_eq: Optional[float] = None,
        R_eq: Optional[float] = None,
        pump: Union[Profile, Sequence[Profile]] = None,
        field_in: Profile = None,
        n_planes: int = 2,
        scheme: str = "euler",
        detuning: float = 0.0,
) -> Result:
    """Solve the adiabatic (rate-equation) limit of the two-level equations.

    Sets ``dR/dt = 0``, so ``R = R_eq - T2 A w`` and only two equations are solved::

        dw/dt = A R_eq - T2 A² w - (w - w_eq) / T1 + Λ(t)
        dA/dz = -η R_eq + η T2 A w

    ``w`` starts from ``w0``; the coherence is slaved to ``R_eq``, so the initial ``R0`` (or
    ``sin θ0``) enters only as the default of ``R_eq``.

    The limit holds when ``T2`` is short compared with the times over which ``A`` and ``w``
    change; it differs from :func:`solve_1d` during the first few ``T2`` and in bursts faster
    than ``T2``. Same arguments and grids as :func:`solve_1d`, so the two can be compared
    directly; ``t2`` must be finite. Derivation and numerical schemes: ``docs/two_level.pdf``,
    section "Adiabatic (Rate-Equation) Limit".

    With a detuning ``Δ`` (``detuning=``, as in :func:`solve_1d`) the slaved coherence is
    ``R = ℓ (R_eq - T2 A w)`` with ``ℓ = 1 / (1 - i Δ T2)``, and::

        dw/dt = Re(A* ℓ R_eq) - Re(ℓ) T2 |A|² w - (w - w_eq) / T1 + Λ(t)
        dA/dz = -η R

    so that a weak field has the gain ``η T2 w / (1 + Δ² T2²)`` (a Lorentzian line) and the
    phase shift ``η T2 w Δ T2 / (1 + Δ² T2²)`` per unit length; ``R`` and ``A`` are complex.

    ``scheme``: ``"euler"`` (default, the scheme of earlier versions): explicit step in z, and
    in t the exact step of the linear equation for ``w`` with its coefficients at the start of
    the step; first order. ``"trapezoid"``: trapezoid rule in z with two sweeps per plane (as in
    :func:`solve_1d`), and the exact step with the coefficients averaged over the two ends of the
    step; second order in Δz and Δt, and as stable as the first-order step for a strong field.

    Raises:
        ValueError: As :func:`solve_1d`, and if ``t2`` is infinite anywhere.

    Example:
        >>> res = solve_1d_adiabatic(t_max=200, nt=4000, nz=200, eta=5.0, theta0=0.01,
        ...                          t1=1.0, t2=0.5, pump=Pulse(a=0.1, x0=50, w=10))
        >>> exit_intensity, exit_coherence = res.intensity[-1], res.R[-1]
    """
    g = _prepare(t_max=t_max, nt=nt, nz=nz, t1=t1, t2=t2, theta0=theta0, w0=w0, R0=R0,
                 w_eq=w_eq, R_eq=R_eq, pump=pump, field_in=field_in, n_planes=n_planes)
    _check_scheme(scheme)
    if not np.all(np.isfinite(g["t2_t"])):
        raise ValueError("t2 must be finite in the adiabatic limit")
    if not _is_scalar(detuning):
        raise ValueError("solve_1d_adiabatic takes one detuning (a number); detuning classes "
                         "are solved by solve_1d")
    delta = _finite("detuning", detuning, or_none=False)
    if delta == 0.0:
        args = (g["t"], g["dt"], g["z"], g["dz"], g["n_planes"], g["w_z"], g["R_z"],
                g["w_eq_z"], g["R_eq_z"], g["field_t"], g["pump_t"], g["t1_t"], g["t2_t"],
                float(eta))
        if scheme == "euler":
            w, A, R = _solve_kernel_adiabatic(*args)
        else:
            w, A, R = _solve_kernel_adiabatic_trapezoid(*args, 2)
    else:
        args = (g["t"], g["dt"], g["z"], g["dz"], g["n_planes"], g["w_z"], g["w_eq_z"],
                g["R_eq_z"].astype(np.complex128), g["field_t"].astype(np.complex128),
                g["pump_t"], g["t1_t"], g["t2_t"], float(eta), delta)
        if scheme == "euler":
            w, A, R = _kernel_adiabatic_1d_detuned.solve_euler(*args)
        else:
            w, A, R = _kernel_adiabatic_1d_detuned.solve_trapezoid(*args, 2)
    return _result(g, w, A, R, delta)


def _result(g, w, A, R, delta):
    """The :class:`Result` of a kernel run; ``intensity = |A|²`` (``A²`` for a real field)."""
    with np.errstate(over="ignore", invalid="ignore"):  # an unstable run overflows silently
        intensity = A * A if A.dtype.kind == "f" else A.real * A.real + A.imag * A.imag
    return Result(time=g["t"], z=g["planes"], intensity=intensity, w=w, pump=g["pump_t"],
                  field_in=g["field_t"], t1=g["t1_t"], t2=g["t2_t"], R=R, A=A, detuning=delta)


def _prepare(*, t_max, nt, nz, t1, t2, theta0, w0, R0, w_eq=None, R_eq=None, pump, field_in,
             n_planes):
    """Validate the arguments and build grids and profiles (shared by both solvers)."""
    nt, nz, n_planes = int(nt), int(nz), int(n_planes)
    if nt < 2 or nz < 2:
        raise ValueError("nt and nz must be at least 2")
    if not 1 <= n_planes <= nz:
        raise ValueError(f"n_planes must be between 1 and nz ({nz}), got {n_planes}")
    if not t_max > 0:
        raise ValueError("t_max must be positive")

    if theta0 is not None:
        if w0 is not None or R0 is not None:
            raise ValueError("give either theta0, or w0 and R0, not both")
        w_init, R_init = math.cos(theta0), math.sin(theta0)
    elif w0 is not None and R0 is not None:
        w_init, R_init = float(w0), float(R0)
    else:
        raise ValueError("give the initial state as theta0, or as w0 and R0")
    w_eq_value = w_init if w_eq is None else _finite("w_eq", w_eq)
    R_eq_value = R_init if R_eq is None else _finite("R_eq", R_eq)

    t, dt, z, dz = grids_1d(float(t_max), nt, nz)

    pump_t, t1_t, t2_t = _profiles(t, pump, t1, t2)
    field_t = evaluate(field_in, t)

    w_z = np.full_like(z, w_init)
    R_z = np.full_like(z, R_init)
    w_eq_z = np.full_like(z, w_eq_value)
    R_eq_z = np.full_like(z, R_eq_value)
    planes = z[np.rint(np.linspace(0.0, 1.0, n_planes) * (nz - 1)).astype(np.int64)]
    return dict(t=t, dt=dt, z=z, dz=dz, n_planes=n_planes, w_z=w_z, R_z=R_z, w_eq_z=w_eq_z,
                R_eq_z=R_eq_z, field_t=field_t, pump_t=pump_t, t1_t=t1_t, t2_t=t2_t,
                planes=planes)


def doppler_classes(*, sigma: float, n: int, span: float = 3.0, center: float = 0.0):
    """Detuning classes of a Gaussian (Doppler) line, for ``solve_1d(detuning=, weights=)``.

    ``n`` evenly spaced detunings from ``center - span·sigma`` to ``center + span·sigma`` with
    weights ``g_k ∝ exp(-(Δ_k - center)² / (2 sigma²))``, normalised to sum 1.

    Args:
        sigma: Standard deviation of the detuning, ``k σ_v T0`` for a velocity dispersion
            ``σ_v`` along the line of sight (``k = ω/c``); in units of ``1/T0``. The FWHM of
            the line is ``2.355 sigma``, and a free polarization decays as
            ``exp(-sigma² t² / 2)``.
        n: Number of classes (>= 2).
        span: Half width of the covered range in units of ``sigma`` (> 0). The weight left
            out is ``erfc(span / √2)``: 0.3 % for the default 3.
        center: Detuning of the line centre from the carrier (default 0).

    Returns:
        ``(detuning, weights)``, two arrays of shape ``(n,)``.

    The spacing ``δ = 2 span sigma / (n - 1)`` sets the time ``2π/δ`` at which the discrete
    classes rephase; ``n > 2 span sigma t_max / π + 1`` keeps ``t_max`` below half of it
    (:func:`solve_1d` warns otherwise). The spacing should also be small against the
    homogeneous width ``1/T2`` where that matters.

    Example:
        >>> detuning, weights = doppler_classes(sigma=2.0, n=41)
        >>> res = solve_1d(t_max=15, nt=3001, nz=101, eta=20.0, theta0=1e-3, t1=math.inf,
        ...                t2=math.inf, scheme="trapezoid", detuning=detuning, weights=weights)
    """
    sigma = _finite("sigma", sigma, or_none=False)
    span = _finite("span", span, or_none=False)
    center = _finite("center", center, or_none=False)
    if isinstance(n, bool) or not isinstance(n, numbers.Integral) or n < 2:
        raise ValueError(f"n must be an integer of at least 2, got {n!r}")
    if not sigma > 0 or not span > 0:
        raise ValueError("sigma and span must be positive")
    x = np.linspace(-span, span, int(n))
    g = np.exp(-0.5 * x * x)
    return center + sigma * x, g / g.sum()


def _is_scalar(detuning):
    """Whether ``detuning`` is one value (checked by ``_finite``) rather than classes."""
    return detuning is None or isinstance(detuning, (numbers.Number, str)) \
        or np.ndim(detuning) == 0


def _classes(detuning, weights, store_classes, t_max, t2_max):
    """``(Δ_k, g_k)`` as float arrays for a sequence ``detuning``; ``None`` for one value."""
    if _is_scalar(detuning):
        if weights is not None:
            raise ValueError("weights needs a sequence of detunings")
        if store_classes:
            raise ValueError("store_classes needs a sequence of detunings")
        return None
    if np.ndim(detuning) != 1 or np.size(detuning) == 0:
        raise ValueError("detuning must be a number or a non-empty one-dimensional sequence")
    deltas = np.array([_finite("detuning", d, or_none=False) for d in list(detuning)])
    if weights is None:
        g = np.full(deltas.size, 1.0 / deltas.size)
    else:
        if np.ndim(weights) != 1 or np.size(weights) != deltas.size:
            raise ValueError(f"weights must have one value per detuning ({deltas.size})")
        g = np.array([_finite("weights", v, or_none=False) for v in list(weights)])
        if np.any(g <= 0):
            raise ValueError("weights must be positive")
        g = g / g.sum()
    if deltas.size >= 8:  # a sampled line, not a few separate components
        steps = np.diff(np.sort(deltas))
        spacing = steps.mean()
        # no warning when T2 has damped the coherences by e^-5 at the rephasing time
        if spacing > 0 and np.all(np.abs(steps - spacing) <= 1e-9 * spacing) \
                and t_max > math.pi / spacing and 2 * math.pi / spacing < 5 * t2_max:
            warnings.warn(
                f"the detuning classes (spacing {spacing:.3g}) rephase at t = "
                f"{2 * math.pi / spacing:.3g}; t_max = {t_max:g} is beyond half of that. "
                "Use more classes.", RuntimeWarning, stacklevel=3)
    return deltas, g


def _finite(name, value, or_none=True):
    """``value`` as a float, checked to be a finite real number (not a bool)."""
    if isinstance(value, bool) or not isinstance(value, numbers.Real):
        raise TypeError(f"{name} must be a finite number{' or None' if or_none else ''}, "
                        f"got {value!r}")
    value = float(value)
    if not math.isfinite(value):
        raise ValueError(f"{name} must be finite, got {value}")
    return value


def suggest_grid(
        *,
        nz: int,
        nt: int,
        tol: float = 0.01,
        scheme: str = "trapezoid",
        max_rounds: int = 3,
        adiabatic: bool = False,
        **params,
) -> GridSuggestion:
    """Suggest the smallest ``(nz, nt)`` for which :func:`solve_1d` meets an error tolerance.

    The error measure is ``max_t |I(t) - I_exact(t)| / max_t I(t)`` for the exit intensity
    ``I = res.intensity[-1]``. It is estimated separately in z and in t by Richardson's
    method: a probe run on ``(nz, nt)`` is compared with runs at half the z steps and at half
    the t steps; for a scheme of order ``p`` (1 for ``"euler"``, 2 for ``"trapezoid"``) the
    error of the probe in that direction is the difference divided by ``2^p - 1``. Each
    error scales as ``Δ^p``, which gives the steps at which the z and the t error are each
    ``0.4 tol``: together 80 % of ``tol``, a margin for the estimate. (An equal split is the
    cheapest in ``nz · nt`` for a given sum.)
    If that grid is more than 2× finer or coarser than the probe in either direction, it
    becomes the next probe (at most 8× finer per direction and round), up to ``max_rounds``
    probes.

    Args:
        nz, nt: First probe grid; rounded up to odd numbers (at least 3) so that the halved
            grids are nested. A coarse first probe is cheap; the rounds refine it.
        tol: Target error (relative to the peak exit intensity), e.g. 0.01 for 1 %.
        scheme: Scheme to suggest a grid for, as in :func:`solve_1d`.
        max_rounds: Maximum number of probes (each is 3 runs: probe, half z, half t).
        adiabatic: Suggest for :func:`solve_1d_adiabatic` instead of :func:`solve_1d`.
        **params: The other arguments of :func:`solve_1d` (``t_max``, ``eta``, ``t1``,
            ``t2``, ``theta0`` or ``w0``/``R0``, ``w_eq``, ``R_eq``, ``pump``, ``field_in``,
            ``detuning``, ``weights``).
            ``n_planes`` is ignored (only the exit plane is compared).

    Returns:
        A :class:`GridSuggestion`. The suggested grid has odd ``nz`` and ``nt``.

    Cost: each probe costs about two runs on its own grid (the halved runs cost half
    each). When the first probe is coarse, the last probe usually is the suggested grid
    itself, so the total is about 2-3 runs on the suggested grid.

    The estimate assumes the asymptotic regime (errors ∝ Δ^p); a probe that misses the
    dynamics entirely (e.g. a burst narrower than Δt) can underestimate the error. A run
    that is not finite (unstable RK4 step) doubles the grid and counts as a probe.

    Example:
        >>> g = suggest_grid(nz=33, nt=201, tol=0.01, t_max=60, eta=10.0, theta0=1e-3,
        ...                  t1=30.0, t2=15.0)
        >>> res = solve_1d(nz=g.nz, nt=g.nt, t_max=60, eta=10.0, theta0=1e-3,
        ...                t1=30.0, t2=15.0, scheme="trapezoid")
    """
    params.pop("n_planes", None)
    solver = solve_1d_adiabatic if adiabatic else solve_1d

    def run(nz_, nt_):
        res = solver(nz=nz_, nt=nt_, n_planes=2, scheme=scheme, **params)
        return res.time, res.intensity[-1:]

    return _grid_error.suggest(run, nz=nz, nt=nt, tol=tol, scheme=scheme, max_rounds=max_rounds)


def estimate_error(
        *,
        nz: int,
        nt: int,
        scheme: str = "euler",
        intensity_exit: Optional[np.ndarray] = None,
        adiabatic: bool = False,
        **params,
) -> ErrorEstimate:
    """Estimate the discretisation error of ``solve_1d(nz=nz, nt=nt, scheme=scheme, **params)``.

    Richardson's method, as in :func:`suggest_grid`: the run is compared with one at half the
    z steps and one at half the t steps; for a scheme of order ``p`` the error in that direction
    is the difference divided by ``2^p - 1``. The two extra runs cost about one run on the full
    grid together. Not part of :func:`solve_1d`, so batches of runs pay nothing for it.

    Args:
        nz, nt: Grid of the run.
        scheme: ``"euler"`` or ``"trapezoid"``, as in :func:`solve_1d`.
        intensity_exit: The run's exit intensity ``res.intensity[-1]``, if already computed
            (saves one run).
        adiabatic: Estimate for :func:`solve_1d_adiabatic` instead of :func:`solve_1d`.
        **params: The other arguments of :func:`solve_1d`. ``n_planes`` is ignored.

    When a half-step run is not finite (the doubled step is beyond the scheme's stability
    limit) or differs by more than 50 % of the peak, that direction is compared with a run at
    twice the steps instead: the error is then the difference times ``2^p / (2^p - 1)``. This
    costs about two full runs, but works near the stability limit.

    Returns:
        An :class:`ErrorEstimate`; NaN entries when the run itself (or the finer one) is not
        finite.

    Raises:
        ValueError: If ``nz`` or ``nt`` is below 5 (the halved grids need at least 3 points).

    Example:
        >>> est = estimate_error(nz=101, nt=801, scheme="trapezoid", t_max=60, eta=10.0,
        ...                      theta0=1e-3, t1=30.0, t2=15.0)
        >>> est.error < 0.01
        True
    """
    params.pop("n_planes", None)
    solver = solve_1d_adiabatic if adiabatic else solve_1d

    def run(nz_, nt_):
        res = solver(nz=nz_, nt=nt_, n_planes=2, scheme=scheme, **params)
        return res.time, res.intensity[-1:]

    exit_ = None
    if intensity_exit is not None:
        exit_ = np.asarray(intensity_exit, dtype=float)
        if exit_.shape != (int(nt),):
            raise ValueError(f"intensity_exit must have nt = {nt} values, got shape {exit_.shape}")
        exit_ = exit_[None]
    return _grid_error.estimate(run, nz=nz, nt=nt, scheme=scheme, t_max=params.get("t_max", 1.0),
                                exit_intensities=exit_)


_check_scheme = _grid_error.check_scheme
_cubic_interp = _grid_error.cubic_interp


def _profiles(t, pump, t1, t2):
    """Total pump and relaxation times on the times ``t`` (relaxation times checked > 0)."""
    pumps = pump if isinstance(pump, (list, tuple)) else [pump]
    pump_t = np.zeros_like(t)
    for p in pumps:
        pump_t = pump_t + evaluate(p, t)
    t1_t = evaluate(t1, t)
    t2_t = evaluate(t2, t)
    for name, arr in (("t1", t1_t), ("t2", t2_t)):
        if np.any(arr <= 0):
            raise ValueError(f"{name} must be positive")
    return pump_t, t1_t, t2_t
