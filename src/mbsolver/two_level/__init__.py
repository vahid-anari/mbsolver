"""Two-level Maxwell-Bloch model.

Dimensionless equations for population inversion ``w``, coherence ``R`` and
field ``A`` along a 1-D medium ``0 <= z <= 1``::

    dw/dt = A R - (w - w0) / T1 + Λ(t)
    dR/dt = -A w - (R - R0) / T2
    dA/dz = -η R

with the field ``A(t, z=0)`` given at the entrance (:func:`solve_1d`), and their adiabatic
limit ``R = R0 - T2 A w`` (:func:`solve_1d_adiabatic`).

:func:`solve_1d` has two numerical schemes: ``"euler"`` (default, first order) and
``"trapezoid"`` (second order in z and t, much smaller grids for the same accuracy);
:func:`suggest_grid` estimates the smallest grid for a given accuracy.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional, Sequence, Union

import numpy as np

from mbsolver.grids import grids_1d
from mbsolver.profiles import Pulse, Steps, evaluate
from mbsolver.two_level._kernel_1d import solve_kernel
from mbsolver.two_level._kernel_1d_trapezoid import solve_kernel as _solve_kernel_trapezoid
from mbsolver.two_level._kernel_adiabatic_1d import solve_kernel as _solve_kernel_adiabatic
from mbsolver.two_level._kernel_adiabatic_1d_trapezoid import solve_kernel as _solve_kernel_adiabatic_trapezoid
from mbsolver.two_level.scales import scaling

__all__ = ["ErrorEstimate", "GridSuggestion", "Result", "estimate_error", "scaling", "solve_1d",
           "solve_1d_adiabatic",
           "suggest_grid"]


@dataclass(frozen=True)
class Result:
    """Output of :func:`solve_1d`.

    Attributes:
        time: Time grid, shape ``(nt,)``.
        z: Positions of the stored planes, shape ``(n_planes,)``, from 0 to 1.
        intensity: ``A²`` on the stored planes, shape ``(n_planes, nt)``.
        w: Population inversion on the stored planes, shape ``(n_planes, nt)``.
        pump: Total pump ``Λ(t)``.
        field_in: Boundary field ``A(t, z=0)``.
        t1, t2: Relaxation times on the time grid.
        R: Coherence on the stored planes, shape ``(n_planes, nt)`` (from both solvers;
            ``None`` only for a hand-built result).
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


Profile = Union[None, float, Pulse, Steps]

_ORDER = {"euler": 1, "trapezoid": 2}  # order of accuracy in Δz and Δt
_SAFETY = 0.8  # suggest_grid aims at this fraction of tol
_COARSE_LIMIT = 0.5  # estimate_error: beyond this a half-step comparison is redone with twice the steps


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
        pump: Union[Profile, Sequence[Profile]] = None,
        field_in: Profile = None,
        n_planes: int = 2,
        scheme: str = "euler",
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
            The medium also relaxes towards these values.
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

    Returns:
        A :class:`Result`.

    Example:
        >>> res = solve_1d(t_max=200, nt=4000, nz=200, eta=5.0, theta0=0.01,
        ...                t1=1.0, t2=0.5, pump=Pulse(a=0.1, x0=50, w=10))
        >>> exit_intensity, exit_coherence = res.intensity[-1], res.R[-1]
    """
    _check_scheme(scheme)
    g = _prepare(t_max=t_max, nt=nt, nz=nz, t1=t1, t2=t2, theta0=theta0, w0=w0, R0=R0,
                 pump=pump, field_in=field_in, n_planes=n_planes)
    if scheme == "euler":
        w, intensity, R = solve_kernel(g["t"], g["dt"], g["z"], g["dz"], g["n_planes"], g["w_z"],
                                       g["R_z"], g["field_t"], g["pump_t"], g["t1_t"], g["t2_t"],
                                       float(eta))
    else:
        t = g["t"]
        t_mid = 0.5 * (t[1:] + t[:-1])
        pump_mid, t1_mid, t2_mid = _profiles(t_mid, pump, t1, t2)
        w, intensity, R = _solve_kernel_trapezoid(
            t, g["dt"], g["z"], g["dz"], g["n_planes"], g["w_z"], g["R_z"], g["field_t"],
            g["pump_t"], g["t1_t"], g["t2_t"], float(eta), pump_mid, t1_mid, t2_mid, 2)
    return Result(time=g["t"], z=g["planes"], intensity=intensity, w=w, pump=g["pump_t"],
                  field_in=g["field_t"], t1=g["t1_t"], t2=g["t2_t"], R=R)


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
        pump: Union[Profile, Sequence[Profile]] = None,
        field_in: Profile = None,
        n_planes: int = 2,
        scheme: str = "euler",
) -> Result:
    """Solve the adiabatic (rate-equation) limit of the two-level equations.

    Sets ``dR/dt = 0``, so ``R = R0 - T2 A w`` and only two equations are solved::

        dw/dt = A R0 - T2 A² w - (w - w0) / T1 + Λ(t)
        dA/dz = -η R0 + η T2 A w

    The limit holds when ``T2`` is short compared with the times over which ``A`` and ``w``
    change; it differs from :func:`solve_1d` during the first few ``T2`` and in bursts faster
    than ``T2``. Same arguments and grids as :func:`solve_1d`, so the two can be compared
    directly; ``t2`` must be finite. Derivation and numerical schemes: ``docs/two_level.pdf``,
    section "Adiabatic (Rate-Equation) Limit".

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
                 pump=pump, field_in=field_in, n_planes=n_planes)
    _check_scheme(scheme)
    if not np.all(np.isfinite(g["t2_t"])):
        raise ValueError("t2 must be finite in the adiabatic limit")
    args = (g["t"], g["dt"], g["z"], g["dz"], g["n_planes"], g["w_z"], g["R_z"],
            g["field_t"], g["pump_t"], g["t1_t"], g["t2_t"], float(eta))
    if scheme == "euler":
        w, intensity, R = _solve_kernel_adiabatic(*args)
    else:
        w, intensity, R = _solve_kernel_adiabatic_trapezoid(*args, 2)
    return Result(time=g["t"], z=g["planes"], intensity=intensity, w=w, pump=g["pump_t"],
                  field_in=g["field_t"], t1=g["t1_t"], t2=g["t2_t"], R=R)


def _prepare(*, t_max, nt, nz, t1, t2, theta0, w0, R0, pump, field_in, n_planes):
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

    t, dt, z, dz = grids_1d(float(t_max), nt, nz)

    pump_t, t1_t, t2_t = _profiles(t, pump, t1, t2)
    field_t = evaluate(field_in, t)

    w_z = np.full_like(z, w_init)
    R_z = np.full_like(z, R_init)
    planes = z[np.rint(np.linspace(0.0, 1.0, n_planes) * (nz - 1)).astype(np.int64)]
    return dict(t=t, dt=dt, z=z, dz=dz, n_planes=n_planes, w_z=w_z, R_z=R_z, field_t=field_t,
                pump_t=pump_t, t1_t=t1_t, t2_t=t2_t, planes=planes)


@dataclass(frozen=True)
class GridSuggestion:
    """Output of :func:`suggest_grid`.

    Attributes:
        nz, nt: Suggested grid: the smallest one whose estimated z and t errors are each at
            most ``0.4 tol`` (together 80 % of ``tol``).
        error_z, error_t: Estimated errors of the suggested grid in z and in t (relative to
            the peak of the exit intensity), extrapolated from the last probe.
        probe_nz, probe_nt: Grid of the last probe.
        probe_error_z, probe_error_t: Estimated errors of the last probe.
        runs: Number of :func:`solve_1d` runs made.
        converged: ``True`` if the suggestion lies within a factor 2 of the last probe in
            both directions (so the estimate is not an extrapolation far from measured
            grids); ``False`` if ``max_rounds`` ran out first.
    """

    nz: int
    nt: int
    error_z: float
    error_t: float
    probe_nz: int
    probe_nt: int
    probe_error_z: float
    probe_error_t: float
    runs: int
    converged: bool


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
            ``t2``, ``theta0`` or ``w0``/``R0``, ``pump``, ``field_in``). ``n_planes`` is
            ignored (only the exit plane is compared).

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
    _check_scheme(scheme)
    if not tol > 0:
        raise ValueError("tol must be positive")
    if int(max_rounds) < 1:
        raise ValueError("max_rounds must be at least 1")
    params.pop("n_planes", None)
    order = _ORDER[scheme]
    factor = 2.0 ** order - 1.0
    target = _SAFETY * 0.5 * float(tol)  # each of the z and t errors

    def odd(n):
        n = max(3, int(math.ceil(n)))
        return n if n % 2 else n + 1

    solver = solve_1d_adiabatic if adiabatic else solve_1d

    def exit_intensity(nz_, nt_):
        return solver(nz=nz_, nt=nt_, n_planes=2, scheme=scheme, **params).intensity[-1]

    def needed(n, err):
        """Points for which an error ``err`` at ``n`` points becomes ``target``."""
        if err == 0.0:
            return 3
        return odd(1 + (n - 1) * (err / target) ** (1.0 / order))

    nz, nt = odd(nz), odd(nt)
    rounds = int(max_rounds)
    for k in range(rounds):
        fine = exit_intensity(nz, nt)
        coarse_z = exit_intensity((nz - 1) // 2 + 1, nt)
        coarse_t = exit_intensity(nz, (nt - 1) // 2 + 1)
        peak = float(np.max(fine))
        diffs = (float(np.max(np.abs(fine - coarse_z))),
                 float(np.max(np.abs(fine[::2] - coarse_t))))
        if not (math.isfinite(peak) and all(math.isfinite(d) for d in diffs)):
            err_z = err_t = math.inf
            nz_s, nt_s = odd(2 * nz - 1), odd(2 * nt - 1)
            converged = False
        else:
            err_z, err_t = ((d / factor / peak if peak > 0.0 else 0.0) for d in diffs)
            nz_s, nt_s = needed(nz, err_z), needed(nt, err_t)
            converged = all(n - 1 <= 2 * (n_s - 1) and n_s - 1 <= 2 * (n - 1)
                            for n, n_s in ((nz, nz_s), (nt, nt_s)))
        if converged or k == rounds - 1:
            break
        # next probe: the suggestion, but at most 8 times finer per round
        nz, nt = min(nz_s, odd(8 * (nz - 1) + 1)), min(nt_s, odd(8 * (nt - 1) + 1))

    def scaled(err, n, n_s):
        return err * ((n - 1) / (n_s - 1)) ** order

    return GridSuggestion(nz=nz_s, nt=nt_s, error_z=scaled(err_z, nz, nz_s),
                          error_t=scaled(err_t, nt, nt_s), probe_nz=nz, probe_nt=nt,
                          probe_error_z=err_z, probe_error_t=err_t, runs=3 * (k + 1),
                          converged=converged)


@dataclass(frozen=True)
class ErrorEstimate:
    """Estimated discretisation error of one :func:`solve_1d` run (see :func:`estimate_error`).

    Errors are ``max_t |I(t) - I_exact(t)| / max_t I(t)`` for the exit intensity.

    Attributes:
        error: Total estimate, ``error_z + error_t``.
        error_z: Part from the z steps.
        error_t: Part from the t steps.
    """

    error: float
    error_z: float
    error_t: float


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
    _check_scheme(scheme)
    nz, nt = int(nz), int(nt)
    if nz < 5 or nt < 5:
        raise ValueError("nz and nt must be at least 5 to estimate the error")
    params.pop("n_planes", None)
    order = _ORDER[scheme]
    factor = 2.0 ** order - 1.0

    solver = solve_1d_adiabatic if adiabatic else solve_1d

    def run(nz_, nt_):
        res = solver(nz=nz_, nt=nt_, n_planes=2, scheme=scheme, **params)
        return res.time, res.intensity[-1]

    if intensity_exit is None:
        t, fine = run(nz, nt)
    else:
        fine = np.asarray(intensity_exit, dtype=float)
        t = np.linspace(0.0, float(params["t_max"]), nt)
        if fine.shape != (nt,):
            raise ValueError(f"intensity_exit must have nt = {nt} values, got shape {fine.shape}")
    peak = float(np.max(fine))
    if not math.isfinite(peak):
        return ErrorEstimate(math.nan, math.nan, math.nan)
    if peak <= 0.0:
        return ErrorEstimate(0.0, 0.0, 0.0)

    def finite_max(diff):
        return float(np.max(diff)) if np.all(np.isfinite(diff)) else math.inf

    # z: compare with half the steps; if that run is unstable or far off (a coarse run near
    # its stability limit gives meaningless differences), compare with twice the steps
    _, coarse_z = run((nz - 1) // 2 + 1, nt)
    err_z = finite_max(np.abs(fine - coarse_z)) / factor / peak
    if not err_z <= _COARSE_LIMIT:
        _, finer_z = run(2 * (nz - 1) + 1, nt)
        err_z = finite_max(np.abs(fine - finer_z)) * 2.0 ** order / factor / peak

    # t: every second point when nt is odd; otherwise interpolated with cubics (error ∝ Δt⁴)
    t_half, coarse_t = run(nz, (nt - 1) // 2 + 1)
    if (nt - 1) % 2 == 0:
        diff_t = np.abs(fine[::2] - coarse_t)
    else:
        diff_t = np.abs(_cubic_interp(t_half, t, fine) - coarse_t)
    err_t = finite_max(diff_t) / factor / peak
    if not err_t <= _COARSE_LIMIT:
        _, finer_t = run(nz, 2 * (nt - 1) + 1)
        err_t = finite_max(np.abs(fine - finer_t[::2])) * 2.0 ** order / factor / peak

    if not (math.isfinite(err_z) and math.isfinite(err_t)):
        return ErrorEstimate(math.nan, math.nan, math.nan)
    return ErrorEstimate(err_z + err_t, err_z, err_t)


def _cubic_interp(x_new, x, y):
    """Cubic (4-point Lagrange) interpolation of ``y`` on the uniform grid ``x`` at ``x_new``."""
    n = len(x)
    h = (x[-1] - x[0]) / (n - 1)
    u = (np.asarray(x_new) - x[0]) / h
    i = np.clip(np.floor(u).astype(int) - 1, 0, n - 4)
    s = u - i  # position within the 4 points i, i+1, i+2, i+3 (0..3)
    w0 = -(s - 1) * (s - 2) * (s - 3) / 6
    w1 = s * (s - 2) * (s - 3) / 2
    w2 = -s * (s - 1) * (s - 3) / 2
    w3 = s * (s - 1) * (s - 2) / 6
    return w0 * y[i] + w1 * y[i + 1] + w2 * y[i + 2] + w3 * y[i + 3]


def _check_scheme(scheme):
    if scheme not in _ORDER:
        raise ValueError(f'scheme must be "euler" or "trapezoid", got {scheme!r}')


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
