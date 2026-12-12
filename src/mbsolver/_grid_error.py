"""Richardson error estimates and grid suggestions, shared by the models.

A model supplies ``run(nz, nt) -> (t, I)`` where ``I`` has shape ``(m, nt)``: the exit
intensities it is judged by (one for the two-level model, the two allowed fields for the
three-level model). The error of a run is ``max over the m of max_t |I - I_exact| / max_t I``
(intensities that are zero everywhere are left out), estimated separately for the z and
the t steps.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable, Optional, Tuple

import numpy as np

ORDER = {"euler": 1, "trapezoid": 2}
"""Order of accuracy of each scheme in Δz and Δt."""

SAFETY = 0.8
"""suggest_grid aims at this fraction of tol."""

COARSE_LIMIT = 0.5
"""estimate_error: beyond this a half-step comparison is redone with twice the steps."""

Run = Callable[[int, int], Tuple[np.ndarray, np.ndarray]]


@dataclass(frozen=True)
class GridSuggestion:
    """Output of ``suggest_grid``.

    Attributes:
        nz, nt: Suggested grid: the smallest one whose estimated z and t errors are each at
            most ``0.4 tol`` (together 80 % of ``tol``).
        error_z, error_t: Estimated errors of the suggested grid in z and in t (relative to
            the peak of the exit intensity), extrapolated from the last probe.
        probe_nz, probe_nt: Grid of the last probe.
        probe_error_z, probe_error_t: Estimated errors of the last probe.
        runs: Number of solver runs made.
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


@dataclass(frozen=True)
class ErrorEstimate:
    """Estimated discretisation error of one run (see ``estimate_error``).

    Errors are ``max_t |I(t) - I_exact(t)| / max_t I(t)`` for the exit intensity (for
    several intensities, the largest of their relative errors).

    Attributes:
        error: Total estimate, ``error_z + error_t``.
        error_z: Part from the z steps.
        error_t: Part from the t steps.
    """

    error: float
    error_z: float
    error_t: float


def check_scheme(scheme: str) -> None:
    if scheme not in ORDER:
        raise ValueError(f'scheme must be "euler" or "trapezoid", got {scheme!r}')


def _odd(n) -> int:
    n = max(3, int(math.ceil(n)))
    return n if n % 2 else n + 1


def _relative(diff: np.ndarray, peaks: np.ndarray) -> float:
    """Largest ``max_t |diff| / peak`` over the intensities with a positive peak (inf if not finite)."""
    if not np.all(np.isfinite(diff)):
        return math.inf
    worst = 0.0
    for row, peak in zip(diff, peaks):
        if peak > 0.0:
            worst = max(worst, float(np.max(np.abs(row))) / peak)
    return worst


def suggest(run: Run, *, nz: int, nt: int, tol: float, scheme: str, max_rounds: int) -> GridSuggestion:
    """The grid search of ``suggest_grid`` (documented there)."""
    check_scheme(scheme)
    if not tol > 0:
        raise ValueError("tol must be positive")
    if int(max_rounds) < 1:
        raise ValueError("max_rounds must be at least 1")
    order = ORDER[scheme]
    factor = 2.0 ** order - 1.0
    target = SAFETY * 0.5 * float(tol)  # each of the z and t errors

    def needed(n, err):
        """Points for which an error ``err`` at ``n`` points becomes ``target``."""
        if err == 0.0:
            return 3
        return _odd(1 + (n - 1) * (err / target) ** (1.0 / order))

    nz, nt = _odd(nz), _odd(nt)
    rounds = int(max_rounds)
    for k in range(rounds):
        _, fine = run(nz, nt)
        _, coarse_z = run((nz - 1) // 2 + 1, nt)
        _, coarse_t = run(nz, (nt - 1) // 2 + 1)
        peaks = np.max(fine, axis=1)
        if not np.all(np.isfinite(peaks)):
            err_z = err_t = math.inf
        else:
            err_z = _relative(fine - coarse_z, peaks) / factor
            err_t = _relative(fine[:, ::2] - coarse_t, peaks) / factor
        if not (math.isfinite(err_z) and math.isfinite(err_t)):
            err_z = err_t = math.inf
            nz_s, nt_s = _odd(2 * nz - 1), _odd(2 * nt - 1)
            converged = False
        else:
            nz_s, nt_s = needed(nz, err_z), needed(nt, err_t)
            converged = all(n - 1 <= 2 * (n_s - 1) and n_s - 1 <= 2 * (n - 1)
                            for n, n_s in ((nz, nz_s), (nt, nt_s)))
        if converged or k == rounds - 1:
            break
        # next probe: the suggestion, but at most 8 times finer per round
        nz, nt = min(nz_s, _odd(8 * (nz - 1) + 1)), min(nt_s, _odd(8 * (nt - 1) + 1))

    def scaled(err, n, n_s):
        return err * ((n - 1) / (n_s - 1)) ** order

    return GridSuggestion(nz=nz_s, nt=nt_s, error_z=scaled(err_z, nz, nz_s),
                          error_t=scaled(err_t, nt, nt_s), probe_nz=nz, probe_nt=nt,
                          probe_error_z=err_z, probe_error_t=err_t, runs=3 * (k + 1),
                          converged=converged)


def estimate(run: Run, *, nz: int, nt: int, scheme: str, t_max: float,
             exit_intensities: Optional[np.ndarray] = None) -> ErrorEstimate:
    """The estimate of ``estimate_error`` (documented there); ``exit_intensities`` of shape
    ``(m, nt)`` if the run's own intensities are already known."""
    check_scheme(scheme)
    nz, nt = int(nz), int(nt)
    if nz < 5 or nt < 5:
        raise ValueError("nz and nt must be at least 5 to estimate the error")
    order = ORDER[scheme]
    factor = 2.0 ** order - 1.0

    if exit_intensities is None:
        t, fine = run(nz, nt)
    else:
        fine = np.asarray(exit_intensities, dtype=float)
        t = np.linspace(0.0, float(t_max), nt)
    peaks = np.max(fine, axis=1)
    if not np.all(np.isfinite(peaks)):
        return ErrorEstimate(math.nan, math.nan, math.nan)
    if not np.any(peaks > 0.0):
        return ErrorEstimate(0.0, 0.0, 0.0)

    # z: compare with half the steps; if that run is unstable or far off (a coarse run near
    # its stability limit gives meaningless differences), compare with twice the steps
    _, coarse_z = run((nz - 1) // 2 + 1, nt)
    err_z = _relative(fine - coarse_z, peaks) / factor
    if not err_z <= COARSE_LIMIT:
        _, finer_z = run(2 * (nz - 1) + 1, nt)
        err_z = _relative(fine - finer_z, peaks) * 2.0 ** order / factor

    # t: every second point when nt is odd; otherwise interpolated with cubics (error ∝ Δt⁴)
    t_half, coarse_t = run(nz, (nt - 1) // 2 + 1)
    if (nt - 1) % 2 == 0:
        diff_t = fine[:, ::2] - coarse_t
    else:
        diff_t = np.array([cubic_interp(t_half, t, row) for row in fine]) - coarse_t
    err_t = _relative(diff_t, peaks) / factor
    if not err_t <= COARSE_LIMIT:
        _, finer_t = run(nz, 2 * (nt - 1) + 1)
        err_t = _relative(fine - finer_t[:, ::2], peaks) * 2.0 ** order / factor

    if not (math.isfinite(err_z) and math.isfinite(err_t)):
        return ErrorEstimate(math.nan, math.nan, math.nan)
    return ErrorEstimate(err_z + err_t, err_z, err_t)


def cubic_interp(x_new, x, y):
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
