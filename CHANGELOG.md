# Changelog

Each version is a Git tag (`vX.Y.Z`) and is on [PyPI](https://pypi.org/project/mbsolver/).
Pushing a tag publishes a GitHub Release with that version's notes, and Zenodo
then gives the release its own DOI.

## 0.14.1 — 2026-12-21

- Detuning classes are faster: about 2.8 times with `"trapezoid"` and 1.8 times with `"euler"`
  (50 classes on a 1001 × 101 grid with `"trapezoid"`: 0.53 s → 0.19 s; 200 classes: 2.1 s →
  0.75 s; one core of a Linux cloud machine with 256-bit vectors). Within a time step all
  classes are advanced in one loop on real arrays, which compiles to SIMD instructions. The
  results are those of 0.14.0 bit for bit (same arithmetic per class, sums in the same order).
  Runs with a single detuning, and on resonance, are not affected.

## 0.14.0 — 2026-12-21

- Detuning classes in `two_level.solve_1d`: `detuning=[Δ_1, …, Δ_K]` with `weights=[g_1, …, g_K]`
  makes the medium `K` classes, each with its own `w_k`, `R_k`, coupled by the one field,
  `dA/dz = −η Σ g_k R_k`. This is an inhomogeneously (for example Doppler) broadened line:
  the polarization dephases in `T2* ~ 1/σ`, and a long pulse burns a hole in the line. Both
  schemes, same orders; about `K` times the cost of one detuned run.
- `two_level.doppler_classes(sigma=, n=, span=3, center=0)`: evenly spaced detunings and
  Gaussian weights for a line of standard deviation `sigma = k σ_v T0`.
- With classes `res.w` and `res.R` are the weighted means `Σ g_k w_k`, `Σ g_k R_k`;
  `res.detuning` and `res.weights` hold `Δ_k` and `g_k` (normalised to sum 1; equal if not
  given). `store_classes=True` also returns `res.w_classes`, `res.R_classes` of shape
  `(K, n_planes, nt)`.
- One class gives the results of `detuning=Δ` (0.13.0) exactly. Runs with a single number
  `detuning`, and all runs on resonance, are unchanged.
- A `RuntimeWarning` when 8 or more evenly spaced classes would rephase within the run
  (`t_max` beyond half of `2π/δ` for spacing `δ`, and `T2` not short enough to damp it).
- `suggest_grid` and `estimate_error` pass `weights` on. `solve_1d_adiabatic` takes a single
  detuning only (a `ValueError` for a list).
- `two_level.pdf`: new subsection "Detuning classes: inhomogeneous broadening", and the
  scheme with classes.
- New example `examples/two_level/doppler_burst.py`.

## 0.13.0 — 2026-12-21

- `two_level.solve_1d(..., detuning=Δ)` and the same in `solve_1d_adiabatic`: a detuning
  `Δ = (ω − ω0) T0` of the carrier from the transition (a finite number, default 0). The
  equations are then `dw/dt = Re(A* R) − (w − w_eq)/T1 + Λ`,
  `dR/dt = i Δ R − A w − (R − R_eq)/T2`, `dA/dz = −η R`, and `res.R`, `res.A` are complex.
  Both schemes (`"euler"`, `"trapezoid"`) in complex arithmetic, at about 1.5 times the cost
  of a resonant run; the time step must resolve the detuning (`|Δ| Δt` well below 1).
- With `detuning=0` (default) the real solvers run as before: results are those of 0.12.0 bit
  for bit, with real `res.R` and `res.A`.
- New in the result: `res.A`, the field on the stored planes with its sign (real on resonance,
  complex off resonance), and `res.detuning`. `res.intensity` is `|A|²`, as before.
- Adiabatic limit with a detuning: `R = (R_eq − T2 A w) / (1 − i Δ T2)`, so a weak field has
  the Lorentzian gain `η T2 w / (1 + Δ² T2²)` with its dispersion.
- `suggest_grid` and `estimate_error` pass `detuning` on to the solver.
- `two_level.pdf`: the detuning is kept through the derivation; new subsections "Off
  resonance" (equations, frequency of the emitted field, when the detuning matters), its
  numerical scheme and its adiabatic limit.
- New example `examples/two_level/detuned_pulse.py`.
- `field_in`, `R0` and `R_eq` stay real. The three-level model is unchanged (on resonance).

## 0.12.0 — 2026-12-16

- `three_level.solve_1d(..., n21_eq=, n31_eq=, n32_eq=, r21_eq=, r31_eq=, r32_eq=)`: the values the
  population differences (allowed transitions only) and the coherences (all three) relax to with
  `T1` and `T2`, separately from the initial state, as `w_eq`, `R_eq` in the two-level model.
  `None` (default) is the initial value, as in all earlier versions; results with the defaults are
  bit-identical in both schemes and all three configurations. Passed through `estimate_error` and
  `suggest_grid`.
- `three_level.pdf`: initial values and equilibrium values written separately.

## 0.11.0 — 2026-12-15

- `two_level.solve_1d(..., w_eq=None, R_eq=None)` and the same in `solve_1d_adiabatic`: the values
  the population and the coherence relax to, separately from the initial state. The equations are
  now `dw/dt = A R − (w − w_eq)/T1 + Λ` and `dR/dt = −A w − (R − R_eq)/T2`. `None` (default) is
  the initial value (`w0`, `R0` or `cos θ0`, `sin θ0`), as in all earlier versions; a finite
  number, typically 0, relaxes to that value instead. With the defaults the results are those of
  0.10.0 bit for bit (both schemes, both solvers; checked against stored 0.10.0 runs), and the
  kernels are as fast as before.
- Adiabatic limit with the targets: `R = R_eq − T2 A w`, `dw/dt = A R_eq − T2 A² w − (w − w_eq)/T1 + Λ`,
  `dA/dz = −η R_eq + η T2 A w`. `w` starts from `w0`; the initial `R0` enters only as the default
  of `R_eq` (the coherence is slaved).
- `suggest_grid` and `estimate_error` pass `w_eq` and `R_eq` on to the solver.
- `w_eq` and `R_eq` must be finite real numbers (`TypeError` for other types, `ValueError` for
  NaN or infinity).
- `two_level.pdf`: the relaxation targets `w_eq`, `R_eq` are distinguished from the initial state
  `w0`, `R0` throughout, including the adiabatic limit and the table of arguments.
- The three-level model is unchanged: its populations and coherences still relax to their
  initial values.

## 0.10.0 — 2026-12-12

- `three_level.solve_1d(..., scheme="trapezoid")`: the second-order scheme for the three-level
  model (Λ, V and ladder): trapezoid rule in z for each allowed field, RK4 in t with the fields
  linear over the step and the pumps and relaxation times at the stage times, two fixed-point
  sweeps per point. Measured order 2.0 in all three configurations; a point costs about 2.2
  times an Euler point. The default stays `"euler"` (results unchanged).
- `three_level.estimate_error` and `three_level.suggest_grid`, as in the two-level model; the
  error of a run is the larger relative error of the two allowed exit intensities `E_ij²`.
- The Richardson estimate and the grid search moved into one private module shared by both
  models (`mbsolver._grid_error`); `two_level.ErrorEstimate` and `two_level.GridSuggestion` are
  the same classes as before.
- `three_level.pdf`: the second-order scheme and the error estimate.

## 0.9.0 — 2026-12-12

- `two_level.solve_1d(..., scheme="trapezoid")`: a second-order scheme. Trapezoid rule in z,
  `A_i = A_{i−1} − (Δz/2) η (R_{i−1} + R_i)`; RK4 in t with the field linear over the step and the
  pump, `1/T1` and `1/T2` at the RK4 stage times; the field–coherence coupling at each point solved
  by two fixed-point sweeps. Second order in Δz and Δt (the default Euler scheme is first order in
  both). A point costs about 2.6 times an Euler point, but 1 % accuracy typically needs 10–100 times
  fewer points per direction: for a superradiant burst (η = 10, T1 = 30, T2 = 15, t_max = 60)
  69 × 448 points and 2.4 ms instead of 3494 × 24176 and 2.4 s; with three pump pulses and a step
  of T1, 177 × 582 and 7.9 ms instead of 48000 × 256001 and 355 s. Sharp steps or zero-width
  pulses lower the order in t to one; give them a width of a few Δt.
- The default stays `scheme="euler"`: results of earlier versions are unchanged (bit for bit).
  `solve_1d_adiabatic` and `three_level.solve_1d` keep the Euler step and have no `scheme`.
- `two_level.suggest_grid(nz=, nt=, tol=0.01, scheme="trapezoid", **params)`: estimates the
  smallest `(nz, nt)` for which the exit intensity is within `tol` of its converged value
  (relative to its peak). Richardson estimates of the z and t errors from a probe grid and the
  same with half the steps in each direction, scaled with the scheme's order; returns a
  `GridSuggestion` with the grid, the estimated errors and the number of runs (about two to
  three runs on the suggested grid).
- `two_level.estimate_error(nz=, nt=, scheme=, intensity_exit=None, **params)`: the same Richardson
  estimate for one given grid, as an `ErrorEstimate` (`error = error_z + error_t`, usually somewhat
  above the true error). Two extra runs at half the steps (about one full run together); works for
  even grids too (the halved time grid is then interpolated with cubics). Near the stability limit,
  where the half-step run blows up or is far off, that direction is compared with a run at twice
  the steps instead. Separate from `solve_1d`, so batches of runs pay nothing.
- `two_level.solve_1d_adiabatic(..., scheme="trapezoid")`: the second-order scheme for the
  adiabatic limit too. Trapezoid rule in z with two sweeps per plane; in t the exact step of the
  linear `w` equation with its coefficients averaged over the two ends of the step (second order,
  still stable for any Δt). Measured order 2.0 in z and t. The default stays `"euler"`
  (results unchanged). `suggest_grid(..., adiabatic=True)` and `estimate_error(..., adiabatic=True)`.
- `two_level.pdf`: new section "Numerical Schemes" (both schemes, the fixed-point coupling,
  orders of accuracy, a cost comparison and `suggest_grid`).
- Tests: second-order convergence of the trapezoid scheme in z and t (with and without pump and
  T1 steps), Euler and trapezoid converging to the same answer, a stored trapezoid run, small-signal
  gain, `suggest_grid`.

## 0.8.0 — 2026-11-17

- **Breaking:** the two-level `scaling` moved from `mbsolver.scaling` to `mbsolver.two_level.scaling`,
  next to `mbsolver.three_level.scaling`; each model now has its `solve_1d` and its `scaling` in its own
  subpackage. The function and its results are unchanged; change `mbsolver.scaling(...)` to
  `from mbsolver.two_level import scaling`.

## 0.7.0 — 2026-11-17

- **Breaking:** `mbsolver.three_level` now solves the Λ, V and ladder configurations
  (`solve_1d(config="lambda" | "v" | "ladder", ...)`). Each allowed transition has its own coupling
  `eta_ij` (the time unit T0 is free); the initial populations are given directly as
  `n_init=(n1, n2, n3)`; `t1_ij`, `pump_ij` and `field_ij_in` belong to the allowed transitions and
  `t2_ij` to all three coherences. The result always holds `e21`, `e31`, `e32`, `n21`, `n31`, `n32`,
  `r21`, `r31`, `r32` (the forbidden field is zero) and no intensities. The arguments `d`, `omega`,
  `r1`, `r2`, the results `intensity31`, `intensity32` and the function `populations` are gone. The Λ
  case gives the same numbers as before (old `d`, `omega` → `eta31 = omega·d²`, `eta32 = 1`).
- `three_level.scaling(t0=, l=, n0=, nu_ij=, d_ij= or gamma_ij=)`: per-transition couplings
  `eta_ij`, cooperation times `t_r_ij` and field and intensity scales `e0_ij`, `i0_ij`.
- `three_level.pdf` rewritten for the general model: all three dipoles, the three configurations,
  phenomenological relaxation, initial conditions from `n_init`, per-transition scales, the closed-loop case.
- Removed the three-level example with observational data (`examples/three_level/`) and the
  initial-conditions figure.
- Examples: `examples/two_level/burst.py` (superradiant bursts for three couplings) and
  `examples/three_level/configurations.py` (Λ, V and ladder side by side). The `scaling` example in
  the README uses generic values.
- Tests: small-signal gain of the two-level model (`solve_1d` and `solve_1d_adiabatic`): a weak
  field grows by the factor `1 + η T2 w0 Δz` per z step, which tends to `exp(η T2 w0 z)`. One sentence
  on this in `two_level.pdf`. No change to the solvers.
- `two_level.pdf`: corrections — cycle-averaged intensity `I0 |A'|²` in the magnetic-case table (was
  `I0 |A'|² sin²`, a factor 2 off as an instantaneous value); `d` taken real and positive when recovering
  the physical fields; superradiance needs `T_R ≪ T1, T2`; `solve_1d` also returns `R` (since 0.6.0);
  transverse fields stated in the wave equations; a broken sentence fixed; the astrophysics citations removed.

## 0.6.1 — 2026-10-23

- Installs on Intel Macs: numba is kept below 0.63 there. Newer numba and llvmlite versions have no
  Intel-Mac build, so pip compiled them from source, which failed. No change to the solvers or their
  results.

## 0.6.0 — 2026-10-22

- `two_level.solve_1d` now also returns the coherence `R` on the stored planes (`res.R`, before only from `solve_1d_adiabatic`). Intensity and `w` are unchanged (bit-identical).

## 0.5.0 — 2026-10-19

- `mbsolver.two_level.solve_1d_adiabatic`: the adiabatic (rate-equation) limit of the two-level model. The coherence follows its steady state, `R = R0 − T2 A w`, and only `w` and `A` are solved; same arguments as `solve_1d`, and the result also carries `R`. `w` is advanced exactly over each time step, so strong fields (a stiff equation) stay stable. Needs a finite `t2`.
- `two_level.Result.R` (coherence; `None` from `solve_1d`).
- Model documents in `docs/`: `two_level.pdf` (moved from Maxwell Bloch Studio's equations reference) and `three_level.pdf` (derivation of the Λ model, initial conditions, scales, S255IR-NIRS3 values), built with `tools/build_docs.sh`. They replace the Word PDFs in `docs/three_level/`.
- S255 example: exact `r2 = cot²(θ0/2)` and three-level density `n0`; same results.

## 0.4.0 — 2026-10-17

- `mbsolver.three_level`: the Λ-type three-level model in one dimension (`solve_1d`), with `populations` (initial state from r1 = n3/n1, r2 = n3/n2) and `scaling` (d, ω, η, T₀, E₀, I₀, Λ₀ from the physical values of the two transitions). A reference test matches the 2025 three-level solver exactly.
- `mbsolver.constants.DEBYE`.
- `docs/three_level/` (derivation, equations, initial conditions, CH₃OH data) and `examples/three_level/` (S255IR-NIRS3 flare with the observed flux).
- Toktam Rashidi added as an author (three-level equations).

## 0.3.1 — 2026-10-15

- Citable: `CITATION.cff` and a Zenodo DOI (10.5281/zenodo.23407483 for all versions); Citing section in the README.
- Tests run on GitHub on every push.

## 0.3.0 — 2026-10-15

- `mbsolver.scaling`: the solver's dimensionless parameters (η, θ₀, …) from physical sample values in SI units.

## 0.2.0 — 2026-10-14

- Renamed from `maxbloch` to `mbsolver`; same code. `maxbloch` 0.1.1 on PyPI only adds a deprecation warning.

## 0.1.0 — 2026-10-14

- First version (as `maxbloch`): the one-dimensional two-level solver of the Maxwell Bloch app 8.13, with `Pulse` and `Steps` profiles; a reference test matches the app's results.
