# mbsolver

[![tests](https://github.com/vahid-anari/mbsolver/actions/workflows/tests.yml/badge.svg)](https://github.com/vahid-anari/mbsolver/actions/workflows/tests.yml)
[![PyPI](https://img.shields.io/pypi/v/mbsolver)](https://pypi.org/project/mbsolver/)
[![Python](https://img.shields.io/pypi/pyversions/mbsolver)](https://pypi.org/project/mbsolver/)
[![DOI](https://img.shields.io/badge/DOI-10.5281%2Fzenodo.23407483-blue)](https://doi.org/10.5281/zenodo.23407483)
![License](https://img.shields.io/badge/license-MIT-green)

Fast Maxwell-Bloch solvers in Python (numpy + numba) for astrophysical masers,
superradiance and coherent pulse propagation. Use them from scripts,
notebooks or cluster jobs; the Maxwell Bloch Studio desktop app runs on
the same code.

## Installation

```
pip install mbsolver
```

Requires Python 3.10+ (numpy and numba are installed with it). On Intel Macs numba
stays at 0.62, the last version built for them; with it, Python 3.10–3.13 are supported there.

## Two-level model in one dimension

Dimensionless equations for the population inversion `w`, the coherence `R`
and the field `A` along a medium `0 ≤ z ≤ 1`:

```
dw/dt = A R − (w − w_eq) / T1 + Λ(t)
dR/dt = −A w − (R − R_eq) / T2
dA/dz = −η R
```

The medium starts from `w0`, `R0` and relaxes towards `w_eq`, `R_eq`; by default these
are the initial values. The field `A(t)` entering at `z = 0` is given; population and coherence are
advanced with fourth-order Runge-Kutta in time, the field step by step in `z`.
The derivation from the two-level Hamiltonian is in
[`docs/two_level.pdf`](docs/two_level.pdf).

```python
import matplotlib.pyplot as plt
from mbsolver import Pulse, Steps
from mbsolver.two_level import solve_1d

res = solve_1d(
    t_max=300, nt=3001, nz=121, eta=40.0,
    theta0=0.003,                                  # or w0=..., R0=...
    pump=[Pulse(a=[2e-3, 1e-3], x0=[60, 180], w=[15, 25])],
    field_in=Pulse(a=1e-3, x0=30, w=5),            # A(t) at z = 0
    t1=Steps(y=[80, 40, 60], x0=[100, 200], w=[10, 0]),
    t2=5.0,
    n_planes=7,                                    # stored z planes, 0 ... 1
)

plt.plot(res.time, res.intensity[-1])              # intensity leaving the medium
plt.show()
```

### Arguments

| Argument | Meaning |
|----------|---------|
| `t_max`, `nt` | time grid from 0 to `t_max` with `nt` points |
| `nz` | number of z points |
| `eta` | coupling coefficient η |
| `theta0`, or `w0` and `R0` | initial state (`w0 = cos θ0`, `R0 = sin θ0`) |
| `w_eq`, `R_eq` | values `w` and `R` relax to with `T1` and `T2`: a finite number (e.g. `0`), or `None` (default) for the initial value |
| `t1`, `t2` | relaxation times: a number or `Steps` (> 0, `math.inf` for none) |
| `pump` | Λ(t): a `Pulse`, a number, or a list of them (summed) |
| `field_in` | A(t) at z = 0: a `Pulse`, a number, or `None` |
| `n_planes` | number of evenly spaced z planes returned (default 2: entrance and exit) |
| `scheme` | `"euler"` (default) or `"trapezoid"`; see [Numerical schemes](#numerical-schemes) |
| `detuning` | Δ = (ω − ω0) T0, carrier minus transition frequency (default 0); see [Detuning](#detuning). A list: detuning classes, see [Doppler broadening](#doppler-broadening) |
| `weights`, `store_classes` | weights of the detuning classes; whether to return every class |

### Result

`res.time`, `res.z` (positions of the stored planes), `res.intensity` (`|A|²`),
`res.w`, `res.R` and `res.A` (shape `(n_planes, nt)`), `res.pump`, `res.field_in`, `res.t1`,
`res.t2`, `res.detuning`. `res.A` is the field itself, with its sign.

### Detuning

With `detuning=Δ`, the carrier of the field is off the transition by `Δ = (ω − ω0) T0`
(in units of `1/T0`), and the coherence and the field are complex:

```
dw/dt = Re(A* R) − (w − w_eq) / T1 + Λ(t)
dR/dt = i Δ R − A w − (R − R_eq) / T2
dA/dz = −η R
```

```python
import numpy as np

res = solve_1d(t_max=40, nt=4001, nz=101, eta=3.0, w0=1.0, R0=0.0, t1=50.0, t2=2.0,
               field_in=Pulse(a=1e-3, x0=8, w=0.5), detuning=2.0, scheme="trapezoid")
amplitude, phase = np.abs(res.A[-1]), np.unwrap(np.angle(res.A[-1]))
frequency = -np.gradient(phase, res.time)          # of the exit field, relative to the carrier
```

`res.R` and `res.A` are complex arrays (real ones for `detuning=0`, which runs the real
solver as before); `res.intensity` is `|A|²`. `field_in` and `R_eq` are at the carrier
frequency, while the medium responds at its own: a free coherence turns as `exp(iΔt)`, and
light at the transition frequency has `−d(arg A)/dt = −Δ`. A weak field has the gain
`η T2 w / (1 + Δ² T2²)`, a Lorentzian line. Without `field_in` and with `R_eq = 0` nothing
is given at the carrier frequency, and the detuning only turns the phases of `R` and `A`:
intensity and `w` are those of the resonant run. Both schemes work as on resonance, at
about 1.5 times the cost; the time step must resolve the detuning (`|Δ| Δt` well below 1).
`solve_1d_adiabatic`, `suggest_grid` and `estimate_error` take `detuning` too.

### Doppler broadening

A list of detunings makes the medium a set of classes, each with its own `w_k` and `R_k`,
all coupled by the one field:

```
dw_k/dt = Re(A* R_k) − (w_k − w_eq) / T1 + Λ(t)
dR_k/dt = i Δ_k R_k − A w_k − (R_k − R_eq) / T2
dA/dz   = −η Σ_k g_k R_k          (Σ g_k = 1)
```

This is an inhomogeneously broadened line, for example the velocity classes of a gas.
`doppler_classes` gives the detunings and weights of a Gaussian line of standard deviation
`sigma = k σ_v T0`:

```python
import math
from mbsolver.two_level import doppler_classes, solve_1d

detuning, weights = doppler_classes(sigma=2.0, n=161, span=4)   # Δ_k, g_k
res = solve_1d(t_max=10, nt=2001, nz=101, eta=20.0, theta0=1e-3, t1=math.inf, t2=math.inf,
               scheme="trapezoid", detuning=detuning, weights=weights, store_classes=True)
res.intensity[-1]            # exit intensity
res.w[-1], res.R[-1]         # weighted means Σ g_k w_k and Σ g_k R_k (the polarization)
res.w_classes[:, -1, -1]     # inversion of every class at the exit, at t_max
```

`detuning` and `weights` can be any lists (several components, another line shape);
weights are normalised, and equal if not given. `η` is that of the whole medium. The run
time grows in proportion to `K`, but the classes are advanced side by side with SIMD
instructions, so a class costs a fraction of a run with one detuning (0.2 s for 50 classes
and 0.75 s for 200 on a 1001 × 101 grid with `"trapezoid"`, on one core of a Linux cloud
machine); memory grows with `K` only with `store_classes=True`.

Evenly spaced classes with spacing `δ` come back into phase at `t = 2π/δ`, which a
continuous line never does. Keep `t_max` below half of that (`n > 2·span·sigma·t_max/π + 1`
for `doppler_classes`); `solve_1d` warns otherwise. `solve_1d_adiabatic` takes a single
detuning only.

### Numerical schemes

`solve_1d(..., scheme=...)` has two schemes for the same equations:

- `"euler"` (default): explicit Euler step in `z`, `A_i = A_{i−1} − η R_{i−1} Δz`, and
  fourth-order Runge-Kutta (RK4) in `t` with `A`, `Λ`, `T1`, `T2` held at the start of each
  time step. First order in `Δz` and `Δt`. This is the scheme of all earlier versions, and
  its results are unchanged (bit for bit).
- `"trapezoid"`: trapezoid rule in `z`, `A_i = A_{i−1} − (Δz/2) η (R_{i−1} + R_i)`, and RK4
  in `t` with `A` linear over the time step and `Λ`, `1/T1`, `1/T2` at the RK4 stage
  times; the field and the coherence at each new point are coupled by two fixed-point
  sweeps. Second order in `Δz` and `Δt`.

A trapezoid step costs about 2.6 times an Euler step, but for the same accuracy it
typically needs 10–100 times fewer points in each direction. Cheapest grids for 1 % of
the peak exit intensity, for a superradiant burst with ringing (`t_max = 60`, `η = 10`,
`θ0 = 10⁻³`, `T1 = 30`, `T2 = 15`), and the same with three pump pulses and a step of
`T1` from 30 to 5:

| case | scheme | `nz × nt` | time |
|------|--------|-----------|------|
| burst | `"euler"` | 3494 × 24176 | 2.4 s |
| burst | `"trapezoid"` | 69 × 448 | 2.4 ms |
| with pump and `T1` step | `"euler"` | 48000 × 256001 | 355 s |
| with pump and `T1` step | `"trapezoid"` | 177 × 582 | 7.9 ms |

(Times on a Linux cloud machine; the first case takes 1.72 s and 1.6 ms on an Apple-silicon Mac.)
A sharp step (width 0) in `t1`, `t2` or `pump`, or a zero-width pulse, makes the trapezoid
scheme first order in `t`; give them a width of a few `Δt`. The equations of both schemes
are in the section "Numerical schemes" of [`docs/two_level.pdf`](docs/two_level.pdf).

`suggest_grid` estimates the smallest grid for a given accuracy. It runs a probe grid,
the same with half the `z` steps and with half the `t` steps, estimates the `z` and `t`
errors of the exit intensity by Richardson extrapolation (with the scheme's order),
and scales each to 40 % of `tol` (80 % together); if that grid is far from the probe, it
probes again there (at most `max_rounds` probes of three runs each). It costs about two to
three runs on the suggested grid:

```python
from mbsolver.two_level import solve_1d, suggest_grid

case = dict(t_max=60, eta=10.0, theta0=1e-3, t1=30.0, t2=15.0)
g = suggest_grid(nz=33, nt=201, tol=0.01, scheme="trapezoid", **case)   # first probe 33 × 201
res = solve_1d(**case, nz=g.nz, nt=g.nt, scheme="trapezoid")            # 105 × 661
g.error_z, g.error_t, g.runs, g.converged                               # estimates and cost
```

`estimate_error` gives the same estimate for one grid you already chose (two extra runs at half
the steps, about one full run together; pass the run's exit intensity to save one more). It is a
separate call, so a batch of runs pays nothing for it. The sum `error_z + error_t` is usually
somewhat above the true error:

```python
from mbsolver.two_level import estimate_error

res = solve_1d(**case, nz=101, nt=801, scheme="trapezoid")
est = estimate_error(**case, nz=101, nt=801, scheme="trapezoid", intensity_exit=res.intensity[-1])
est.error, est.error_z, est.error_t                                     # 0.70 %: true 0.44 %
```

### Adiabatic (rate-equation) limit

When `T2` is short compared with the times over which `A` and `w` change, the
coherence follows its steady state, `R = R_eq − T2 A w`, and two equations remain:

```
dw/dt = A R_eq − T2 A² w − (w − w_eq) / T1 + Λ(t)
dA/dz = −η R_eq + η T2 A w
```

`w` starts from `w0`; the coherence is slaved to `R_eq`, so the initial `R0` enters only as
the default of `R_eq`.

`solve_1d_adiabatic` takes the same arguments as `solve_1d` (with a finite
`t2`) and returns the same result (`res.R` included, as from `solve_1d`), so the two can be
compared directly. It has the same two schemes: `"euler"` (default) and `"trapezoid"`
(trapezoid rule in `z`; in `t` the exact step of the linear `w` equation with its coefficients
averaged over the step, second order and stable for any `Δt`). `suggest_grid` and
`estimate_error` take `adiabatic=True` for it. The limit differs from the full system during the first few `T2`
and in bursts faster than `T2`; see the section on it in
[`docs/two_level.pdf`](docs/two_level.pdf).

## Three-level model in one dimension

Levels are ordered by energy, `E1 < E2 < E3`. Two of the three transitions
are dipole allowed and carry fields; the third is forbidden:

| `config`   | allowed     | forbidden |
|------------|-------------|-----------|
| `"lambda"` | 3→1, 3→2    | 2↔1       |
| `"v"`      | 2→1, 3→1    | 3↔2       |
| `"ladder"` | 2→1, 3→2    | 3↔1       |

With `n_ij = n_i − n_j`, `W_ij = ½ E_ij R_ij` and fields as Rabi frequencies,
the dimensionless equations along `0 ≤ z ≤ 1` are

```
dn1/dt =  W21 + W31,   dn2/dt = W32 − W21,   dn3/dt = −W31 − W32
dR21/dt = E21 n21 + ½ (E31 R32 + E32 R31) − (R21 − R21_eq) / T2_21
dR31/dt = E31 n31 + ½ (E21 R32 − E32 R21) − (R31 − R31_eq) / T2_31
dR32/dt = E32 n32 − ½ (E21 R31 + E31 R21) − (R32 − R32_eq) / T2_32
dE_ij/dz = η_ij R_ij
```

The field of the forbidden transition is zero. The population differences of
the two allowed transitions relax with their `T1` to `n_ij_eq` and are pumped;
the coherences relax with `T2` to `r_ij_eq`. Both targets default to the
initial values (`n_init`, `c_ij`); give them separately, e.g. `n32_eq=0`, for a
medium that starts inverted but relaxes to no inversion. In Λ and V
the two transitions compete for the shared level; in the ladder, emission on
the upper step raises the inversion of the lower one (a cascade).

```python
import math
from mbsolver.three_level import solve_1d

res = solve_1d(
    config="ladder", t_max=200, nt=2001, nz=101,
    n_init=(0.05, 0.05, 0.9),                 # (n1, n2, n3), summing to 1
    eta21=10.0, eta32=10.0,                   # couplings of the allowed transitions
    c21=1e-3, c32=1e-3,                       # seeds: R_ij⁰ = c_ij · 2√(n_i n_j)
    t1_21=math.inf, t1_32=math.inf,
    t2_21=math.inf, t2_32=math.inf,           # t2 of the forbidden pair: inf by default
)
res.e32[-1], res.e21[-1]                      # upper step bursts first, then the lower one
```

`eta_ij`, `t1_ij`, `n_ij_eq`, `pump_ij` and `field_ij_in` are given only for the
allowed transitions; `t2_ij`, `c_ij` and `r_ij_eq` exist for all three coherences. Relaxation
times take numbers or `Steps`, pumps and entrance fields `Pulse`s, numbers or
lists, as in the two-level model. The result holds `time`, `z`, the fields
`e21`, `e31`, `e32`, the differences `n21`, `n31`, `n32` and the coherences
`r21`, `r31`, `r32` (shape `(n_planes, nt)`), and the inputs on the time grid.
The three-level solver has the same two schemes as the two-level model: `scheme="euler"`
(default, results of earlier versions unchanged) and `scheme="trapezoid"` (second order in
`z` and `t`). `three_level.estimate_error` and `three_level.suggest_grid` work as in the
two-level model, judged by the larger relative error of the two allowed exit intensities:

```python
from mbsolver.three_level import suggest_grid

case = dict(config="lambda", t_max=200, n_init=(0.3, 0.1, 0.6), eta31=8.0, eta32=12.0,
            c31=1e-3, c32=1e-3, t1_31=60.0, t1_32=60.0, t2_31=20.0, t2_32=20.0)
g = suggest_grid(nz=33, nt=201, tol=0.01, **case)                       # 253 × 1313
res = solve_1d(**case, nz=g.nz, nt=g.nt, scheme="trapezoid")
```

Time is in units of a free time unit `T0`; each transition has
`η_ij = T0 / T_R` with the cooperation time `T_R = 2ε0ħ / (n0 L k_ij |d_ij|²)`.
`mbsolver.three_level.scaling(t0=, l=, n0=, nu31=, d31=, ...)` computes, for
each transition given by its frequency and its dipole moment (or Einstein
coefficient `gamma_ij`), `eta_ij`, `t_r_ij` and the field and intensity scales
`e0_ij`, `i0_ij`; `mbsolver.constants.DEBYE` converts dipoles from debye.

The three-level equations were derived and checked with Toktam Rashidi. The
derivation, from the Hamiltonian to the dimensionless equations, with the
three configurations, initial conditions and physical scales, is in
[`docs/three_level.pdf`](docs/three_level.pdf).

## From physical values: `scaling` (two-level)

The solvers take dimensionless parameters. `mbsolver.two_level.scaling` computes them for the two-level model from the
physical sample values (SI units): transition frequency `nu` (Hz), spontaneous
decay rate `gamma` (s⁻¹), time unit `t0` (s), length `l` (m) and inverted
population density `n0` (m⁻³).

```python
import math
from mbsolver.two_level import scaling, solve_1d

s = scaling(nu=1.0e9, gamma=1.0e-8, t0=1.0e4, l=1.0e12, n0=1.0e-5)   # η ≈ 10.7
res = solve_1d(t_max=100, nt=20001, nz=101, eta=s["eta"], theta0=s["theta0"],
               t1=math.inf, t2=math.inf)
```

Besides `eta` (η = T₀/T_R) and `theta0` (θ₀ = 2/√N), the result holds `t_r`,
`N`, `omega`, `lambda`, `k`, `lambda0` (Λ₀ = 1/T₀) and the field, polarization
and intensity scales for an electric dipole (`d`, `e0`, `p0`, `i0_electric`)
and a magnetic dipole (`mu`, `b0`, `m0`, `i0_magnetic`). Times in the solver
are in units of `t0`.

## Examples

Short scripts in [`examples/`](examples) (in the repository, not in the
PyPI package; they need matplotlib):

- [`examples/two_level/burst.py`](examples/two_level/burst.py): superradiant
  bursts of a fully inverted two-level medium for three couplings η.
- [`examples/two_level/detuned_pulse.py`](examples/two_level/detuned_pulse.py): a weak
  pulse through an amplifier on and off resonance: intensity, frequency and spectrum of
  the exit field.
- [`examples/two_level/doppler_burst.py`](examples/two_level/doppler_burst.py): a
  superradiant burst from a Doppler-broadened medium for several line widths, and the
  inversion left in each velocity class.
- [`examples/three_level/configurations.py`](examples/three_level/configurations.py):
  the Λ, V and ladder configurations side by side, showing the competition for
  a shared level and the ladder's cascade.

## Profiles

`Pulse(a, x0, w)` is a sum of sech² pulses, `a_i sech²((t − x0_i) / w_i)`.
Give `wl` and `wr` instead of `w` for a different width on each side.

`Steps(y, x0, w)` goes from level `y[0]` to `y[1]` around `x0[0]`, then to
`y[2]` around `x0[1]`, and so on, each step smoothed as `(1 + tanh)/2` with
width `w` (0 for a sharp step). `x0` and `w` have one value fewer than `y`.

A zero width gives a single point (pulse) or a sharp step; an infinite width
a constant. `profile.evaluate(t)` returns the values on any grid.

## Development

```
pip install -e ".[dev]"
pytest
```

The tests include a reference run that must match the solver of the Maxwell
Bloch app (version 8.13) exactly, and physics checks (Bloch rotation at the
entrance, relaxation balance, uncoupled propagation, small-signal gain). With the default
relaxation targets, both schemes of both two-level solvers must reproduce stored runs of 0.10.0
bit for bit; relaxation to `w_eq`, `R_eq` is checked against the exact exponential decay (also
with `Steps` of `T1`, `T2`) and for second-order convergence. The trapezoid scheme
is checked for second-order convergence in `z` and `t` (also with pump and `T1` steps), for
convergence to the same answer as the Euler scheme, and against a stored run; `suggest_grid`
for meeting its tolerance. The three-level
Λ case must match a stored run of the earlier Λ-only solver; all three configurations
are checked for purity conservation, Bloch rotation and the reduction to the two-level
model, and the relaxation targets `n_ij_eq`, `r_ij_eq` against the exact exponential decay and
the two-level model with `w_eq`, `R_eq`. `scaling`
is checked against the values of Maxwell Bloch Studio.

The model documents `docs/two_level.pdf` and `docs/three_level.pdf` are built
from their LaTeX sources with `sh tools/build_docs.sh` (needs LaTeX with
`latexmk`); commit the rebuilt PDFs with the sources.

What changed in each version is in [`CHANGELOG.md`](CHANGELOG.md). Pushing a
tag `vX.Y.Z` publishes a GitHub Release with that version's section of the
changelog, and Zenodo gives it a DOI; update `version` and `date-released` in
`CITATION.cff` before tagging.

## Earlier name

Up to 0.1.0 this package was called `maxbloch`; 0.2.0 is the same code under
the new name. `maxbloch` stays on PyPI unchanged (0.1.1 only adds a
deprecation warning) but gets no updates; change `maxbloch` to `mbsolver` in
your imports.

## Citing

If you use mbsolver in published work, please cite it:

> Anari, V., & Rashidi, T. *mbsolver: Fast Maxwell-Bloch solvers for masers, superradiance and
> coherent pulse propagation*. Zenodo. https://doi.org/10.5281/zenodo.23407483

This DOI always points to the latest version. Each release also has its own
DOI (for 0.3.1: [10.5281/zenodo.23407484](https://doi.org/10.5281/zenodo.23407484));
cite the version you used, which you find under *Versions* on the Zenodo page.
GitHub's **Cite this repository** button gives the same in BibTeX and APA.

## License

MIT License. See [LICENSE](LICENSE).

## Authors

Vahid Anari ·
[GitHub](https://github.com/vahid-anari) ·
[LinkedIn](https://www.linkedin.com/in/vahid-anari/) ·
[ORCID](https://orcid.org/0000-0002-2464-3989)

Toktam Rashidi ·
[GitHub](https://github.com/toktamrashidi) ·
[LinkedIn](https://www.linkedin.com/in/toktam-r-71951996/) ·
[ORCID](https://orcid.org/0009-0007-2978-7985)

Related projects: [sciwidgets](https://github.com/vahid-anari/sciwidgets) ·
[linecat](https://github.com/vahid-anari/linecat)
