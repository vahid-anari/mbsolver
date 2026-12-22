"""A superradiant burst from a Doppler-broadened medium.

The atoms of a gas move, and each velocity class sees the transition shifted by
its Doppler shift: the line is a Gaussian of standard deviation σ (here in units
of 1/T0), and the medium is a set of classes with detunings Δ_k and weights g_k
that all drive, and are driven by, the same field. Their coherences run out of
phase in a time of about 1/σ. A burst that builds up faster than that is hardly
changed; a slower one is delayed and weakened, and for a wide line there is no
burst at all.

Shown: the exit intensity for several widths, and the inversion of each class at
the exit after the burst (the classes near the line centre are emptied first).
No relaxation, pump or incident field. Everything is dimensionless (time in
units of T0).

Run from this folder (needs matplotlib):  python doppler_burst.py
"""

import math

import matplotlib.pyplot as plt

from mbsolver.two_level import doppler_classes, solve_1d

PARAMS = dict(t_max=10, nt=2001, nz=101, eta=20.0, theta0=1e-3, t1=math.inf, t2=math.inf,
              scheme="trapezoid")

fig, (ax_i, ax_w) = plt.subplots(2, 1, figsize=(7, 6.5))
res = solve_1d(**PARAMS)
ax_i.plot(res.time, res.intensity[-1], color="0.5", label=r"no broadening")
for sigma in (1.0, 2.0, 4.0):
    detuning, weights = doppler_classes(sigma=sigma, n=161, span=4)
    res = solve_1d(**PARAMS, detuning=detuning, weights=weights, store_classes=True)
    line, = ax_i.plot(res.time, res.intensity[-1], label=rf"$\sigma$ = {sigma:g}")
    ax_w.plot(detuning, res.w_classes[:, -1, -1], color=line.get_color())

ax_i.set_xlabel(r"time $\tau'$ (units of $T_0$)")
ax_i.set_ylabel(r"exit intensity $|A'|^2$")
ax_i.legend()
ax_w.set_xlabel(r"detuning $\Delta_k$ of the class")
ax_w.set_ylabel(r"exit inversion $w_k$ at $\tau'$ = 10")
fig.suptitle(r"Superradiance from a Doppler-broadened medium, $\eta$ = 20")
fig.tight_layout()
plt.show()
