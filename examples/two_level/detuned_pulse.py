"""A weak pulse through an amplifier, on and off resonance.

A short pulse with carrier frequency ω enters an inverted two-level medium whose
transition is at ω0. With the detuning Δ = (ω − ω0) T0 the coherence and the field
are complex (res.R, res.A). The medium amplifies near its own frequency: the gain
has a Lorentzian line of half width 1/T2, so the part of the pulse spectrum close
to ω0 grows most, and off resonance the amplified light is pulled from the carrier
towards the transition.

Shown at the exit of the medium: the intensity |A'|², the frequency of the field
relative to the carrier, −d(arg A')/dτ', and the spectrum |Ã'(ν)|² with the
transition at ν = −Δ. Everything is dimensionless (time in units of T0).

Run from this folder (needs matplotlib):  python detuned_pulse.py
"""

import matplotlib.pyplot as plt
import numpy as np

from mbsolver import Pulse
from mbsolver.two_level import solve_1d

T2 = 2.0
fig, (ax_i, ax_f, ax_s) = plt.subplots(3, 1, figsize=(7, 9))
for delta in (0.0, 2.0, 4.0):
    res = solve_1d(t_max=40, nt=4001, nz=101, eta=3.0, w0=1.0, R0=0.0, t1=50.0, t2=T2,
                   field_in=Pulse(a=1e-3, x0=8, w=0.5), detuning=delta, scheme="trapezoid")
    time, field = res.time, res.A[-1]
    line, = ax_i.plot(time, res.intensity[-1], label=rf"$\Delta$ = {delta:g}")

    # frequency of the field relative to the carrier, where the field is not negligible
    shift = -np.gradient(np.unwrap(np.angle(field)), time)
    seen = res.intensity[-1] > 1e-4 * res.intensity[-1].max()
    ax_f.plot(time[seen], shift[seen], color=line.get_color())

    # spectrum: with the carrier exp(-iωt), a component exp(-iντ') of A' is at ω + ν
    n = 8 * len(time)  # zero padding, for a smooth curve
    nu = -2 * np.pi * np.fft.fftshift(np.fft.fftfreq(n, time[1] - time[0]))
    spectrum = np.abs(np.fft.fftshift(np.fft.fft(field, n))) ** 2
    ax_s.plot(nu, spectrum / spectrum.max(), color=line.get_color())
    ax_s.axvline(-delta, color=line.get_color(), ls=":", lw=1)

ax_i.set_yscale("log")
ax_i.set_ylim(1e-9, None)
ax_i.set_xlabel(r"time $\tau'$ (units of $T_0$)")
ax_i.set_ylabel(r"exit intensity $|A'|^2$")
ax_i.legend()
ax_f.set_xlabel(r"time $\tau'$ (units of $T_0$)")
ax_f.set_ylabel(r"frequency $-\partial_{\tau'} \arg A'$")
ax_s.set_xlim(-8, 4)
ax_s.set_xlabel(r"frequency $\nu$ relative to the carrier (dotted: transition, $-\Delta$)")
ax_s.set_ylabel("exit spectrum (peak = 1)")
fig.suptitle(rf"A weak pulse through an amplifier, $T_2' = {T2:g}$")
fig.tight_layout()
plt.show()
