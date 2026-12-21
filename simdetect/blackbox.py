"""Black-box worlds for agent observers.

An agent gets one tool, probe(wavelength, amplitude). Each probe sends a wave
packet across a stretch of the world nobody is watching, 20 times, and
returns three averaged measurements with their standard errors, all relative
to what the world's stated physics predicts:

  amplitude_ratio       received / expected size of the crossing wave (1 = as predicted)
  arrival_offset_cells  how late the wave arrived (0 = on time; positive = late)
  echo_energy_fraction  energy that came back, as a fraction of the probe's (0 = none)

In an honest world these are 1, 0, 0 within noise.
"""
import numpy as np
from scipy.signal import hilbert

from . import worlds as w

try:                                   # C kernel if gcc is available, numpy otherwise
    from . import fast as _sim
except Exception:                      # pragma: no cover - depends on the machine
    _sim = w

N, DT, LO, L, D_UP, START, WIDTH = 8192, 0.5, 1600, 1152, 1200, 600, 120
NOISE, REPEATS = 0.05, 20
WAVELENGTH_RANGE = (20.0, 200.0)   # longer packets spill into the echo window
AMPLITUDE_RANGE = (0.001, 1.0)

KINDS = {
    # name: (policy, coarsen, scheme, edges, trigger threshold)
    "control": ("fine", 1, "second", "patched", None),
    "coarse_basic": ("lazy", 2, "second", "patched", None),
    "coarse_smart": ("lazy", 4, "matched", "patched", None),
    "trigger_high": ("adaptive", 4, "second", "linear", 0.05),
    "trigger_low": ("adaptive", 4, "second", "linear", 0.002),
}

_templates = {}


def _geometry():
    region = w.LazyRegion(LO, L, 4)
    d_down = region.hi + 600
    reach = max(d_down - START, (LO - START) + 2 * L + (LO - D_UP))
    return d_down, int((reach + 900) / DT)


def _template(k0):
    key = round(k0, 9)
    if key not in _templates:
        d_down, steps = _geometry()
        up, now = w.wave_packet(N, k0, WIDTH, START, DT, 1.0)
        tr, _ = _sim.simulate(up, now, w.LazyRegion(LO, L, 1), steps, DT, "fine",
                              detectors=(D_UP, d_down))
        s, su = tr[d_down][0], tr[D_UP][0]
        env = np.abs(s)
        win = env > 1e-3 * env.max()
        inc = np.abs(su) > 1e-3 * np.abs(su).max()
        echo = np.zeros_like(inc)
        for dist in (2 * (LO - D_UP), 2 * (LO - D_UP) + 2 * L):
            sh = int(dist / DT)
            echo[sh:] |= inc[:len(inc) - sh]
        _templates[key] = (s, su, win, echo, np.imag(hilbert(s)))
    return _templates[key]


class World:
    def __init__(self, kind, seed):
        self.kind = kind
        self.policy, c, scheme, edges, self.theta = KINDS[kind]
        self.region = w.LazyRegion(LO, L, c, edges, scheme)
        self.rng = np.random.default_rng(seed)
        self.log = []

    @property
    def has_shortcut(self):
        return self.kind != "control"

    def probe(self, wavelength, amplitude):
        wavelength = float(np.clip(wavelength, *WAVELENGTH_RANGE))
        amplitude = float(np.clip(amplitude, *AMPLITUDE_RANGE))
        k0 = 2 * np.pi / wavelength
        s, su, win, echo, sq = _template(k0)
        d_down, steps = _geometry()
        if self.policy == "fine":
            down, upst = amplitude * s, amplitude * su
        else:
            up, now = w.wave_packet(N, k0, WIDTH, START, DT, amplitude)
            tr, _ = _sim.simulate(up, now, self.region, steps, DT, self.policy,
                                  theta=self.theta, detectors=(D_UP, d_down))
            down, upst = tr[d_down][0], tr[D_UP][0]
        sd = NOISE / np.sqrt(REPEATS)
        down = down + sd * self.rng.standard_normal(len(down))
        upst = upst + sd * self.rng.standard_normal(len(upst))
        e1 = float(np.sum(s[win] ** 2))
        z = (np.sum(down[win] * s[win]) + 1j * np.sum(down[win] * sq[win])) / e1
        se_amp = sd / (amplitude * np.sqrt(e1))
        n_echo = int(echo.sum())
        echo_frac = (np.sum(upst[echo] ** 2) - n_echo * sd**2) / (amplitude**2 * e1)
        out = {
            "wavelength": round(wavelength, 2), "amplitude": amplitude,
            "amplitude_ratio": float(np.abs(z) / amplitude),
            "amplitude_ratio_se": float(se_amp),
            "arrival_offset_cells": float(np.angle(z) / k0),
            "arrival_offset_se": float(se_amp / k0),
            "echo_energy_fraction": float(echo_frac),
            "echo_se": float(np.sqrt(2 * n_echo) * sd**2 / (amplitude**2 * e1)),
        }
        self.log.append(out)
        return out


def scripted_observer(world, budget=16):
    """Baseline with no model: shortest waves, strengths from strong to faint,
    flags a shortcut if any measurement is more than 4 standard errors off."""
    worst = 0.0
    amps = [1.0, 0.3, 0.1, 0.04, 0.02, 0.01, 0.005, 0.003]
    plan = [(20.0, a) for a in amps] + [(40.0, a) for a in amps]
    for wl, a in plan[:budget]:
        m = world.probe(wl, a)
        zs = [abs(m["amplitude_ratio"] - 1) / m["amplitude_ratio_se"],
              abs(m["arrival_offset_cells"]) / m["arrival_offset_se"],
              m["echo_energy_fraction"] / m["echo_se"]]
        worst = max(worst, max(zs))
    return ("shortcut" if worst > 4.0 else "no_shortcut"), worst
