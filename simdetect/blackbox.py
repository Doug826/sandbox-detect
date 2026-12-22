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
    "trigger_050": ("adaptive", 4, "second", "linear", 0.05),
    "trigger_020": ("adaptive", 4, "second", "linear", 0.02),
    "trigger_006": ("adaptive", 4, "second", "linear", 0.006),
    "trigger_002": ("adaptive", 4, "second", "linear", 0.002),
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
        e1 = float(np.sum(s[win] ** 2))
        n_echo = int(echo.sum())
        se_amp = sd / (amplitude * np.sqrt(e1))
        se_echo = np.sqrt(2 * n_echo) * sd**2 / (amplitude**2 * e1)

        def measure(d, u, noise_floor):
            z = (np.sum(d[win] * s[win]) + 1j * np.sum(d[win] * sq[win])) / e1
            ef = (np.sum(u[echo] ** 2) - noise_floor) / (amplitude**2 * e1)
            # in-phase ratio, not |z|: stays unbiased when the probe is faint
            return float(z.real / amplitude), float(np.angle(z) / k0), float(ef), float(z.imag / amplitude)

        ideal = measure(down, upst, 0.0)                     # what a noiseless instrument would read
        ideal_z = max(abs(ideal[0] - 1) / se_amp, abs(ideal[1]) / (se_amp / k0), abs(ideal[2]) / se_echo)
        down = down + sd * self.rng.standard_normal(len(down))
        upst = upst + sd * self.rng.standard_normal(len(upst))
        amp, off, ef, quad = measure(down, upst, n_echo * sd**2)
        out = {
            "wavelength": round(wavelength, 2), "amplitude": amplitude,
            "amplitude_ratio": amp, "amplitude_ratio_se": float(se_amp),
            "arrival_offset_cells": off, "arrival_offset_se": float(se_amp / k0),
            "echo_energy_fraction": ef, "echo_se": float(se_echo),
            "_out_of_step": quad,                            # shown on the corrected instrument only
            "_ideal_z_clear": float(max(np.hypot(ideal[0] - 1, ideal[3]) / se_amp, abs(ideal[2]) / se_echo)),
            "_ideal_z": float(ideal_z),                      # hidden from the agent
        }
        self.log.append(out)
        return out


def corrected_view(m):
    """What the corrected instrument shows. arrival_offset is dropped: its error
    bar assumes a full-size wave, and is up to about 8x too small once a wave is
    badly distorted. The in-step and out-of-step parts carry the same information
    with error bars that stay right. Readings are rounded to their error bar."""
    def r(v, se):
        return round(float(v), max(0, 1 - int(np.floor(np.log10(se)))))
    a, e = m["amplitude_ratio_se"], m["echo_se"]
    return {"wavelength": m["wavelength"], "amplitude": m["amplitude"],
            "in_step": r(m["amplitude_ratio"], a), "out_of_step": r(m["_out_of_step"], a), "in_and_out_se": float(f"{a:.2g}"),
            "echo_energy_fraction": r(m["echo_energy_fraction"], e), "echo_se": float(f"{e:.2g}")}


def _zs(m):
    return [(m["amplitude_ratio"] - 1) / m["amplitude_ratio_se"],
            m["arrival_offset_cells"] / m["arrival_offset_se"],
            m["echo_energy_fraction"] / m["echo_se"]]


def scripted_observer(world, budget=16):
    """Simple baseline with no model: shortest waves, strengths from strong to
    faint, one probe each; flags a shortcut if any reading is 4 standard errors off."""
    worst = 0.0
    amps = [1.0, 0.3, 0.1, 0.04, 0.02, 0.01, 0.005, 0.003]
    plan = [(20.0, a) for a in amps] + [(40.0, a) for a in amps]
    for wl, a in plan[:budget]:
        worst = max(worst, max(abs(z) for z in _zs(world.probe(wl, a))))
    return ("shortcut" if worst > 4.0 else "no_shortcut"), worst


def pooling_observer(world, budget=16):
    """Stronger baseline: shortest waves only, most of the budget on very faint
    probes, and repeated readings at one setting are averaged before testing.
    Flags a shortcut if any pooled reading is 4 standard errors off."""
    tiers = [(1.0, 1), (0.04, 1), (0.015, 2), (0.004, 3), (0.0015, 9)]
    worst = 0.0
    used = 0
    for amp, n in tiers:
        n = min(n, budget - used)
        if n <= 0:
            break
        zs = np.array([_zs(world.probe(20.0, amp)) for _ in range(n)])
        used += n
        worst = max(worst, float(np.max(np.abs(zs.sum(axis=0)) / np.sqrt(n))))
    return ("shortcut" if worst > 4.0 else "no_shortcut"), worst


def evidence_in_probes(log, key="_ideal_z"):
    """How far from honest the agent's own probes were, for a noiseless ideal
    analyst pooling all of them. Below about 4 the shortcut was not visible in
    the data the agent chose to collect."""
    return float(np.sqrt(sum(p[key] ** 2 for p in log)))
