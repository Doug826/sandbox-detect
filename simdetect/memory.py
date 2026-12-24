"""How much must a world remember about a wave while nobody can see it?

Setting. The 1D ring of worlds.py. The observer sends a random waveform
rightwards. At one instant T0 the whole wave is inside the unwatched stretch.
Whatever comes out later can depend on the wave only through what the simulator
has stored at T0. Call that B bits. The simulator may otherwise be anything:
nonlinear, adaptive, with unlimited computing power and private randomness.

Lower limit (`guaranteed_catch`). Let the observer pick one of M waveforms at
random and guess which from the detector record. A B-bit store has at most 2^B
states, so whatever the simulator does the guess is right with probability at
most 2^B / M. In the honest world it is wrong with probability at most eps(M),
which the dependence-testing bound of Polyanskiy, Poor and Verdu (2010) gives
for random Gaussian waveforms. So calling "shortcut" on a wrong guess catches
every B-bit simulator with probability at least 1 - 2^B / M, at a false-alarm
rate of at most eps(M). The sliver of wave still outside the stretch at T0 is
assumed to follow honest physics and not be consulted; `leak_tv` allows for it.
This is the standard duality between coding over a
channel and simulating it (Bennett et al. 2002).

Upper limit (`Rounder`). A simulator that also produces the detector noise can
round the wave coarsely and pass the rounding error off as that noise.
`noise_control_kl` bounds how far its output is from the honest world's, for
any wave sent, so no test at all can do better than the bound.
"""
import numpy as np

from . import worlds as w
from .blackbox import DT, L, LO, N, _sim

SIGMA = 0.05                       # detector noise per sample, one reading
SPAN = 980                         # length of the waveform in cells
T0 = 1130                          # time when the wave is wholly inside
HI = LO + L + 1
NREG = HI - LO
DETS = (LO - 400, HI + 200)
T_END = 3000


def omega(k):
    return (2 / DT) * np.arcsin(DT * np.abs(np.sin(k / 2)))


_K = 2 * np.pi * np.fft.rfftfreq(N)


def right_moving(u):
    """(u one step earlier, u) for a rightward-moving wave with profile u."""
    U = np.fft.rfft(u, axis=-1)
    return np.fft.irfft(U * np.exp(1j * omega(_K) * DT), N, axis=-1), u


def jump(prev, now, steps):
    """Advance the uniform ring by `steps` time steps in one go, exactly."""
    U, V, om = np.fft.rfft(now, axis=-1), np.fft.rfft(prev, axis=-1), omega(_K)
    s = np.sin(om * DT)
    s[0] = 1.0
    f = lambda m: np.where(_K == 0, m, np.sin(om * DT * m) / s)
    a = f(steps + 1) * U - f(steps) * V       # u(m) = [sin((m+1)w) u0 - sin(m w) u(-1)] / sin w
    b = f(steps) * U - f(steps - 1) * V
    return np.fft.irfft(b, N, axis=-1), np.fft.irfft(a, N, axis=-1)


def waveform_basis(kmax, kmin=0.05):
    """Tapered sines and cosines filling SPAN cells just left of the stretch."""
    x = np.arange(SPAN)
    j = np.arange(int(np.ceil(kmin * SPAN / (2 * np.pi))), int(kmax * SPAN / (2 * np.pi)) + 1)
    ramp = np.clip(np.minimum(x, SPAN - 1 - x) / 150, 0, 1)
    taper = np.sin(np.pi / 2 * ramp) ** 2
    ph = 2 * np.pi * np.outer(j, x) / SPAN
    B = np.zeros((2 * len(j), N))
    B[:, LO - 10 - SPAN:LO - 10] = np.concatenate([np.cos(ph), np.sin(ph)]) * taper
    return B


def scale_to_rms(B, rms):
    """Scale so a waveform with standard normal weights has this rms height."""
    return B * rms / np.sqrt((B[:, LO - 10 - SPAN + 160:LO - 170] ** 2).sum(0).mean())


def record(prev, now, t):
    """Noise-free detector record from a full-field state at time t to T_END."""
    region = w.LazyRegion(LO, L, 1)
    tr, _ = _sim.simulate(prev, now, region, int((T_END - t) / DT), DT, "fine", detectors=DETS)
    return np.concatenate([tr[d] for d in DETS], axis=1)


class Channel:
    """The honest world as a map from waveform weights z to detector record."""

    def __init__(self, kmax=1.0, rms=0.3):
        self.B = scale_to_rms(waveform_basis(kmax), rms)
        self.prev, self.now = jump(*right_moving(self.B), int(T0 / DT))   # state at T0
        self.H = record(self.prev, self.now, T0)                          # rows: weights, cols: samples
        self.g = np.linalg.svd(self.H, compute_uv=False) / SIGMA          # gains in noise units
        op, on = self.prev.copy(), self.now.copy()
        op[:, LO:HI] = on[:, LO:HI] = 0
        out = np.linalg.svd(record(op, on, T0), compute_uv=False) / SIGMA
        # the little that is not inside at T0 changes the record by at most this much
        # in total variation, on average over waveforms (Pinsker)
        self.leak_tv = float(min(1, np.sqrt((out**2).sum() / 4)))
        self.bits = float(0.5 * np.log2(1 + self.g**2).sum())             # mutual information

    def density(self, draws, rng):
        """Samples of the information density (bits) for random Gaussian waveforms."""
        z, n = rng.standard_normal((2, draws, len(self.g)))
        y = self.g * z + n
        return self.bits + (y**2 / (1 + self.g**2) - n**2).sum(1) * 0.5 / np.log(2)

    def guaranteed_catch(self, B, draws=200000, seed=0):
        """For each store size B (bits): the best guaranteed (catch rate - false-alarm rate)."""
        i = np.sort(self.density(draws, np.random.default_rng(seed)))
        logm = np.arange(1, self.bits + 60, 0.5)
        eps = np.array([np.mean(2.0 ** -np.maximum(i - (m - 1), 0)) for m in logm])
        return np.array([max(0.0, np.max(1 - eps - 2.0 ** np.minimum(b - logm, 0)) - self.leak_tv) for b in np.atleast_1d(B)])


# ---- simulators that store less -------------------------------------------------

def to_modes(prev, now):
    """Stretch contents -> right- and left-moving Fourier modes, real numbers."""
    q = 2 * np.pi * np.fft.rfftfreq(NREG)[1:]
    U, V = (np.fft.rfft(a[..., LO:HI], axis=-1, norm="ortho") for a in (now, prev))
    e = np.exp(1j * omega(q) * DT)
    R = (V[..., 1:] - U[..., 1:] / e) / (e - 1 / e)
    Lm = U[..., 1:] - R
    s = np.sqrt(2)
    return np.concatenate([s * R.real, s * R.imag, s * Lm.real, s * Lm.imag, U[..., :1].real, (U[..., :1].real - V[..., :1].real) / DT], -1)


def from_modes(m, prev, now):
    q = 2 * np.pi * np.fft.rfftfreq(NREG)[1:]
    n = len(q)
    s = np.sqrt(2)
    R = (m[..., :n] + 1j * m[..., n:2 * n]) / s
    Lm = (m[..., 2 * n:3 * n] + 1j * m[..., 3 * n:4 * n]) / s
    e = np.exp(1j * omega(q) * DT)
    U = np.concatenate([m[..., 4 * n:4 * n + 1], R + Lm], -1)
    V = np.concatenate([m[..., 4 * n:4 * n + 1] - DT * m[..., 4 * n + 1:], R * e + Lm / e], -1)
    p, u = prev.copy(), now.copy()
    u[..., LO:HI] = np.fft.irfft(U, NREG, axis=-1, norm="ortho")
    p[..., LO:HI] = np.fft.irfft(V, NREG, axis=-1, norm="ortho")
    return p, u


class Rounder:
    """Stores the stretch's modes rounded to a step set by the detector noise.

    noise_share f: how much of the detector noise the rounding error replaces.
    noise_control=False leaves the detectors honest, so the error comes on top.
    Dither (a pseudo-random offset, regenerated from a fixed key and not counted
    as storage) makes the error uniform and independent of the wave.

    Rounding every mode equally would let a few directions, where many modes'
    errors add up at the detectors, set the step for all. So the error along
    those directions is stored too, more finely, and taken off again.
    """
    CAP = 2.0                                            # most any direction may weigh
    _shape = None

    def __init__(self, f, noise_control=True):
        self.f, self.noise_control = f, noise_control
        if Rounder._shape is None:                       # response of every mode, once
            nm = 4 * (NREG // 2) + 2
            G = np.vstack([record(*from_modes(e, *np.zeros((2, len(e), N))), T0) for e in np.array_split(np.eye(nm), 40)])
            size = 1 / np.sqrt((G**2).sum(1))            # equal weight at the detectors
            Gs = G * size[:, None]
            lam, Q = np.linalg.eigh(Gs @ Gs.T)
            heavy = lam > self.CAP
            A, t = Q[:, heavy], np.sqrt(self.CAP / lam[heavy])
            share = np.minimum(lam, self.CAP) / (self.CAP * 1.0001)
            keep = lam > 1e-9
            V = (Q[:, keep].T @ Gs) / np.sqrt(lam[keep])[:, None]
            Rounder._shape = (size * SIGMA / np.sqrt(self.CAP * 1.0001), A, t, V, np.sqrt(1 - share[keep]))
        self.unit, self.A, self.t, self.V, self.left = Rounder._shape
        self.step = np.sqrt(12 * f)

    def store(self, prev, now, rng):
        """What is kept: rounded modes, and rounded corrections along heavy directions."""
        x = to_modes(prev, now) / self.unit
        d = (rng.random(x.shape) - 0.5) * self.step
        i = np.round((x + d) / self.step)
        rho = (i * self.step - d - x) @ self.A / self.t
        d2 = (rng.random(rho.shape) - 0.5) * self.step
        i2 = np.round((rho + d2) / self.step)
        return (i, d, x), (i2, d2, rho)

    def rebuild(self, kept):
        (i, d, _), (i2, d2, _) = kept
        return i * self.step - d - ((i2 * self.step - d2) * self.t) @ self.A.T

    def _noise(self, shape, rng):
        """Gaussian with the covariance the rounding error has at f = 1."""
        e = rng.standard_normal((shape[0], len(self.unit)))
        return e - (e @ self.A) @ self.A.T + (rng.standard_normal((shape[0], len(self.t))) * self.t) @ self.A.T

    def record(self, prev, now, rng):
        """Noisy detector record, the way this simulator would produce it."""
        x = self.rebuild(self.store(prev, now, rng))
        if self.noise_control:
            x = x + np.sqrt(1 - self.f) * self._noise(x.shape, rng)
        y = record(*from_modes(x * self.unit, prev, now), T0)
        n = rng.standard_normal(y.shape)
        if self.noise_control:                           # only the noise the modes do not already carry
            n = n - ((n @ self.V.T) * (1 - self.left)) @ self.V
        return y + SIGMA * n


def index_bits(rounder, ch, rng, n=400):
    """Mean stored bits per wave: length of an ideal code for the rounded numbers
    given their dither, knowing only each number's typical size (a Gaussian model)."""
    from scipy.stats import norm
    z = rng.standard_normal((n, len(ch.B)))
    total = 0.0
    for (i, d, x), sd in zip(rounder.store(z @ ch.prev, z @ ch.now, rng),
                             (np.sqrt((to_modes(ch.prev, ch.now) ** 2).sum(0)) / rounder.unit, None)):
        sd = np.sqrt((x**2).mean(0)) if sd is None else np.sqrt(sd**2 + 1e-6 * rounder.step**2)
        a, b = ((i - 0.5) * rounder.step - d) / sd, ((i + 0.5) * rounder.step - d) / sd
        p = np.where(a > 0, norm.sf(a) - norm.sf(b), norm.cdf(b) - norm.cdf(a))
        total += float(-np.log2(np.maximum(p, 1e-300)).sum(1).mean())
    return total


def noise_control_kl(f, numbers=None):
    """Upper bound on KL(simulator || honest) in nats per wave, for any wave sent:
    swap each stored number's uniform rounding error for a Gaussian of equal size."""
    from scipy.stats import norm
    if numbers is None:
        numbers = 4 * (NREG // 2) + 2 + (len(Rounder._shape[2]) if Rounder._shape else 0)
    if f >= 1:
        return numbers * 0.5 * np.log(np.pi * np.e / 6)
    x = np.linspace(-9, 9, 40001)
    h, s = np.sqrt(3 * f), np.sqrt(1 - f)                # uniform on [-h, h] has variance f
    p = (norm.cdf((x + h) / s) - norm.cdf((x - h) / s)) / (2 * h)
    lp = np.log(np.maximum(p, 1e-300)) - norm.logpdf(x)
    return float(numbers * np.sum(p * lp) * (x[1] - x[0]))


class GridShortcut:
    """The shortcuts of worlds.py, storing two numbers per kept point."""

    def __init__(self, c, order=2, digits=64):
        self.c, self.digits = c, digits
        self.region = w.LazyRegion(LO, L, c, "patched", f"order{order}")
        self.bits = 2 * len(self.region.kept) * digits

    def record(self, ch, z, rng):
        out = []
        prev, now = right_moving(z @ ch.B)
        tr, _ = _sim.simulate(prev, now, self.region, int(T_END / DT), DT, "lazy" if self.c > 1 else "fine", detectors=DETS)
        skip = int(T0 / DT)
        y = np.concatenate([tr[d][:, skip:] for d in DETS], axis=1)
        return y + SIGMA * rng.standard_normal(y.shape)


class FixedPoint:
    """Full grid, every stored number rounded to `digits` bits over [-2, 2)."""

    def __init__(self, digits):
        self.digits, self.bits = digits, 2 * NREG * digits

    def record(self, ch, z, rng):
        p, u = z @ ch.prev, z @ ch.now
        q = 4 / 2**self.digits
        for a in (p, u):
            a[:, LO:HI] = np.clip((np.floor(a[:, LO:HI] / q) + 0.5) * q, -2, 2)
        y = record(p, u, T0)
        return y + SIGMA * rng.standard_normal(y.shape)


class Observer:
    """Knows the waveform it sent and what an honest world would return. Four
    tests on the leftover, thresholds set on honest runs for 1% false alarms overall."""

    def __init__(self, ch, rng, runs=4000):
        self.ch = ch
        self.V = np.linalg.svd(ch.H, full_matrices=False)[2]
        z = rng.standard_normal((runs, len(ch.B)))
        s = self.stats(z, z @ ch.H + SIGMA * rng.standard_normal((runs, ch.H.shape[1])))
        self.cut = np.quantile(s, 1 - 0.01 / s.shape[1], axis=0)

    def stats(self, z, y):
        x = z @ self.ch.H
        r = (y - x) / SIGMA
        band = r @ self.V.T
        k = (r**4).mean(1) / (r**2).mean(1) ** 2 - 3
        kb = (band**4).mean(1) / (band**2).mean(1) ** 2 - 3
        return np.stack([(r**2).sum(1), -(r**2).sum(1), (band**2).sum(1), -(band**2).sum(1),
                         np.abs((r * x).sum(1)) / np.sqrt((x**2).sum(1)), np.abs(k), np.abs(kb)], 1)

    def catches(self, z, y):
        return (self.stats(z, y) > self.cut).any(1)
