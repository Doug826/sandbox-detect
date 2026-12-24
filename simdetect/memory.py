"""How much must a world remember about a wave while nobody can see it?

Setting. The 1D ring of worlds.py. The observer sends a random waveform
rightwards. At one instant T0 the whole wave is inside the unwatched stretch.
Suppose what the detectors record later depends on the wave only through what
the simulator has stored, never more than B bits. The simulator may otherwise
be anything: nonlinear, adaptive, with unlimited computing power and any
randomness. It may NOT look the wave up elsewhere: not in the emitter, the
observer's notes, readings taken before T0, or the last sliver of the wave
still outside the stretch (`leak_tv` is the size of that sliver's effect).

Lower limit (`guaranteed_catch`). Score a record y against the wave z that was
sent by i(z; y), the log-likelihood ratio (base 2) between "honest world, this
wave" and "honest world, some random wave", and call "shortcut" if i <= gamma.
For every y the average of 2^i over waves is 1, so a store with 2^B states
passes with probability at most 2^(B - gamma), whatever its design. An honest
world fails with probability P(i <= gamma), found by sampling. Known tools:
the coding/simulation duality behind the reverse Shannon theorem (Bennett et
al. 2002) and "dimension witnesses", which bound a device's memory from its
inputs and outputs.

Upper limit (`Rounder`). An explicit simulator that compresses the wave.
  noise_control=False  detectors stay honest and the rounding error is kept too
                       small to notice: `honest_detector_tv` bounds what any
                       test could gain, and allows for extra detectors.
  noise_control=True   the simulator also makes the detector noise and passes
                       its error off as that noise: `noise_control_kl`. Good for
                       the two detectors it was built for only. A further
                       detector sees the same error again (`second_detector`).
Both bounds hold for any wave. They assume the dither is random, fresh for
each wave and unknown to the observer, and it is not counted as storage.
Bit counts are averages over random waves of the stated loudness.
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


def record(prev, now, t, dets=DETS):
    """Noise-free detector record from a full-field state at time t to T_END."""
    region = w.LazyRegion(LO, L, 1)
    tr, _ = _sim.simulate(prev, now, region, int((T_END - t) / DT), DT, "fine", detectors=dets)
    return np.concatenate([tr[d] for d in dets], axis=1)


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
        """Samples of i(z; y) in the honest world, for random waves."""
        z, n = rng.standard_normal((2, draws, len(self.g)))
        y = self.g * z + n
        return self.bits + (y**2 / (1 + self.g**2) - n**2).sum(1) * 0.5 / np.log(2)

    def score(self, z, record_):
        """i(z; y) for given waves (weights z) and noisy records."""
        U, s_, Vt = np.linalg.svd(self.H, full_matrices=False)
        g, y, x = s_ / SIGMA, record_ @ Vt.T / SIGMA, z @ U
        return self.bits + (y**2 / (1 + g**2) - (y - g * x) ** 2).sum(1) * 0.5 / np.log(2)

    def guaranteed_catch(self, B, draws=400000, seed=0):
        """Best guaranteed (catch rate - false-alarm rate) against any B-bit store."""
        i = np.sort(self.density(draws, np.random.default_rng(seed)))
        gamma = np.arange(0, self.bits + 60, 0.5)
        honest = 1 - np.searchsorted(i, gamma, side="right") / draws
        return np.array([max(0.0, np.max(honest - 2.0 ** np.minimum(b - gamma, 0)) - self.leak_tv) for b in np.atleast_1d(B)])

    def cutoff(self, B, draws=400000, seed=0):
        """The gamma that gives the best guarantee at B bits."""
        i = np.sort(self.density(draws, np.random.default_rng(seed)))
        gamma = np.arange(0, self.bits + 60, 0.5)
        honest = 1 - np.searchsorted(i, gamma, side="right") / draws
        return float(gamma[np.argmax(honest - 2.0 ** np.minimum(B - gamma, 0))])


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
            Rounder._kappa = share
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


def second_detector(rounder, prev, now, honest, rng, gap=400):
    """Compare leftovers at the far detector and one `gap` cells further on, in
    standard deviations (0 on average in an honest world). `honest` True: no cheat."""
    dets = (DETS[1], DETS[1] + gap)
    clean = record(prev, now, T0, dets)
    y = clean
    if not honest:
        x = rounder.rebuild(rounder.store(prev, now, rng))
        if rounder.noise_control:
            x = x + np.sqrt(1 - rounder.f) * rounder._noise(x.shape, rng)
        y = record(*from_modes(x * rounder.unit, prev, now), T0, dets)
    r = (y - clean) / SIGMA + rng.standard_normal(clean.shape)      # fresh full noise at both: favours the cheat
    n = r.shape[1] // 2
    a, b = np.fft.rfft(r[:, :n]), np.fft.rfft(r[:, n:])
    om = 2 * np.pi * np.fft.rfftfreq(n)[1:] / DT
    si = np.sin(om * DT / 2) / DT
    ok = si < 0.95
    k = 2 * np.arcsin(si[ok])
    c = (np.conj(a[:, 1:][:, ok]) * b[:, 1:][:, ok] * np.exp(1j * k * gap)).real.sum(1)
    return c / np.sqrt(ok.sum() / 2) / n


def honest_detector_tv(f, extra=1, waves=1):
    """Most any test could gain (total variation) when the detectors are honest
    and the error has share f of their noise, for any wave sent. The chance ratio
    has E = E exp(<error, error'>); uniform errors are sub-Gaussian, which gives
    prod (1 - f^2 kappa^2)^(-1/2), kappa being the error's weight in each
    direction. `extra`: allow for this many times as many readings
    of each wave. `waves`: this many waves, one at a time, each chosen as you like."""
    if Rounder._shape is None:
        Rounder(f)
    q = (f * extra * Rounder._kappa) ** 2
    return 1.0 if q.max() >= 1 else float(min(1, 0.5 * np.sqrt(np.expm1(min(50.0, -0.5 * waves * np.log1p(-q).sum())))))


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
        if Rounder._shape is None:
            Rounder(f)
        numbers = 4 * (NREG // 2) + 2 + len(Rounder._shape[2])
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
