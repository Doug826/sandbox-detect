"""Worlds: a massless wave field in 2D (c = 1), in exact and 'cheap' versions.

Every world is described by its dispersion relation omega(kx, ky): the
frequency of a plane wave with wavevector (kx, ky). For a linear field each
plane wave evolves independently, so the dispersion relation is the complete
description of what an inside observer can measure with waves. The full-field
simulators below exist to check that claim, not to be used in sweeps.
"""
import numpy as np


def omega_exact(kx, ky):
    """Unsimulated reference: isotropic, scale-free. omega = |k|."""
    return np.hypot(kx, ky)


def omega_grid(kx, ky, a, dt=0.0):
    """Wave equation on a square grid of spacing a, leapfrog time step dt.

    Spatial part: second-order central differences.
    Time part: leapfrog; dt = 0 means time is treated as continuous.
    """
    big_omega = (2.0 / a) * np.sqrt(np.sin(kx * a / 2) ** 2 + np.sin(ky * a / 2) ** 2)
    if dt == 0.0:
        return big_omega
    return (2.0 / dt) * np.arcsin(np.clip(big_omega * dt / 2, -1, 1))


def omega_timestep_only(kx, ky, dt):
    """Continuous space, leapfrog time step dt (space resolved far below k)."""
    k = np.hypot(kx, ky)
    return (2.0 / dt) * np.arcsin(np.clip(k * dt / 2, -1, 1))


def omega_odd_exact(kx, ky, eps, phi=0.3):
    """Control world: exact physics that is anisotropic but scale-free.

    Speed depends on direction with fourfold symmetry, by the same fraction
    at every wavelength. Odd physics, but no grid behind it.
    """
    k = np.hypot(kx, ky)
    theta = np.arctan2(ky, kx)
    return k * (1.0 + eps * np.cos(4 * (theta - phi)))


def measure_omega_full_field(n, mode, a, dt, steps=200):
    """Run the actual grid simulation and read a mode's frequency off it.

    n x n periodic grid, standing plane wave with integer mode numbers
    (mx, my). Frequency is estimated from the field itself through
    cos(omega dt) = (c[t+1] + c[t-1]) / (2 c[t]), where c is the projection of
    the field on the mode. No dispersion formula is used.
    """
    mx, my = mode
    x = np.arange(n) * a
    X, Y = np.meshgrid(x, x, indexing="ij")
    kx = 2 * np.pi * mx / (n * a)
    ky = 2 * np.pi * my / (n * a)
    shape = np.cos(kx * X + ky * Y)
    u_prev = shape.copy()
    u = shape.copy()
    # first step from rest (second-order accurate start)
    u = u_prev + 0.5 * dt**2 * _laplacian(u_prev, a)
    proj = [np.sum(u_prev * shape), np.sum(u * shape)]
    for _ in range(steps):
        u_next = 2 * u - u_prev + dt**2 * _laplacian(u, a)
        u_prev, u = u, u_next
        proj.append(np.sum(u * shape))
    c = np.array(proj)
    mid = c[1:-1]
    ok = np.abs(mid) > 0.2 * np.abs(c).max()
    cos_wdt = np.median((c[2:][ok] + c[:-2][ok]) / (2 * mid[ok]))
    return np.arccos(np.clip(cos_wdt, -1, 1)) / dt, (kx, ky)


def _laplacian(u, a):
    return (
        np.roll(u, 1, 0) + np.roll(u, -1, 0) + np.roll(u, 1, 1) + np.roll(u, -1, 1) - 4 * u
    ) / a**2


class LazyRing:
    """1D wave on a ring where an unwatched stretch is stored at low detail.

    The fine grid is this world's real physics. The shortcut: inside the
    stretch [lo, hi) the simulator keeps only every `coarsen`-th point,
    evolves those on a coarse grid, and fills the rest by straight-line
    interpolation, unless an observer is watching that stretch.
    coarsen = 1 means no shortcut.
    """

    def __init__(self, n=4096, dt=0.5, lo=1200, hi=2400, coarsen=1):
        self.n, self.dt, self.lo, self.hi, self.coarsen = n, dt, lo, hi, coarsen

    def _omega(self, k):
        return (2 / self.dt) * np.arcsin(np.clip(np.abs(np.sin(k / 2)) * self.dt, -1, 1))

    def _packet(self, k0, width, centre):
        x = np.arange(self.n)
        g = np.exp(-0.5 * ((x - centre) / width) ** 2) * np.exp(1j * k0 * x)
        spec = np.fft.fft(g)
        k = 2 * np.pi * np.fft.fftfreq(self.n)
        w = self._omega(k) * np.sign(k)
        now = np.fft.ifft(spec).real
        before = np.fft.ifft(spec * np.exp(1j * w * self.dt)).real  # right-moving
        return before, now

    def _kept(self):
        idx = np.arange(self.lo, self.hi)
        kept = idx[:: self.coarsen]
        if kept[-1] != idx[-1]:
            kept = np.append(kept, idx[-1])
        return idx, kept

    def _project(self, u):
        idx, kept = self._kept()
        u[idx] = np.interp(idx, kept, u[kept])

    def run(self, k0, watched, width=60.0, start=600, detector=3000, steps=6400):
        """Send a wave packet through the stretch; return the detector trace."""
        u_prev, u = self._packet(k0, width, start)
        trace = np.empty(steps)
        lazy = (not watched) and self.coarsen > 1
        if lazy:
            c = self.coarsen
            _, kept = self._kept()
            inner = kept[(kept - c >= self.lo) & (kept + c < self.hi)]
            self._project(u_prev)
            self._project(u)
        for t in range(steps):
            lap = np.roll(u, 1) + np.roll(u, -1) - 2 * u
            if lazy:
                # kept points evolve with the coarse-grid Laplacian
                lap[inner] = (u[inner - c] + u[inner + c] - 2 * u[inner]) / c**2
            u_next = 2 * u - u_prev + self.dt**2 * lap
            if lazy:
                self._project(u_next)
            u_prev, u = u, u_next
            trace[t] = u[detector]
        return trace


def lazy_phase_shift(k0, coarsen, length, dt=0.5):
    """Predicted extra phase picked up crossing an unwatched stretch.

    A wave of fixed frequency has a slightly different wavenumber on the
    coarse grid. Phase shift = length * (k_coarse - k_fine).
    """
    s = np.sin(k0 / 2) * dt                       # fine grid: sin(w dt/2)
    k_coarse = (2.0 / coarsen) * np.arcsin(np.clip(coarsen * s / dt, -1, 1))
    return length * (k_coarse - k0)
