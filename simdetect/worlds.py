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


# ---------------------------------------------------------------------------
# Rendering on demand: a 1D ring where an unwatched stretch is kept coarse.
# ---------------------------------------------------------------------------

class LazyRegion:
    """Geometry of the unwatched stretch: points lo .. lo+L, keep 1 in c.

    L must be a multiple of c so the kept points land on both ends.
    """

    def __init__(self, lo, L, c, edges="linear"):
        if edges not in ("linear", "patched"):
            raise ValueError(edges)
        self.edges = edges
        # linear: the edge point's stencil uses one interpolated neighbour, which
        # over-weights the second derivative by (1 + c) / 2.
        # patched: proper uneven-spacing second difference, scale 2 / (1 + c).
        self.edge_scale = 1.0 if edges == "linear" else 2.0 / (1 + c)
        if L % c:
            raise ValueError("L must be a multiple of c")
        self.lo, self.L, self.c = lo, L, c
        self.hi = lo + L + 1                       # region is [lo, hi)
        self.kept = np.arange(lo, self.hi, c)
        self.inner = self.kept[1:-1]
        idx = np.arange(lo, self.hi)
        left = np.minimum((idx - lo) // c, len(self.kept) - 2)
        self.idx = idx
        self.left = self.kept[left]
        self.right = self.kept[left + 1]
        self.wgt = (idx - self.left) / c

    def project(self, u, rows=None):
        """Overwrite non-kept points by straight-line interpolation (in place)."""
        if self.c == 1:
            return
        if rows is None:
            u[..., self.idx] = (1 - self.wgt) * u[..., self.left] + self.wgt * u[..., self.right]
        elif rows.any():
            sub = u[rows]
            sub[:, self.idx] = (1 - self.wgt) * sub[:, self.left] + self.wgt * sub[:, self.right]
            u[rows] = sub

    def updates_saved_per_step(self):
        return (self.L + 1) - len(self.kept)


def wave_packet(n, k0, width, centre, dt, amp=1.0, direction=+1):
    """Right- (or left-) moving packet on the fine ring: returns (u_prev, u)."""
    x = np.arange(n)
    env = amp * np.exp(-0.5 * ((x - centre) / width) ** 2)
    spec = np.fft.fft(env * np.exp(1j * k0 * x))
    k = 2 * np.pi * np.fft.fftfreq(n)
    spec[k <= 0] = 0                               # one direction only
    om = (2 / dt) * np.arcsin(np.clip(np.abs(np.sin(k / 2)) * dt, -1, 1))
    now = np.fft.ifft(spec).real
    before = np.fft.ifft(spec * np.exp(1j * direction * om * dt)).real
    return before, now                             # peak of |u| is amp


def background_field(n, rms, dt, seed, kmin=0.03, kmax=0.4):
    """Random waves moving both ways, band-limited, with the given rms."""
    rng = np.random.default_rng(seed)
    k = 2 * np.pi * np.fft.fftfreq(n)
    band = (k > kmin) & (k < kmax)
    om = (2 / dt) * np.arcsin(np.clip(np.abs(np.sin(k / 2)) * dt, -1, 1))
    prev = np.zeros(n)
    now = np.zeros(n)
    for direction in (+1, -1):
        spec = np.zeros(n, complex)
        spec[band] = rng.standard_normal(band.sum()) + 1j * rng.standard_normal(band.sum())
        now += np.fft.ifft(spec).real
        prev += np.fft.ifft(spec * np.exp(1j * direction * om * dt)).real
    scale = rms / now.std() if rms > 0 else 0.0
    return prev * scale, now * scale


def simulate(u_prev, u, region, steps, dt, policy="fine", theta=None,
             buffer=200, detectors=()):
    """Leapfrog wave equation on the ring, batched over rows.

    policy:
      "fine"     - no shortcut (also what a watched region gets)
      "lazy"     - region always kept coarse
      "adaptive" - region coarse only while everything within `buffer` cells
                   of it stays below amplitude theta
      "incoming" - refine only when a wave above theta is arriving in the
                   buffers; go coarse again once buffers and region are quiet
    Returns traces at each detector (rows x steps) and the fraction of steps
    each row spent coarse.
    """
    u_prev = np.atleast_2d(np.array(u_prev, float))
    u = np.atleast_2d(np.array(u, float))
    rows_n = u.shape[0]
    traces = {d: np.empty((rows_n, steps)) for d in detectors}
    coarse_steps = np.zeros(rows_n)
    n_ring = u.shape[1]
    zone = np.arange(region.lo - buffer, region.hi + buffer) % n_ring
    buf = np.r_[np.arange(region.lo - buffer, region.lo), np.arange(region.hi, region.hi + buffer)] % n_ring
    c, inner = region.c, region.inner
    was_coarse = np.zeros(rows_n, bool)
    for t in range(steps):
        if policy == "fine" or c == 1:
            coarse = np.zeros(rows_n, bool)
        elif policy == "lazy":
            coarse = np.ones(rows_n, bool)
        elif policy == "adaptive":
            coarse = np.abs(u[:, zone]).max(axis=1) <= theta
        else:
            mb = np.abs(u[:, buf]).max(axis=1)
            mr = np.abs(u[:, region.lo:region.hi]).max(axis=1)
            coarse = np.where(was_coarse, mb <= theta, (mb <= theta) & (mr <= theta))
        newly = coarse & ~was_coarse
        if newly.any():                            # drop detail on switching to coarse
            region.project(u, newly)
            region.project(u_prev, newly)
        lap = np.roll(u, 1, 1) + np.roll(u, -1, 1) - 2 * u
        if coarse.any():
            cu = u[coarse]
            lc = lap[coarse]
            lc[:, inner] = (cu[:, inner - c] + cu[:, inner + c] - 2 * cu[:, inner]) / c**2
            if region.edge_scale != 1.0:
                for e_ in (region.lo, region.hi - 1):
                    lc[:, e_] *= region.edge_scale
            lap[coarse] = lc
        u_next = 2 * u - u_prev + dt**2 * lap
        region.project(u_next, coarse)
        u_prev, u = u, u_next
        coarse_steps += coarse
        was_coarse = coarse
        for d in detectors:
            traces[d][:, t] = u[:, d]
    return traces, coarse_steps / steps


def lazy_transfer(omega, region, dt):
    """Exact transmission T and reflection R of the coarse stretch at frequency omega.

    Derived from the update rule itself: fine chain outside, coarse chain on
    the kept points, and the two edge points whose Laplacian mixes one real
    neighbour with one interpolated neighbour. Phases are referenced to lo:
    left of the region U = exp(ik(j-lo)) + R exp(-ik(j-lo)), right of it
    U = T exp(ik(j-lo)). In the unshortcut world T = 1 and R = 0.
    """
    c, L = region.c, region.L
    lam = (4 / dt**2) * np.sin(omega * dt / 2) ** 2
    k = 2 * np.arcsin(np.sqrt(lam) / 2)
    q = (2 / c) * np.arcsin(np.complex128(c * np.sqrt(lam) / 2))
    if q.imag < 0:
        q = -q
    e = np.exp
    # unknowns: R, A, B, T ; interior U(x) = A e^{iqx} + B e^{-iq(x-L)}, x = j - lo
    M = np.zeros((4, 4), complex)
    rhs = np.zeros(4, complex)
    # continuity at lo: 1 + R = A + B e^{iqL}
    M[0] = [1, -1, -e(1j * q * L), 0]; rhs[0] = -1
    # continuity at hi-1: A e^{iqL} + B = T e^{ikL}
    M[1] = [0, e(1j * q * L), 1, -e(1j * k * L)]
    # update rule at lo: s [U[lo-1] - U[lo] + (U[lo+c] - U[lo])/c] + lam U[lo] = 0
    sc = region.edge_scale
    a0 = sc * (-1 - 1 / c) + lam
    M[2] = [sc * e(1j * k) + a0, sc * e(1j * q * c) / c, sc * e(-1j * q * (c - L)) / c, 0]
    rhs[2] = -(sc * e(-1j * k) + a0)
    # update rule at hi-1: s [U[h+1] - U[h] + (U[h-c] - U[h])/c] + lam U[h] = 0
    M[3] = [0, sc * e(1j * q * (L - c)) / c, sc * e(1j * q * c) / c,
            sc * e(1j * k * (L + 1)) + a0 * e(1j * k * L)]
    R, A, B, T = np.linalg.solve(M, rhs)
    return T, R


def predict_lazy_traces(base_down, base_up, region, d_up, dt):
    """Apply T and R to watched-run detector traces (no time stepping)."""
    nt = base_down.shape[-1]
    om = -2 * np.pi * np.fft.fftfreq(nt, d=dt)     # physical omega of each bin
    Fd = np.fft.fft(base_down)
    Fu = np.fft.fft(base_up)
    Hd = np.ones(nt, complex)
    Hu = np.zeros(nt, complex)
    om_max = (2 / dt) * np.arcsin(min(1.0, dt))    # fine-grid cut-off
    for i, w in enumerate(om):
        if w == 0 or abs(w) >= om_max:
            continue
        T, R = lazy_transfer(abs(w), region, dt)
        k = 2 * np.arcsin(np.sqrt((4 / dt**2) * np.sin(abs(w) * dt / 2) ** 2) / 2)
        Hr = R * np.exp(-2j * k * (d_up - region.lo))
        Hd[i] = T if w > 0 else np.conj(T)
        Hu[i] = Hr if w > 0 else np.conj(Hr)
    return np.fft.ifft(Fd * Hd).real, np.fft.ifft(Fu * Hu).real


def lazy_phase_leading(k, c, L, edges="linear"):
    """Leading-order delay phase of a long wave crossing the coarse stretch.

    Two terms:
      bulk  L k^3 (c^2 - 1) / 24  - the coarse chain is slower, and this
                                     builds up with distance travelled
      edge  -k (c - 1) / 2        - a fixed early arrival of (c-1)/2 cells from
                                     the two edges, the same at any length
    The bulk term is a series expansion. The edge term was identified from
    the exact solver (lazy_transfer) and checked against it, not derived.
    With patched edges the edge term vanishes (also checked, not derived).
    """
    bulk = L * k**3 * (c**2 - 1) / 24
    return bulk if edges == "patched" else bulk - k * (c - 1) / 2
