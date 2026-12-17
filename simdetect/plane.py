"""2D world with a low-detail slab (x in [lo, lo+L], all y)."""
import ctypes
import pathlib
import subprocess

import numpy as np

from .worlds import LazyRegion

_HERE = pathlib.Path(__file__).resolve().parent
_SO = _HERE / "_plane.so"
_SRC = _HERE.parent / "csrc" / "plane.c"


def _load():
    if not _SO.exists() or _SO.stat().st_mtime < _SRC.stat().st_mtime:
        subprocess.check_call(["gcc", "-O3", "-march=native", "-shared", "-fPIC",
                               "-o", str(_SO), str(_SRC)])
    lib = ctypes.CDLL(str(_SO))
    D = np.ctypeslib.ndpointer(np.float64, flags="C_CONTIGUOUS")
    lib.plane_sim.argtypes = [D, D, ctypes.c_int, ctypes.c_int, ctypes.c_double,
                              ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_double,
                              ctypes.c_double, ctypes.c_double, ctypes.c_int,
                              ctypes.c_int, ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p]
    return lib


_lib = _load()


class Slab:
    """Coefficients come from the 1D LazyRegion with the same c, edges, scheme."""

    def __init__(self, lo, L, c, edges="patched", scheme="second"):
        r = LazyRegion(lo, L, c, edges, scheme)
        self.lo, self.L, self.c = lo, L, c
        self.a1, self.a2, self.edge_scale = r.a1, r.a2, r.edge_scale
        self.edges, self.scheme = edges, scheme


def run(u_prev, u, slab, steps, dt, lazy=True, record=None):
    """Return (u_prev, u) after `steps` steps. Inputs are not modified.

    record=(x_down, x_up) also returns the field on those two columns after
    every step, as two (steps x n) arrays.
    """
    n = u.shape[0]
    if u.shape != (n, n) or n % slab.c or slab.lo < 2 * slab.c or slab.lo + slab.L + 2 * slab.c >= n:
        raise ValueError("grid must be square, n a multiple of c, slab inside with margin")
    a = np.ascontiguousarray(u_prev, float).copy()
    b = np.ascontiguousarray(u, float).copy()
    if record is None:
        _lib.plane_sim(a, b, n, steps, dt, slab.lo, slab.L, slab.c, slab.a1, slab.a2,
                       slab.edge_scale, int(lazy), 0, 0, None, None)
        return a, b
    rd = np.zeros((steps, n)); ru = np.zeros((steps, n))
    _lib.plane_sim(a, b, n, steps, dt, slab.lo, slab.L, slab.c, slab.a1, slab.a2,
                   slab.edge_scale, int(lazy), int(record[0]), int(record[1]),
                   rd.ctypes.data, ru.ctypes.data)
    return a, b, rd, ru


def run_numpy(u_prev, u, slab, steps, dt, lazy=True):
    """Slow reference implementation, for tests."""
    n = u.shape[0]
    c, lo, L = slab.c, slab.lo, slab.L
    up, uc = u_prev.astype(float).copy(), u.astype(float).copy()
    xs = np.arange(lo, lo + L + 1, c)
    ys = np.arange(0, n, c)

    def project(v):
        for x in xs:                                   # along y, periodic
            col = v[x, ys]
            yy = np.arange(n)
            v[x, :] = np.interp(yy, np.r_[ys, n], np.r_[col, col[0]])
        for y in range(n):
            v[lo:lo + L + 1, y] = np.interp(np.arange(lo, lo + L + 1), xs, v[xs, y])

    if lazy and c > 1:
        project(uc); project(up)
    for _ in range(steps):
        lap = (np.roll(uc, 1, 0) + np.roll(uc, -1, 0) + np.roll(uc, 1, 1) + np.roll(uc, -1, 1) - 4 * uc)
        un = 2 * uc - up + dt**2 * lap
        if lazy and c > 1:
            X, Y = np.meshgrid(xs, ys, indexing="ij")
            ui = uc[X, Y]
            ly = slab.a1 * (uc[X, (Y - c) % n] + uc[X, (Y + c) % n] - 2 * ui)
            ly += slab.a2 * (uc[X, (Y - 2 * c) % n] + uc[X, (Y + 2 * c) % n] - 2 * ui)
            lx = slab.a1 * (uc[X - c, Y] + uc[X + c, Y] - 2 * ui)
            lx += slab.a2 * (uc[X - 2 * c, Y] + uc[X + 2 * c, Y] - 2 * ui)
            face = (X == lo) | (X == lo + L)
            lx_f = slab.edge_scale * (uc[X - 1, Y] + uc[X + 1, Y] - 2 * ui)
            lx = np.where(face, lx_f, lx)
            un[X, Y] = 2 * ui - up[X, Y] + dt**2 * (lx + ly)
            project(un)
        up, uc = uc, un
    return up, uc


def beam(n, k0, theta, centre, sig_par, sig_perp, dt, amp=1.0):
    """Gaussian beam moving in direction theta (radians from +x): (u_prev, u)."""
    x = np.arange(n)
    X, Y = np.meshgrid(x, x, indexing="ij")
    d = np.array([np.cos(theta), np.sin(theta)])
    dx, dy = X - centre[0], Y - centre[1]
    s_par = dx * d[0] + dy * d[1]
    s_perp = -dx * d[1] + dy * d[0]
    g = amp * np.exp(-0.5 * (s_par / sig_par) ** 2 - 0.5 * (s_perp / sig_perp) ** 2) \
        * np.exp(1j * k0 * (X * d[0] + Y * d[1]))
    spec = np.fft.fft2(g)
    kk = 2 * np.pi * np.fft.fftfreq(n)
    KX, KY = np.meshgrid(kk, kk, indexing="ij")
    spec[KX * d[0] + KY * d[1] <= 0] = 0
    lam = 4 * np.sin(KX / 2) ** 2 + 4 * np.sin(KY / 2) ** 2
    om = (2 / dt) * np.arcsin(np.clip(dt * np.sqrt(lam) / 2, -1, 1))
    now = np.fft.ifft2(spec).real
    before = np.fft.ifft2(spec * np.exp(1j * om * dt)).real
    return before, now


# ---- ray theory -------------------------------------------------------------

def _lam_fine(kx, ky):
    return 4 * np.sin(kx / 2) ** 2 + 4 * np.sin(ky / 2) ** 2


def _lam_coarse(qx, qy, slab):
    c, a1, a2 = slab.c, slab.a1, slab.a2
    f = lambda q: 4 * (a1 * np.sin(q * c / 2) ** 2 + a2 * np.sin(q * c) ** 2)
    return f(qx) + f(qy)


def _omega(lam, dt):
    return (2 / dt) * np.arcsin(np.clip(dt * np.sqrt(lam) / 2, -1, 1))


def _grad(fn, a, b, h=1e-6):
    return np.array([(fn(a + h, b) - fn(a - h, b)) / (2 * h), (fn(a, b + h) - fn(a, b - h)) / (2 * h)])


def predict_shift(k0, theta, slab, dt):
    """Ray prediction of how far the beam that crossed the slab sits from the
    full-detail beam, once both are past it: (along, across) the direction of
    travel, in cells. Positive along = ahead; positive across = to the left.

    The wavenumber along the slab face is conserved (q_y = k_y); q_x comes from
    matching frequencies; inside, the beam moves at the coarse group velocity.
    Linear edges add the 1D edge offset, (c-1)/2 cells ahead in x.
    """
    from scipy.optimize import brentq
    kx, ky = k0 * np.cos(theta), k0 * np.sin(theta)
    lam = _lam_fine(kx, ky)
    g = lambda qx: _lam_coarse(qx, ky, slab) - lam
    qx = brentq(g, 1e-9, np.pi / slab.c)
    vf = _grad(lambda a, b: _omega(_lam_fine(a, b), dt), kx, ky)
    vc = _grad(lambda a, b: _omega(_lam_coarse(a, b, slab), dt), qx, ky)
    tc = slab.L / vc[0]
    delta = np.array([slab.L - vf[0] * tc, (vc[1] - vf[1]) * tc])
    if slab.edges == "linear":
        delta[0] += (slab.c - 1) / 2
    d = vf / np.linalg.norm(vf)
    nrm = np.array([-d[1], d[0]])
    return float(delta @ d), float(delta @ nrm)


def beam_centroid(u_prev, u, x_min):
    """Energy-weighted centre of the field beyond x_min (circular in y)."""
    n = u.shape[0]
    e = u[x_min:] ** 2 + u_prev[x_min:] ** 2
    xs = np.arange(x_min, n)
    cx = float((e.sum(1) * xs).sum() / e.sum())
    ang = 2 * np.pi * np.arange(n) / n
    ey = e.sum(0)
    cy = float(np.angle((ey * np.exp(1j * ang)).sum()) * n / (2 * np.pi)) % n
    return cx, cy
