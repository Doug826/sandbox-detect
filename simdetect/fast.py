"""C version of worlds.simulate (one row at a time, same results)."""
import ctypes
import pathlib
import subprocess

import numpy as np

_HERE = pathlib.Path(__file__).resolve().parent
_SO = _HERE / "_ring.so"
_SRC = _HERE.parent / "csrc" / "ring.c"


def _load():
    if not _SO.exists() or _SO.stat().st_mtime < _SRC.stat().st_mtime:
        subprocess.check_call(["gcc", "-O3", "-march=native", "-shared", "-fPIC",
                               "-o", str(_SO), str(_SRC), "-lm"])
    lib = ctypes.CDLL(str(_SO))
    D = np.ctypeslib.ndpointer(np.float64, flags="C_CONTIGUOUS")
    I = np.ctypeslib.ndpointer(np.int32, flags="C_CONTIGUOUS")
    lib.ring_sim.argtypes = [D, D, ctypes.c_int, ctypes.c_int, ctypes.c_double,
                             ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
                             ctypes.c_double, ctypes.c_int, ctypes.c_double, I,
                             ctypes.c_int, D, ctypes.POINTER(ctypes.c_double)]
    return lib


_lib = _load()
_POL = {"fine": 0, "lazy": 1, "adaptive": 2, "incoming": 3}


def simulate(u_prev, u, region, steps, dt, policy="fine", theta=None, buffer=200,
             detectors=()):
    u_prev = np.atleast_2d(np.array(u_prev, float))
    u = np.atleast_2d(np.array(u, float))
    rows, n = u.shape
    dets = np.array(detectors, np.int32)
    traces = {d: np.empty((rows, steps)) for d in detectors}
    frac = np.empty(rows)
    for r in range(rows):
        a, b = np.ascontiguousarray(u_prev[r]), np.ascontiguousarray(u[r])
        out = np.empty(len(dets) * steps)
        cf = ctypes.c_double()
        _lib.ring_sim(a, b, n, steps, dt, region.lo, region.hi, region.c, _POL[policy],
                      float(theta if theta is not None else 0.0), buffer,
                      region.edge_scale, dets, len(dets), out, ctypes.byref(cf))
        for i, d in enumerate(detectors):
            traces[d][r] = out[i * steps:(i + 1) * steps]
        frac[r] = cf.value
    return traces, frac
