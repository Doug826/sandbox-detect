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
                             ctypes.c_double, ctypes.c_int, ctypes.c_double, D, ctypes.c_int, I,
                             ctypes.c_int, D, ctypes.POINTER(ctypes.c_double),
                             ctypes.c_void_p, ctypes.c_void_p]
    return lib


_lib = _load()
_POL = {"fine": 0, "lazy": 1, "adaptive": 2, "incoming": 3, "scheduled": 4}


def simulate(u_prev, u, region, steps, dt, policy="fine", theta=None, buffer=200,
             detectors=(), schedule=None, return_schedule=False):
    """C version of worlds.simulate.

    policy "scheduled" replays a recorded coarse/fine history (schedule:
    rows x steps of 0/1, or one row shared by all). return_schedule=True also
    returns the history each row actually followed.
    """
    u_prev = np.atleast_2d(np.array(u_prev, float))
    u = np.atleast_2d(np.array(u, float))
    rows, n = u.shape
    if not (len(region.coef) * region.c <= region.lo and region.hi + len(region.coef) * region.c <= n and region.hi - region.lo + 2 * buffer < n):
        raise ValueError("region and buffers must fit inside the ring")
    if any(not (0 <= d < n) for d in detectors):
        raise ValueError("detector outside the ring")
    if policy == "scheduled":
        sched = np.atleast_2d(np.asarray(schedule, np.int8))
        if sched.shape[1] != steps:
            raise ValueError("schedule length must equal steps")
    dets = np.array(detectors, np.int32)
    traces = {d: np.empty((rows, steps)) for d in detectors}
    frac = np.empty(rows)
    sched_rec = np.zeros((rows, steps), np.int8) if return_schedule else None
    for r in range(rows):
        a, b = np.ascontiguousarray(u_prev[r]), np.ascontiguousarray(u[r])
        out = np.empty(len(dets) * steps)
        cf = ctypes.c_double()
        s_in = None
        if policy == "scheduled":
            s_in = np.ascontiguousarray(sched[r if sched.shape[0] > 1 else 0])
        s_out = sched_rec[r] if return_schedule else None
        _lib.ring_sim(a, b, n, steps, dt, region.lo, region.hi, region.c, _POL[policy],
                      float(theta if theta is not None else 0.0), buffer,
                      region.edge_scale, np.ascontiguousarray(region.coef, float), len(region.coef), dets, len(dets), out, ctypes.byref(cf),
                      s_in.ctypes.data if s_in is not None else None,
                      s_out.ctypes.data if s_out is not None else None)
        for i, d in enumerate(detectors):
            traces[d][r] = out[i * steps:(i + 1) * steps]
        frac[r] = cf.value
    if return_schedule:
        return traces, frac, sched_rec
    return traces, frac
