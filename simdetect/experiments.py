"""Run the first-version experiments and write tables and figures to results/."""
import csv
import functools
import pathlib

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats

from . import observers as ob
from . import worlds as w

OUT = pathlib.Path(__file__).resolve().parent.parent / "results"
ALPHA = 0.01
TRIALS = 400


def _write(name, header, rows):
    OUT.mkdir(exist_ok=True)
    with open(OUT / name, "w", newline="") as f:
        cw = csv.writer(f)
        cw.writerow(header)
        cw.writerows(rows)


def grid_dial():
    """E1: detection power against grid coarseness, for several budgets."""
    xs = np.geomspace(0.02, 1.0, 18)          # x = k_max * a
    budgets = [(200, 1e-3), (2000, 1e-3), (20000, 1e-3), (2000, 1e-4)]
    rows = []
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
    for n_meas, sigma in budgets:
        measured, predicted, lam = [], [], []
        for x in xs:
            fn = functools.partial(w.omega_grid, a=x)   # k_max = 1
            p = ob.power(fn, 1.0, n_meas, sigma, TRIALS, seed=1, alpha=ALPHA)
            pred = ob.predicted_isotropy_power(x, n_meas // 2, sigma, ALPHA)
            measured.append(p["anisotropic"])
            predicted.append(pred)
            lam.append((n_meas // 2) * ob.grid_anisotropy_amplitude(x) ** 2 / (2 * sigma**2))
            rows.append([n_meas, sigma, x, p["anisotropic"], p["scale_dependent"],
                         p["grid_like"], pred])
        label = f"N={n_meas}, noise={sigma:g}"
        line, = ax[0].plot(xs, measured, "o", ms=4, label=label)
        ax[0].plot(xs, predicted, "-", color=line.get_color(), lw=1)
        ax[1].plot(lam, measured, "o", ms=4, color=line.get_color(), label=label)
    ax[0].set_xscale("log")
    ax[0].set_xlabel("grid spacing x shortest wavelength probe  (k_max a)")
    ax[0].set_ylabel("fraction of observers detecting direction pattern")
    ax[0].set_title("Grid dial: points = observers, lines = theory")
    ax[0].legend(fontsize=8)
    ax[1].set_xscale("log")
    ax[1].set_xlim(1e-2, 1e4)
    ax[1].set_xlabel("signal strength  N (k a)^4 / (2 * 96^2 * noise^2)")
    ax[1].set_title("Same points on one axis: curves collapse")
    fig.tight_layout()
    fig.savefig(OUT / "grid_dial.png", dpi=140)
    plt.close(fig)
    _write("grid_dial.csv", ["n_meas", "sigma", "k_max_a", "power_anisotropy",
                             "power_scale", "power_grid_like", "predicted_anisotropy"], rows)
    return rows


def controls():
    """E2: false alarms in worlds with no simulator shortcut."""
    n_meas, sigma = 2000, 1e-3
    cases = {
        "exact continuum": w.omega_exact,
        "odd but exact (fourfold, scale-free, 0.1%)": functools.partial(w.omega_odd_exact, eps=1e-3),
        "grid, k_max a = 0.5": functools.partial(w.omega_grid, a=0.5),
        "time step only, k_max dt = 0.5": functools.partial(w.omega_timestep_only, dt=0.5),
    }
    rows = []
    for name, fn in cases.items():
        p = ob.power(fn, 1.0, n_meas, sigma, 2000, seed=7, alpha=ALPHA)
        rows.append([name, p["anisotropic"], p["scale_dependent"], p["grid_like"]])
    _write("controls.csv", ["world", "flags_direction", "flags_wavelength", "flags_grid_like"], rows)
    return rows


def timestep_dial():
    """E3: a coarse time step changes speed with wavelength but not direction."""
    xs = np.geomspace(0.02, 1.0, 14)          # k_max * dt
    n_meas, sigma = 2000, 1e-3
    rows = []
    for x in xs:
        fn = functools.partial(w.omega_timestep_only, dt=x)
        p = ob.power(fn, 1.0, n_meas, sigma, TRIALS, seed=3, alpha=ALPHA)
        rows.append([x, p["anisotropic"], p["scale_dependent"]])
    _write("timestep_dial.csv", ["k_max_dt", "power_anisotropy", "power_scale"], rows)
    return rows


def lazy_dial():
    """E4: rendering on demand. Does watching a region change what crosses it?

    The observer sends identical wave packets through a stretch of the world,
    sometimes watching the stretch and sometimes not, and compares what
    arrives. In an unsimulated world the two cases must agree.
    """
    coarsens = [1, 2, 3, 4, 6, 8, 12, 16]
    k0s = [0.025, 0.05, 0.1, 0.2, 0.4]
    noise, repeats = 0.5, 20         # per-sample detector noise, trials per case
    length = 1200
    rows = []
    grid = np.zeros((len(k0s), len(coarsens)))
    pred = np.zeros_like(grid)

    def _power(diff2, dof):
        lam = repeats * diff2 / (2 * noise**2)
        crit = stats.chi2.isf(ALPHA, dof)
        return float(stats.ncx2.sf(crit, dof, lam)) if lam > 0 else ALPHA

    for i, k0 in enumerate(k0s):
        base = w.LazyRing(coarsen=1).run(k0, watched=True)
        energy = float(np.sum(base**2))
        for j, c in enumerate(coarsens):
            trace = w.LazyRing(coarsen=c).run(k0, watched=False)
            diff2 = float(np.sum((trace - base) ** 2))
            phi = float(w.lazy_phase_shift(k0, c, length))
            # past half a cycle the packet is simply out of step: treat as fully decorrelated
            diff2_pred = energy * (2 * (1 - np.cos(phi)) if abs(phi) < np.pi else 2.0)
            grid[i, j] = _power(diff2, len(base))
            pred[i, j] = _power(diff2_pred, len(base))
            rows.append([k0, c, 2 * np.pi / k0 / c, phi, diff2, diff2_pred,
                         grid[i, j], pred[i, j]])
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    for i, k0 in enumerate(k0s):
        line, = ax.plot(coarsens, grid[i], "o", ms=5,
                        label=f"wavelength = {2*np.pi/k0:.0f} cells")
        ax.plot(coarsens, pred[i], "-", lw=1, color=line.get_color())
    ax.set_xscale("log", base=2)
    ax.set_xlabel("detail dropped in unwatched region (keep 1 point in c)")
    ax.set_ylabel("chance observer detects that watching matters")
    ax.set_title("Rendering-on-demand dial: points = observers, lines = theory")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "lazy_dial.png", dpi=140)
    plt.close(fig)
    _write("lazy_dial.csv", ["k0", "coarsen", "points_per_wavelength_unwatched",
                             "predicted_phase_shift_rad", "trace_diff_sq",
                             "predicted_trace_diff_sq", "power", "predicted_power"], rows)
    return rows


def cost_to_hide():
    """E5: how fine must the grid be to stay hidden, and what does it cost?"""
    rows = []
    for n_meas in [200, 2000, 20000, 200000]:
        for sigma in [1e-2, 1e-3, 1e-4]:
            a = ob.hidden_spacing(1.0, n_meas // 2, sigma)
            rows.append([n_meas, sigma, a, a**-3])   # 2 space + 1 time dimension
    _write("cost_to_hide.csv", ["n_meas", "sigma", "largest_hidden_k_max_a",
                                "relative_compute_cost"], rows)
    return rows


def main():
    for fn in (grid_dial, controls, timestep_dial, lazy_dial, cost_to_hide):
        rows = fn()
        print(f"== {fn.__name__}")
        for r in rows[:40]:
            print("  ", [round(v, 4) if isinstance(v, float) else v for v in r])


if __name__ == "__main__":
    main()
