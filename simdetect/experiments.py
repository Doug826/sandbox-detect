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


N_RING, DT_RING, LO, D_UP, START, WIDTH = 8192, 0.5, 1600, 1200, 600, 120
NOISE, REPEATS = 0.05, 20        # detector noise per sample (probe peak = 1), repeats per case


def _steps(region):
    d_down = region.hi + 600
    t_down = d_down - START
    t_echo = (LO - START) + 2 * region.L + (LO - D_UP)
    return int((max(t_down, t_echo) + 900) / DT_RING), d_down


def _window(base, frac=1e-3):
    env = np.abs(base)
    return env > frac * env.max()


def _power(diff2, dof, noise=NOISE, repeats=REPEATS):
    """Chance an observer comparing watched and unwatched runs sees a difference."""
    if diff2 <= 0:
        return ALPHA
    lam = repeats * diff2 / (2 * noise**2)
    return float(stats.ncx2.sf(stats.chi2.isf(ALPHA, dof), dof, lam))


def _lazy_case(k0, c, L, amp=1.0):
    region = w.LazyRegion(LO, L, c)
    steps, d_down = _steps(region)
    up, now = w.wave_packet(N_RING, k0, WIDTH, START, DT_RING, amp)
    f, _ = w.simulate(up, now, region, steps, DT_RING, "fine", detectors=(D_UP, d_down))
    z, _ = w.simulate(up, now, region, steps, DT_RING, "lazy", detectors=(D_UP, d_down))
    base_d, base_u = f[d_down][0], f[D_UP][0]
    pred_d, pred_u = w.predict_lazy_traces(base_d, base_u, region, D_UP, DT_RING)
    win_d = _window(base_d)
    # reflection window: the incident packet's window, delayed by the round trip to the region
    shift = int(2 * (LO - D_UP) / DT_RING)
    win_u = np.roll(_window(base_u), shift)
    win_u[:shift] = False
    sim = {"down": float(np.sum(((z[d_down][0] - base_d) ** 2)[win_d])),
           "up": float(np.sum(((z[D_UP][0] - base_u) ** 2)[win_u]))}
    pred = {"down": float(np.sum(((pred_d - base_d) ** 2)[win_d])),
            "up": float(np.sum((pred_u ** 2)[win_u]))}
    return sim, pred, int(win_d.sum()), int(win_u.sum()), float(np.sum(base_d**2))


def lazy_dial():
    """E4: rendering on demand, against the exact transfer-function prediction.

    The observer sends identical packets through a stretch they are not
    watching and through the same stretch while watching, and compares what
    arrives downstream (transmission) and what comes back (reflection).
    """
    coarsens = [1, 2, 3, 4, 6, 8, 12, 16]
    k0s = [0.05, 0.1, 0.2, 0.4]
    L = 1152
    rows, sim_pw, pred_pw = [], np.zeros((len(k0s), len(coarsens))), np.zeros((len(k0s), len(coarsens)))
    for i, k0 in enumerate(k0s):
        for j, c in enumerate(coarsens):
            sim, pred, nd, nu, E = _lazy_case(k0, c, L)
            ps_d, ps_u = _power(sim["down"], nd), _power(sim["up"], nu)
            pp_d, pp_u = _power(pred["down"], nd), _power(pred["up"], nu)
            sim_pw[i, j], pred_pw[i, j] = max(ps_d, ps_u), max(pp_d, pp_u)
            lead = w.lazy_phase_leading(k0, c, L)
            rows.append([k0, c, 2 * np.pi / k0 / c, sim["down"] / E, pred["down"] / E,
                         lead**2, sim["up"] / E, pred["up"] / E, ps_d, ps_u, sim_pw[i, j], pred_pw[i, j]])
    # threshold: error energy (as a fraction of the probe's) that half of observers would catch
    _, _, nd, nu, E = _lazy_case(k0s[0], 1, L)
    from scipy.optimize import brentq
    thr_d = brentq(lambda x: _power(x * E, nd) - 0.5, 1e-12, 10) 
    thr_u = brentq(lambda x: _power(x * E, nu) - 0.5, 1e-12, 10)
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
    for i, k0 in enumerate(k0s):
        sub = rows[i * len(coarsens) + 1:(i + 1) * len(coarsens)]
        cs = [r[1] for r in sub]
        lab = f"wavelength {2*np.pi/k0:.0f} cells"
        line, = ax[0].plot(cs, [r[3] for r in sub], "o", ms=5, label=lab)
        ax[0].plot(cs, [r[4] for r in sub], "-", lw=1, color=line.get_color())
        ax[1].plot(cs, [r[6] for r in sub], "o", ms=5, color=line.get_color())
        ax[1].plot(cs, [r[7] for r in sub], "-", lw=1, color=line.get_color())
    ax[0].axhline(thr_d, color="grey", ls=":", lw=1)
    ax[1].axhline(thr_u, color="grey", ls=":", lw=1)
    ax[0].text(2.05, thr_d * 1.6, "half of observers catch it", fontsize=8, color="grey")
    for a_, t_ in zip(ax, ["Wave that crossed the stretch", "Echo off the stretch"]):
        a_.set_xscale("log", base=2)
        a_.set_yscale("log")
        a_.set_xlabel("detail dropped in unwatched stretch (keep 1 point in c)")
        a_.set_title(t_ + ": points = simulation, lines = exact theory", fontsize=10)
    ax[0].set_ylabel("difference energy / probe energy (watched vs unwatched)")
    ax[0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "lazy_dial.png", dpi=140)
    plt.close(fig)
    _write("lazy_dial.csv", ["k0", "coarsen", "points_per_wavelength_unwatched",
                             "down_diff_over_E_sim", "down_diff_over_E_exact",
                             "down_diff_over_E_leading_order", "reflection_over_E_sim",
                             "reflection_over_E_exact", "power_transmission",
                             "power_reflection", "power_best_sim", "power_best_exact"], rows)
    return rows


def lazy_length():
    """E5: errors build up with the distance travelled through unwatched space."""
    k0, c = 0.1, 2
    rows = []
    for L in [144, 288, 576, 1152, 2304]:
        sim, pred, nd, _, E = _lazy_case(k0, c, L)
        rows.append([L, sim["down"] / E, pred["down"] / E, w.lazy_phase_leading(k0, c, L) ** 2,
                     _power(sim["down"], nd)])
    _write("lazy_length.csv", ["unwatched_length", "down_diff_over_E_sim",
                               "down_diff_over_E_exact", "leading_order_phase_sq", "power"], rows)
    return rows


def hide_round():
    """E6: the simulator tries to hide rendering on demand.

    Policy: keep the stretch coarse only while nothing within 200 cells of it
    is above amplitude theta. The observer answers with probes of any
    amplitude and picks the one that detects best. Background waves fill the
    world at a set rms; they trigger refinement and add noise at detectors.
    Saving = fraction of the stretch's compute the simulator skipped.
    """
    c, L, k0 = 4, 1152, 0.1
    region = w.LazyRegion(LO, L, c)
    steps, d_down = _steps(region)
    thetas = [0.003, 0.01, 0.03, 0.1, 0.3, 1.0, 3.0]
    amps = [0.003, 0.01, 0.03, 0.1, 0.3, 1.0]
    backgrounds = [0.0, 0.003, 0.03, 0.3]
    full_saving = region.updates_saved_per_step() / (L + 1)
    rows = []
    for bg in backgrounds:
        bp, bn = w.background_field(N_RING, bg, DT_RING, seed=4)
        # every (theta, amp) pair as one batch; plus background-only rows
        cases = [(th, A) for th in thetas for A in amps]
        P, Nn, Q, Mm = [], [], [], []
        for th, A in cases:
            up, now = w.wave_packet(N_RING, k0, WIDTH, START, DT_RING, A)
            P.append(up + bp); Nn.append(now + bn)
        for th in thetas:
            Q.append(bp); Mm.append(bn)
        tr_a, frac_a = [], []
        # adaptive policy differs per theta: run one batch per theta
        res = {}
        for th in thetas:
            sel = [i for i, (t2, _) in enumerate(cases) if t2 == th]
            rows_p = np.array([P[i] for i in sel] + [bp])
            rows_n = np.array([Nn[i] for i in sel] + [bn])
            tr, fr = w.simulate(rows_p, rows_n, region, steps, DT_RING, "adaptive",
                                theta=th, detectors=(d_down,))
            res[th] = (tr[d_down], fr, sel)
        fine_rows_p = np.array([w.wave_packet(N_RING, k0, WIDTH, START, DT_RING, A)[0] for A in amps])
        fine_rows_n = np.array([w.wave_packet(N_RING, k0, WIDTH, START, DT_RING, A)[1] for A in amps])
        trf, _ = w.simulate(fine_rows_p, fine_rows_n, region, steps, DT_RING, "fine", detectors=(d_down,))
        probe_fine = trf[d_down]
        noise = np.hypot(NOISE, bg)
        for th in thetas:
            tr, fr, sel = res[th]
            bg_only = tr[-1]
            best = 0.0
            for r_i, i in enumerate(sel):
                A = cases[i][1]
                a_i = amps.index(A)
                probe_seen = tr[r_i] - bg_only      # observer averages the background away
                win = _window(probe_fine[a_i])
                diff2 = float(np.sum(((probe_seen - probe_fine[a_i]) ** 2)[win]))
                best = max(best, _power(diff2, int(win.sum()), noise=noise))
            saving = float(fr[-1]) * full_saving   # quiet-world saving (background only)
            rows.append([bg, th, saving, best])
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2), sharex=True)
    for bg in backgrounds:
        sub = [r for r in rows if r[0] == bg]
        lbl = f"background rms {bg:g}"
        ax[0].plot([r[1] for r in sub], [r[2] for r in sub], "o-", ms=4, label=lbl)
        ax[1].plot([r[1] for r in sub], [r[3] for r in sub], "o-", ms=4, label=lbl)
    for a_ in ax:
        a_.set_xscale("log")
        a_.set_xlabel("simulator's refine threshold (probe peak = 1, detector noise = 0.05)")
    ax[0].set_ylabel("fraction of the stretch's compute skipped")
    ax[0].set_title("What the simulator saves")
    ax[1].set_ylabel("best observer's detection chance")
    ax[1].set_title("Whether it gets caught")
    ax[1].axhline(0.05, color="grey", lw=0.8, ls=":")
    ax[0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "hide_round.png", dpi=140)
    plt.close(fig)
    _write("hide_round.csv", ["background_rms", "theta", "compute_saved_fraction",
                              "best_detection_power"], rows)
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
    for fn in (grid_dial, controls, timestep_dial, lazy_dial, lazy_length, hide_round, cost_to_hide):
        rows = fn()
        print(f"== {fn.__name__}")
        for r in rows[:40]:
            print("  ", [round(v, 4) if isinstance(v, float) else v for v in r])


if __name__ == "__main__":
    main()
