"""Run the first-version experiments and write tables and figures to results/."""
import csv
import functools
import pathlib

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats

from . import fast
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


def _lazy_case(k0, c, L, amp=1.0, edges="linear"):
    region = w.LazyRegion(LO, L, c, edges)
    steps, d_down = _steps(region)
    up, now = w.wave_packet(N_RING, k0, WIDTH, START, DT_RING, amp)
    f, _ = fast.simulate(up, now, region, steps, DT_RING, "fine", detectors=(D_UP, d_down))
    z, _ = fast.simulate(up, now, region, steps, DT_RING, "lazy", detectors=(D_UP, d_down))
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


HIDE_C, HIDE_L = 4, 1152
HIDE_K = [0.05, 0.1, 0.2]
HIDE_THETAS = np.geomspace(0.002, 3.0, 14)
HIDE_BGS = [0.0, 0.001, 0.003, 0.01, 0.03, 0.1, 0.3]
HIDE_SEEDS = [11, 12, 13]
HIDE_PROBE_FRACS = [0.3, 0.6, 0.9]      # observer's probes, as fractions of the threshold


def _hide_windows(region, steps, d_down):
    """Unit-amplitude fine traces and the observer's two windows, per wavelength."""
    out = {}
    for k0 in HIDE_K:
        up, now = w.wave_packet(N_RING, k0, WIDTH, START, DT_RING, 1.0)
        f, _ = fast.simulate(up, now, region, steps, DT_RING, "fine", detectors=(D_UP, d_down))
        bd, bu = f[d_down][0], f[D_UP][0]
        win_d = _window(bd)
        shift = int(2 * (LO - D_UP) / DT_RING)
        win_u = np.roll(_window(bu), shift)
        win_u[:shift] = False
        out[k0] = (bd, bu, win_d, win_u)
    return out


HIDE_VARIANTS = [("adaptive", "linear"), ("adaptive", "patched"),
                 ("incoming", "linear"), ("incoming", "patched")]


def _hide_task(args):
    policy, edges, bg, seed = args
    region = w.LazyRegion(LO, HIDE_L, HIDE_C, edges)
    steps, d_down = _steps(region)
    unit = _hide_windows(region, steps, d_down)
    bp, bn = w.background_field(N_RING, bg, DT_RING, seed=seed)
    noise = np.hypot(NOISE, bg)
    res = []
    for th in HIDE_THETAS:
        rows_p, rows_n, meta = [bp], [bn], [None]
        for k0 in HIDE_K:
            up, now = w.wave_packet(N_RING, k0, WIDTH, START, DT_RING, 1.0)
            for fr in HIDE_PROBE_FRACS + [None]:
                A = 1.0 if fr is None else fr * th
                rows_p.append(bp + A * up); rows_n.append(bn + A * now); meta.append((k0, A))
        tr, cf = fast.simulate(np.array(rows_p), np.array(rows_n), region, steps, DT_RING,
                               policy, theta=th, detectors=(D_UP, d_down))
        bgd, bgu = tr[d_down][0], tr[D_UP][0]
        best = ALPHA
        for r in range(1, len(meta)):
            k0, A = meta[r]
            bd, bu, wd, wu = unit[k0]
            ed = ((tr[d_down][r] - bgd) - A * bd)[wd]
            eu = ((tr[D_UP][r] - bgu) - A * bu)[wu]
            diff2 = float(np.sum(ed**2) + np.sum(eu**2))
            best = max(best, _power(diff2, int(wd.sum() + wu.sum()), noise=noise))
        saving = float(cf[0]) * region.updates_saved_per_step() / (region.L + 1)
        # background peak seen by the trigger, from the background-only run
        res.append((policy, edges, bg, seed, float(th), saving, best))
    return res


def _hide_theory(edges, bgs):
    """Predicted largest hidden threshold for each background level.

    A probe just under the threshold is coarse-rendered, so its error energy
    is theta^2 times the unit-probe error from the exact transfer function.
    Hidden while the best such probe is caught less than half the time.
    """
    from scipy.optimize import brentq
    region = w.LazyRegion(LO, HIDE_L, HIDE_C, edges)
    steps, d_down = _steps(region)
    unit = _hide_windows(region, steps, d_down)
    errs = []
    for k0, (bd, bu, wd, wu) in unit.items():
        pd, pu = w.predict_lazy_traces(bd, bu, region, D_UP, DT_RING)
        errs.append((float(np.sum(((pd - bd) ** 2)[wd]) + np.sum((pu ** 2)[wu])),
                     int(wd.sum() + wu.sum())))
    out = []
    for bg in bgs:
        noise = np.hypot(NOISE, bg)
        th_star = min(np.sqrt(brentq(lambda x: _power(x * e, dof, noise=noise) - 0.5, 1e-14, 1e6))
                      for e, dof in errs)
        out.append(th_star)
    return np.array(out)


def _bg_peak_factor():
    """Peak of |background| near the stretch over a run, divided by its rms."""
    region = w.LazyRegion(LO, HIDE_L, HIDE_C)
    steps, _ = _steps(region)
    peaks = []
    for seed in HIDE_SEEDS:
        bp, bn = w.background_field(N_RING, 1.0, DT_RING, seed=seed)
        # fine run with a detector on every point of the trigger zone is costly;
        # sample every 8th point, which resolves the band-limited field (k < 0.4)
        dets = tuple(range(region.lo - 200, region.hi + 200, 8))
        tr, _ = fast.simulate(bp, bn, region, steps, DT_RING, "fine", detectors=dets)
        peaks.append(max(np.abs(tr[d][0]).max() for d in dets))
    return float(np.median(peaks))


def hide_round():
    """E6: the simulator tries to hide rendering on demand.

    Policy: keep the stretch coarse only while nothing within 200 cells of it
    is above threshold theta. Observers send probes just under the threshold
    (30, 60, 90% of it) or at full strength, at three wavelengths, and watch
    both the wave that crosses and the echo. Background waves fill the world;
    they trigger refinement and add noise at the detectors. Two simulators:
    linear edges, and patched edges.
    """
    from multiprocessing import Pool
    tasks = [(pol, e, bg, sd) for pol, e in HIDE_VARIANTS for bg in HIDE_BGS for sd in HIDE_SEEDS]
    with Pool(2) as pool:
        res = [r for chunk in pool.map(_hide_task, tasks) for r in chunk]
    rows = []
    for pol, e in HIDE_VARIANTS:
        for bg in HIDE_BGS:
            for th in HIDE_THETAS:
                sub = [r for r in res if r[0] == pol and r[1] == e and r[2] == bg and abs(r[4] - th) < 1e-12]
                rows.append([pol, e, bg, float(th), float(np.mean([r[5] for r in sub])),
                             float(np.mean([r[6] for r in sub])),
                             float(np.max([r[6] for r in sub]))])
    peak = _bg_peak_factor()
    theory = {e: _hide_theory(e, HIDE_BGS) for e in ("linear", "patched")}
    _write("hide_round.csv", ["policy", "edges", "background_rms", "theta", "compute_saved_fraction",
                              "detection_power_mean", "detection_power_max_over_seeds"], rows)
    _write("hide_theory.csv", ["edges", "background_rms", "predicted_max_hidden_theta",
                               "background_peak"],
           [[e, bg, float(theory[e][i]), peak * bg] for e in theory for i, bg in enumerate(HIDE_BGS)])
    _hide_figure(rows, theory, peak)
    return rows


def _hide_figure(rows, theory, peak):
    from matplotlib.lines import Line2D
    fig, axs = plt.subplots(2, 2, figsize=(11.5, 8.6), sharex=True, sharey=True)
    bg_plot = [max(b, 3e-4) for b in HIDE_BGS]
    titles = {"adaptive": "Refine on any activity near the stretch",
              "incoming": "Refine only on incoming waves"}
    for a_, (pol, e) in zip(axs.flat, HIDE_VARIANTS):
        for r in [r for r in rows if r[0] == pol and r[1] == e]:
            x = max(r[2], 3e-4)
            saved, caught = r[4] > 0.05, r[6] > 0.05
            m, col = ("x", "#c0392b") if caught else (("o", "#1e8449") if saved else (".", "#7f8c8d"))
            a_.scatter(x, r[3], marker=m, c=col, s=28)
        a_.plot(bg_plot, theory[e], "-", color="#1e8449", lw=1.2)
        a_.plot(bg_plot, [peak * b if b > 0 else np.nan for b in HIDE_BGS], "--", color="#7f8c8d", lw=1.2)
        a_.set_xscale("log"); a_.set_yscale("log")
        a_.set_title(f"{titles[pol]}, {e} edges", fontsize=10)
    for a_ in axs[1]:
        a_.set_xlabel("background rms (probe peak = 1; detector noise = 0.05; left edge = none)")
    for a_ in axs[:, 0]:
        a_.set_ylabel("simulator's refine threshold")
    handles = [Line2D([], [], marker="o", ls="", color="#1e8449", label="saves compute, not caught"),
               Line2D([], [], marker="x", ls="", color="#c0392b", label="caught (any seed)"),
               Line2D([], [], marker=".", ls="", color="#7f8c8d", label="no saving (always refined)"),
               Line2D([], [], color="#1e8449", label="theory: largest threshold that stays hidden"),
               Line2D([], [], color="#7f8c8d", ls="--", label=f"background peak ({peak:.1f} x rms)")]
    axs[0, 0].legend(handles=handles, fontsize=7.5, loc="upper left")
    fig.suptitle("Hiding rendering on demand: where a simulator can save compute and not be caught", fontsize=12)
    fig.tight_layout()
    fig.savefig(OUT / "hide_round.png", dpi=140)
    plt.close(fig)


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
