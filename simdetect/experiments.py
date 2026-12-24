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
from . import plane
from . import realdata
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


def _echo_window(base_up, region):
    """Where echoes off the near and far edges arrive at the upstream detector."""
    inc = _window(base_up)
    out = np.zeros_like(inc)
    for dist in (2 * (LO - D_UP), 2 * (LO - D_UP) + 2 * region.L):
        sh = int(dist / DT_RING)
        if sh < len(inc):
            out[sh:] |= inc[:len(inc) - sh]
    return out


def _power(diff2, dof, noise=NOISE, repeats=REPEATS):
    """Chance an observer comparing watched and unwatched runs sees a difference."""
    if diff2 <= 0:
        return ALPHA
    lam = repeats * diff2 / (2 * noise**2)
    return float(stats.ncx2.sf(stats.chi2.isf(ALPHA, dof), dof, lam))


def _lazy_case(k0, c, L, amp=1.0, edges="linear", scheme="second", predict=True):
    region = w.LazyRegion(LO, L, c, edges, scheme)
    steps, d_down = _steps(region)
    up, now = w.wave_packet(N_RING, k0, WIDTH, START, DT_RING, amp)
    f, _ = fast.simulate(up, now, region, steps, DT_RING, "fine", detectors=(D_UP, d_down))
    z, _ = fast.simulate(up, now, region, steps, DT_RING, "lazy", detectors=(D_UP, d_down))
    base_d, base_u = f[d_down][0], f[D_UP][0]
    if predict:
        pred_d, pred_u = w.predict_lazy_traces(base_d, base_u, region, D_UP, DT_RING)
    else:
        pred_d, pred_u = base_d, np.zeros_like(base_u)
    win_d = _window(base_d)
    # reflection window: the incident packet's window, delayed by the round trip to the region
    win_u = _echo_window(base_u, region)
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


SCHEMES = [("second", "linear", "2nd-order, linear edges"),
           ("second", "patched", "2nd-order, patched edges"),
           ("matched", "patched", "matched, patched edges")]


def scheme_compare():
    """E8: how much error each simulator leaves, crossing wave and echoes."""
    cs = [2, 3, 4, 6, 8]
    k0s = [0.05, 0.1, 0.2, 0.4]
    L = 1152
    rows = []
    for scheme, edges, label in SCHEMES:
        for k0 in k0s:
            for c in cs:
                sim, pred, nd, nu, E = _lazy_case(k0, c, L, edges=edges, scheme=scheme,
                                                  predict=(k0 == 0.1))
                rows.append([scheme, edges, k0, c, 2 * np.pi / k0 / c, sim["down"] / E,
                             sim["up"] / E, pred["down"] / E if k0 == 0.1 else np.nan,
                             pred["up"] / E if k0 == 0.1 else np.nan])
    _write("scheme_compare.csv", ["scheme", "edges", "k0", "coarsen", "points_per_wavelength_coarse",
                                  "crossing_err_over_E", "echo_err_over_E",
                                  "crossing_err_exact", "echo_err_exact"], rows)
    fig, ax = plt.subplots(1, 2, figsize=(11.5, 4.4), sharey=True)
    colors = ["#c0392b", "#e67e22", "#1e8449"]
    for (scheme, edges, label), col in zip(SCHEMES, colors):
        sub = [r for r in rows if r[0] == scheme and r[1] == edges]
        for i, (a_, key) in enumerate(zip(ax, (5, 6))):
            for k0, mk in zip(k0s, "os^D"):
                ss = [r for r in sub if r[2] == k0]
                a_.plot([r[4] for r in ss], [max(r[key], 1e-14) for r in ss], mk + "-", color=col,
                        ms=4, lw=1, label=label if k0 == k0s[0] and i == 0 else None)
    from matplotlib.ticker import NullFormatter, ScalarFormatter
    for a_, t_ in zip(ax, ["Wave that crossed the stretch", "Echoes off the stretch"]):
        a_.set_xscale("log"); a_.set_yscale("log")
        a_.xaxis.set_minor_formatter(NullFormatter())
        a_.set_xticks([2, 4, 8, 16, 32, 64])
        a_.xaxis.set_major_formatter(ScalarFormatter())
        a_.set_xlabel("coarse points per wavelength in the stretch")
        a_.set_title(t_, fontsize=10)
    ax[0].set_ylabel("difference energy / probe energy")
    ax[0].legend(fontsize=8, title="simulator (markers: 4 wavelengths)", title_fontsize=8)
    fig.suptitle("How much each low-detail scheme gives away", fontsize=12)
    fig.tight_layout()
    fig.savefig(OUT / "scheme_compare.png", dpi=140)
    plt.close(fig)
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
HIDE_THETAS = np.geomspace(3e-4, 1.0, 12)
HIDE_BGS = [0.0, 1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2]
HIDE_SEEDS = [11, 12, 13, 14, 15, 16]
HIDE_PROBE_FRACS = [0.3, 0.6, 0.9]       # probes as fractions of the threshold, all wavelengths
HIDE_FULL_K = 0.1                        # plus one full-strength probe
HIDE_VARIANTS = [("adaptive", "linear", "second"), ("adaptive", "patched", "second"),
                 ("adaptive", "patched", "matched")]
FAMILY_ALPHA = 0.01                      # false-alarm rate of the whole best-of-probes procedure
NOISE_SEEDS = range(100, 130)


def _probes(th):
    out = [(k0, f * th) for k0 in HIDE_K for f in HIDE_PROBE_FRACS]
    return out + [(HIDE_FULL_K, 1.0)]


def _hide_setup(edges, scheme="second"):
    """Cached on disk: the exact predictions are slow for the matched scheme."""
    import pickle
    cache = OUT / ".cache" / f"hide_setup_{edges}_{scheme}_{HIDE_C}_{HIDE_L}.pkl"
    if cache.exists():
        with open(cache, "rb") as fh:
            return pickle.load(fh)
    out = _hide_setup_compute(edges, scheme)
    cache.parent.mkdir(parents=True, exist_ok=True)
    with open(cache, "wb") as fh:
        pickle.dump(out, fh)
    return out


def _hide_setup_compute(edges, scheme):
    """Per wavelength: unit fine traces, windows, and the matched-filter template.

    The template is the always-coarse distortion predicted by the exact
    transfer function, in both windows (crossing wave and echoes), unit norm.
    bgvar[k] is the variance a unit-rms background adds to the filter output,
    estimated from 30 background-only fine runs.
    """
    region = w.LazyRegion(LO, HIDE_L, HIDE_C, edges, scheme)
    steps, d_down = _steps(region)
    unit, tmpl, snorm = {}, {}, {}
    for k0 in HIDE_K:
        up, now = w.wave_packet(N_RING, k0, WIDTH, START, DT_RING, 1.0)
        f, _ = fast.simulate(up, now, region, steps, DT_RING, "fine", detectors=(D_UP, d_down))
        bd, bu = f[d_down][0], f[D_UP][0]
        wd, wu = _window(bd), _echo_window(bu, region)
        pd, pu = w.predict_lazy_traces(bd, bu, region, D_UP, DT_RING)
        sv = np.r_[(pd - bd)[wd], pu[wu]]
        unit[k0] = (bd, bu, wd, wu)
        snorm[k0] = float(np.linalg.norm(sv))
        tmpl[k0] = sv / snorm[k0]
    bgvar = {k0: [] for k0 in HIDE_K}
    rows_p, rows_n = zip(*[w.background_field(N_RING, 1.0, DT_RING, seed=s_) for s_ in NOISE_SEEDS])
    f, _ = fast.simulate(np.array(rows_p), np.array(rows_n), region, steps, DT_RING, "fine",
                         detectors=(D_UP, d_down))
    for k0 in HIDE_K:
        _, _, wd, wu = unit[k0]
        for r in range(len(NOISE_SEEDS)):
            bvec = np.r_[f[d_down][r][wd], f[D_UP][r][wu]]
            bgvar[k0].append(float(bvec @ tmpl[k0]) ** 2)
        bgvar[k0] = float(np.mean(bgvar[k0]))
    return region, steps, d_down, unit, tmpl, snorm, bgvar


def _filter_power(mean_out, k0, bg, bgvar, n_tests):
    """Two-sided matched-filter test, alpha split over n_tests probes."""
    sd = np.sqrt(2.0 / REPEATS * (NOISE**2 + bg**2 * bgvar[k0]))
    z = stats.norm.isf(FAMILY_ALPHA / n_tests / 2)
    m = abs(mean_out) / sd
    return float(stats.norm.sf(z - m) + stats.norm.cdf(-z - m))


def _family(ps):
    return 1.0 - float(np.prod([1 - p for p in ps]))


def _hide_task(args):
    policy, edges, scheme, bg, seed = args
    region, steps, d_down, unit, tmpl, snorm, bgvar = _hide_setup(edges, scheme)
    bp, bn = w.background_field(N_RING, bg, DT_RING, seed=seed)
    res = []
    for th in HIDE_THETAS:
        probes = _probes(th)
        rows_p, rows_n = [bp], [bn]
        for k0, A in probes:
            up, now = w.wave_packet(N_RING, k0, WIDTH, START, DT_RING, A)
            rows_p.append(bp + up); rows_n.append(bn + now)
        tr, cf, sch = fast.simulate(np.array(rows_p), np.array(rows_n), region, steps, DT_RING,
                                    policy, theta=th, detectors=(D_UP, d_down), return_schedule=True)
        # probe alone, replaying the switching history its own run followed
        pp, pn = [], []
        for k0, A in probes:
            up, now = w.wave_packet(N_RING, k0, WIDTH, START, DT_RING, A)
            pp.append(up); pn.append(now)
        rp, _ = fast.simulate(np.array(pp), np.array(pn), region, steps, DT_RING, "scheduled",
                              schedule=sch[1:], detectors=(D_UP, d_down))
        ps = []
        for i, (k0, A) in enumerate(probes):
            bd, bu, wd, wu = unit[k0]
            dv = np.r_[(rp[d_down][i] - A * bd)[wd], (rp[D_UP][i] - A * bu)[wu]]
            ps.append(_filter_power(float(dv @ tmpl[k0]), k0, bg, bgvar, len(probes)))
        maxsave = region.updates_saved_per_step() / (region.L + 1)
        res.append((policy, f"{edges}/{scheme}", bg, seed, float(th), float(cf[0]) * maxsave,
                    float(np.mean(cf[1:])) * maxsave, _family(ps)))
    return res


def _hide_theory(edges, bgs, scheme="second"):
    """Smallest threshold at which an always-coarse probe set is caught half the time."""
    _, _, _, _, _, snorm, bgvar = _hide_setup(edges, scheme)
    out = []
    for bg in bgs:
        def fam(th):
            ps = [_filter_power(A * snorm[k0], k0, bg, bgvar, len(_probes(th)))
                  for k0, A in _probes(th) if A < th]
            return _family(ps + [FAMILY_ALPHA / len(_probes(th))]) - 0.5
        out.append(_bisect(fam))
    return np.array(out)


def _bisect(fn, lo=1e-6, hi=10.0):
    for _ in range(80):
        mid = np.sqrt(lo * hi)
        lo, hi = (mid, hi) if fn(mid) < 0 else (lo, mid)
    return float(np.sqrt(lo * hi))


def _bg_peak_factor(steps_used):
    """Peak |background| over the trigger zone and a run, divided by rms (every point)."""
    region = w.LazyRegion(LO, HIDE_L, HIDE_C)
    peaks = []
    for seed in HIDE_SEEDS:
        bp, bn = w.background_field(N_RING, 1.0, DT_RING, seed=seed)
        dets = tuple(range(region.lo - 200, region.hi + 200))
        tr, _ = fast.simulate(bp, bn, region, steps_used, DT_RING, "fine", detectors=dets)
        peaks.append(max(np.abs(tr[d][0]).max() for d in dets))
    return float(np.median(peaks))


def hide_round(only=None):
    """E6: the simulator tries to hide rendering on activity.

    Policy: keep the stretch coarse only while nothing within 200 cells of it
    is above threshold theta. The observer sends probes at 30, 60 and 90% of
    the threshold at three wavelengths, plus one full-strength probe, and runs
    a matched filter for the predicted distortion on the crossing wave and
    the echoes. Background waves fill the world and add correlated noise.
    Each probe's distortion is isolated by replaying the switching history
    its own run followed (the world is linear given that history), so the
    observer is never handed a background-only comparison run.
    Caught = the whole best-of-probes procedure (family alpha 0.01) fires in at
    least half of repeats, averaged over background seeds.

    only: list of variants to run; rows for other variants are kept from the
    existing results/hide_round.csv.
    """
    import csv as _csv
    from multiprocessing import Pool
    variants = only or HIDE_VARIANTS
    for _, e, sc in HIDE_VARIANTS:
        _hide_setup(e, sc)                  # fill the cache before forking workers
    tasks = [(pol, e, sc, bg, sd) for pol, e, sc in variants for bg in HIDE_BGS
             for sd in (HIDE_SEEDS if bg > 0 else HIDE_SEEDS[:1])]
    with Pool(2) as pool:
        res = [r for chunk in pool.map(_hide_task, tasks) for r in chunk]
    rows = []
    for pol, e, sc in variants:
        name = f"{e}/{sc}"
        for bg in HIDE_BGS:
            for th in HIDE_THETAS:
                sub = [r for r in res if r[0] == pol and r[1] == name and r[2] == bg and abs(r[4] - th) < 1e-12]
                pw = [r[7] for r in sub]
                rows.append([pol, name, bg, float(th), float(np.mean([r[5] for r in sub])),
                             float(np.mean([r[6] for r in sub])), float(np.mean(pw)),
                             float(np.min(pw)), float(np.max(pw)), len(sub)])
    names = {f"{e}/{sc}" for _, e, sc in variants}
    if only and (OUT / "hide_round.csv").exists():
        for r in _csv.DictReader(open(OUT / "hide_round.csv")):
            nm = r["edges"] if "/" in r["edges"] else r["edges"] + "/second"
            if nm not in names:
                rows.append([r["policy"], nm, float(r["background_rms"]), float(r["theta"]),
                             float(r["saved_fraction_background_only"]), float(r["saved_fraction_with_probes"]),
                             float(r["caught_prob_mean"]), float(r["caught_prob_min_seed"]),
                             float(r["caught_prob_max_seed"]), int(r["n_seeds"])])
    region = w.LazyRegion(LO, HIDE_L, HIDE_C)
    steps, _ = _steps(region)
    peak = _bg_peak_factor(steps)
    theory = {f"{e}/{sc}": _hide_theory(e, HIDE_BGS, sc) for _, e, sc in HIDE_VARIANTS}
    _write("hide_round.csv", ["policy", "edges", "background_rms", "theta",
                              "saved_fraction_background_only", "saved_fraction_with_probes",
                              "caught_prob_mean", "caught_prob_min_seed", "caught_prob_max_seed",
                              "n_seeds"], rows)
    _write("hide_theory.csv", ["edges", "background_rms", "theta_caught_half_the_time",
                               "background_peak_over_run"],
           [[e, bg, float(theory[e][i]), peak * bg] for e in theory for i, bg in enumerate(HIDE_BGS)])
    _hide_figure(rows, theory, peak)
    return rows


def hide_by_wavelength():
    """E6b: threshold caught half the time if the observer used one wavelength only.

    Always-coarse theory, no background, probes at 30/60/90% of the threshold.
    Shows which probe sets the limit for each simulator.
    """
    rows = []
    for _, e, sc in HIDE_VARIANTS:
        _, _, _, _, _, snorm, bgvar = _hide_setup(e, sc)
        for k0 in HIDE_K:
            def fam(th):
                ps = [_filter_power(f * th * snorm[k0], k0, 0.0, bgvar, len(HIDE_PROBE_FRACS))
                      for f in HIDE_PROBE_FRACS]
                return _family(ps) - 0.5
            rows.append([f"{e}/{sc}", k0, 2 * np.pi / k0 / HIDE_C, _bisect(fam)])
    _write("hide_by_wavelength.csv", ["simulator", "k0", "coarse_points_per_wavelength",
                                      "theta_caught_half_the_time"], rows)
    return rows


def _hide_figure(rows, theory, peak):
    from matplotlib.lines import Line2D
    names = [f"{e}/{sc}" for _, e, sc in HIDE_VARIANTS]
    titles = {"linear/second": "2nd-order scheme, linear edges",
              "patched/second": "2nd-order scheme, patched edges",
              "patched/matched": "Matched scheme, patched edges"}
    fig, axs = plt.subplots(1, len(names), figsize=(5.2 * len(names), 4.9), sharey=True)
    x0 = 3e-5
    bg_plot = [max(b, x0) for b in HIDE_BGS]
    for a_, nm in zip(axs, names):
        for r in [r for r in rows if r[1] == nm]:
            x = max(r[2], x0)
            saved, caught = r[4] > 0.05, r[6] >= 0.5
            m, col = ("x", "#c0392b") if caught else (("o", "#1e8449") if saved else (".", "#7f8c8d"))
            a_.scatter(x, r[3], marker=m, c=col, s=26)
        a_.plot(bg_plot, theory[nm], "-", color="#1e8449", lw=1.2)
        a_.plot(bg_plot, [peak * b if b > 0 else np.nan for b in HIDE_BGS], "--", color="#7f8c8d", lw=1.2)
        a_.set_xscale("log"); a_.set_yscale("log")
        a_.set_title(titles[nm], fontsize=10)
        a_.set_xlabel("background rms (left edge = none)")
    axs[0].set_ylabel("simulator's refine threshold (probe peak 1; noise 0.05/sample)")
    handles = [Line2D([], [], marker="o", ls="", color="#1e8449", label="saves compute, caught < half the time"),
               Line2D([], [], marker="x", ls="", color="#c0392b", label="caught at least half the time"),
               Line2D([], [], marker=".", ls="", color="#7f8c8d", label="no saving (always refined)"),
               Line2D([], [], color="#1e8449", label="theory: caught half the time if always coarse"),
               Line2D([], [], color="#7f8c8d", ls="--", label=f"background peak over a run ({peak:.1f} x rms)")]
    axs[0].legend(handles=handles, fontsize=7, loc="upper left")
    fig.suptitle("Hiding rendering on activity from a matched-filter observer", fontsize=12)
    fig.tight_layout()
    fig.savefig(OUT / "hide_round.png", dpi=140)
    plt.close(fig)


P_N, P_DT, P_LO, P_L, P_C = 1280, 0.5, 400, 256, 4
P_START, P_SIGPAR, P_SIGPERP = 200, 40, 60
P_ANGLES = [0, 15, 30, 45, 60]
P_KS = [0.1, 0.2]
P_SIMS = [("second", "linear"), ("second", "patched"), ("matched", "patched")]


def _plane_task(args):
    k0, ang, scheme, edges = args
    th = np.radians(ang)
    vgx = np.cos(th)                                   # close enough to size the run
    target = P_LO + P_L + 300
    steps = int((target - P_START) / (vgx * 0.95) / P_DT)
    slab = plane.Slab(P_LO, P_L, P_C, edges, "second" if scheme == "fine" else scheme)
    bp, bn = plane.beam(P_N, k0, th, (P_START, P_N / 2), P_SIGPAR, P_SIGPERP, P_DT)
    fu = plane.run(bp, bn, slab, steps, P_DT, lazy=(scheme != "fine"))
    return (k0, ang, scheme, edges, plane.beam_centroid(fu[0], fu[1], P_LO + P_L + 20))


def plane_angles():
    """E9: a beam crossing a low-detail slab at an angle, in 2D.

    Measures where the beam ends up compared with the full-detail run, along
    and across its direction of travel, against ray theory.
    """
    from multiprocessing import Pool
    tasks = [(k0, a, "fine", "patched") for k0 in P_KS for a in P_ANGLES]
    tasks += [(k0, a, sc, e) for sc, e in P_SIMS for k0 in P_KS for a in P_ANGLES]
    with Pool(2) as pool:
        res = pool.map(_plane_task, tasks)
    ref = {(r[0], r[1]): r[4] for r in res if r[2] == "fine"}
    rows = []
    for k0, ang, sc, e, (cx, cy) in [r for r in res if r[2] != "fine"]:
        fx, fy = ref[(k0, ang)]
        dx = cx - fx
        dy = (cy - fy + P_N / 2) % P_N - P_N / 2
        th = np.radians(ang)
        slab = plane.Slab(P_LO, P_L, P_C, e, sc)
        # direction of travel in the fine world (group velocity direction)
        g = plane._grad(lambda a, b: plane._omega(plane._lam_fine(a, b), P_DT), k0 * np.cos(th), k0 * np.sin(th))
        d = g / np.linalg.norm(g)
        along, across = dx * d[0] + dy * d[1], -dx * d[1] + dy * d[0]
        p_al, p_ac = plane.predict_shift(k0, th, slab, P_DT)
        rows.append([sc, e, k0, ang, along, p_al, across, p_ac])
    _write("plane_angles.csv", ["scheme", "edges", "k0", "angle_deg", "along_sim", "along_theory",
                                "across_sim", "across_theory"], rows)
    fig, ax = plt.subplots(1, 2, figsize=(11.5, 4.4), sharex=True)
    colors = {"second/linear": "#c0392b", "second/patched": "#e67e22", "matched/patched": "#1e8449"}
    labels = {"second/linear": "2nd-order, linear edges", "second/patched": "2nd-order, patched edges",
              "matched/patched": "matched, patched edges"}
    for sc, e in P_SIMS:
        key = f"{sc}/{e}"
        for k0, mk, ls in ((0.2, "o", "-"), (0.1, "s", "--")):
            sub = sorted([r for r in rows if r[0] == sc and r[1] == e and r[2] == k0], key=lambda r: r[3])
            angs = [r[3] for r in sub]
            for a_, i_s, i_t in ((ax[0], 4, 5), (ax[1], 6, 7)):
                a_.plot(angs, [r[i_s] for r in sub], mk, color=colors[key], ms=5,
                        label=f"{labels[key]}, wavelength {2*np.pi/k0:.0f}" if a_ is ax[0] else None)
                a_.plot(angs, [r[i_t] for r in sub], ls, color=colors[key], lw=1)
    ax[0].set_ylabel("cells (negative = behind)")
    ax[0].set_title("How far behind the beam falls", fontsize=10)
    ax[1].set_ylabel("cells (positive = to the left of travel)")
    ax[1].set_title("How far the beam is pushed sideways", fontsize=10)
    for a_ in ax:
        a_.set_xlabel("angle between beam and slab normal (degrees)")
        a_.axhline(0, color="grey", lw=0.6)
    ax[0].legend(fontsize=7)
    fig.suptitle("A beam crossing an unwatched slab in 2D: points = simulation, lines = ray theory", fontsize=11)
    fig.tight_layout()
    fig.savefig(OUT / "plane_angles.png", dpi=140)
    plt.close(fig)
    return rows


def _face_task(args):
    L, ang, scheme = args
    th = np.radians(ang)
    target = P_LO + L + 200
    steps = int((target - P_START) / (np.cos(th) * 0.95) / P_DT)
    slab = plane.Slab(P_LO, L, P_C, "patched", "matched")
    bp, bn = plane.beam(P_N, 0.1, th, (P_START, P_N / 2), P_SIGPAR, P_SIGPERP, P_DT)
    fu = plane.run(bp, bn, slab, steps, P_DT, lazy=(scheme != "fine"))
    return args, plane.beam_centroid(fu[0], fu[1], P_LO + L + 20)


def plane_face_check():
    """E9b: is the leftover oblique-angle offset of the matched scheme from the
    faces or from the bulk? Run slabs 128 and 512 cells thick; a face effect
    does not grow with thickness."""
    from multiprocessing import Pool
    tasks = [(L, a, sc) for L in (128, 512) for a in (45, 60) for sc in ("fine", "matched")]
    with Pool(2) as pool:
        res = dict(pool.map(_face_task, tasks))
    rows = []
    for L in (128, 512):
        for ang in (45, 60):
            (fx, fy), (cx, cy) = res[(L, ang, "fine")], res[(L, ang, "matched")]
            th = np.radians(ang)
            dx, dy = cx - fx, (cy - fy + P_N / 2) % P_N - P_N / 2
            rows.append([L, ang, dx * np.cos(th) + dy * np.sin(th), -dx * np.sin(th) + dy * np.cos(th)])
    _write("plane_face_check.csv", ["slab_thickness", "angle_deg", "along_sim", "across_sim"], rows)
    return rows


D_ANGLES = [0, 30, 60]
D_SIMS = [("second", "patched"), ("matched", "patched")]
D_Z = stats.norm.isf(ALPHA / 2)          # two-sided test at alpha 0.01


def _detect_task(args):
    k0, ang, scheme = args
    th = np.radians(ang)
    x_down, x_up = P_LO + P_L + 150, P_LO - 150
    reach = max(x_down + 150 - P_START, (P_LO + P_L - P_START) + (P_LO + P_L - x_up) + 150)
    steps = int(reach / (np.cos(th) * 0.95) / P_DT)
    slab = plane.Slab(P_LO, P_L, P_C, "patched", "second" if scheme == "fine" else scheme)
    bp, bn = plane.beam(P_N, k0, th, (P_START, P_N / 2), P_SIGPAR, P_SIGPERP, P_DT)
    _, _, rd, ru = plane.run(bp, bn, slab, steps, P_DT, lazy=(scheme != "fine"), record=(x_down, x_up))
    return args, rd.astype(np.float32), ru.astype(np.float32)


def _threshold(proj_norm):
    """Probe amplitude caught half the time when the unit-probe signal, projected
    on the observer's template, has this norm (noise 0.05/sample, 20 repeats)."""
    if proj_norm <= 0:
        return np.inf
    return float(D_Z * NOISE * np.sqrt(2.0 / REPEATS) / proj_norm)


def plane_detect():
    """E10: how faint must a beam be before an observer misses the 2D slab?

    The slab is always coarse; the world is linear, so one unit-amplitude run
    gives the distortion at every amplitude. For each observer, the probe
    amplitude at which it is caught half the time (two-sided, alpha 0.01,
    white noise 0.05 per sample, 20 repeats). In the render-on-activity
    picture this is the threshold the simulator must stay under; in 1D with
    no background the measured threshold matched this kind of calculation.

    Observers, all on a line of detectors across the beam downstream unless
    noted:
      optimal      knows the exact distortion; downstream line plus an
                   upstream line for echoes
      delay        fits only a shift of the beam along its travel
      sideways     fits only a shift of the beam across its travel
      one detector knows the exact distortion, but has a single detector
                   where the beam crosses the downstream line (like 1D)
    """
    from multiprocessing import Pool
    tasks = [(k0, a, "fine") for k0 in P_KS for a in D_ANGLES]
    tasks += [(k0, a, sc) for sc, _ in D_SIMS for k0 in P_KS for a in D_ANGLES]
    with Pool(2) as pool:
        res = {r[0]: (r[1].astype(float), r[2].astype(float)) for r in pool.map(_detect_task, tasks)}
    rows = []
    for sc, e in D_SIMS:
        for k0 in P_KS:
            for ang in D_ANGLES:
                th = np.radians(ang)
                fd, fu = res[(k0, ang, "fine")]
                ld, lu = res[(k0, ang, sc)]
                dd, du = ld - fd, lu - fu
                g = plane._grad(lambda a_, b_: plane._omega(plane._lam_fine(a_, b_), P_DT),
                                k0 * np.cos(th), k0 * np.sin(th))
                v = np.linalg.norm(g)
                dt_u = np.gradient(fd, P_DT, axis=0)
                dy_u = (np.roll(fd, -1, 1) - np.roll(fd, 1, 1)) / 2
                t_al = dt_u / v
                t_ac = -np.tan(th) * dt_u / v - dy_u / np.cos(th)
                proj = lambda d, t: float(abs(np.sum(d * t)) / np.sqrt(np.sum(t * t)))
                shift_al = float(np.sum(dd * t_al) / np.sum(t_al * t_al))
                shift_ac = float(np.sum(dd * t_ac) / np.sum(t_ac * t_ac))
                ycen = int(np.argmax(np.sum(fd**2, 0)))
                th_opt = _threshold(np.sqrt(np.sum(dd**2) + np.sum(du**2)))
                th_down = _threshold(np.sqrt(np.sum(dd**2)))
                th_echo = _threshold(np.sqrt(np.sum(du**2)))
                th_al = _threshold(proj(dd, t_al))
                th_ac = _threshold(proj(dd, t_ac)) if ang > 0 else np.inf
                th_one = _threshold(np.sqrt(np.sum(dd[:, ycen] ** 2)))
                rows.append([sc, e, k0, ang, th_opt, th_down, th_echo, th_al, th_ac, th_one,
                             shift_al, shift_ac])
    # 1D comparison: single probe, single detector, optimal template, same noise rule
    for sc, e in D_SIMS:
        _, _, _, _, _, snorm, _ = _hide_setup(e, sc)
        for k0 in P_KS:
            if k0 in snorm:
                rows.append([sc, e, k0, "1D", _threshold(snorm[k0]), "", "", "", "", "", "", ""])
    _write("plane_detect.csv", ["scheme", "edges", "k0", "angle_deg", "threshold_optimal",
                                "threshold_downstream_only", "threshold_echo_only",
                                "threshold_delay_fit", "threshold_sideways_fit",
                                "threshold_one_detector", "fitted_shift_along",
                                "fitted_shift_across"], rows)
    _detect_figure([r for r in rows if r[3] != "1D"])
    return rows


def _detect_figure(rows):
    fig, axs = plt.subplots(1, 2, figsize=(11.5, 4.6), sharey=True)
    obs = [(4, "optimal (both lines)", "#1e8449", "o-"), (7, "delay fit", "#2e86c1", "s--"),
           (8, "sideways fit", "#8e44ad", "^--"), (9, "optimal, one detector", "#7f8c8d", "d:")]
    for a_, (sc, e) in zip(axs, D_SIMS):
        for k0, alpha_ in ((0.2, 1.0), (0.1, 0.45)):
            sub = sorted([r for r in rows if r[0] == sc and r[2] == k0], key=lambda r: r[3])
            for idx, lab, col, sty in obs:
                xs = [r[3] for r in sub if np.isfinite(r[idx])]
                ys = [r[idx] for r in sub if np.isfinite(r[idx])]
                a_.plot(xs, ys, sty, color=col, alpha=alpha_, ms=5,
                        label=f"{lab}, wavelength {2*np.pi/k0:.0f}" if a_ is axs[0] else None)
        a_.set_yscale("log")
        a_.set_xticks(D_ANGLES)
        a_.set_xlabel("angle between beam and slab normal (degrees)")
        a_.set_title({"second": "2nd-order scheme", "matched": "Matched scheme"}[sc] + ", patched edges",
                     fontsize=10)
    axs[0].set_ylabel("probe strength caught half the time\n(probe peak 1; noise 0.05/sample)")
    axs[0].legend(fontsize=6.8, ncol=2, loc="upper left")
    fig.suptitle("How faint a beam must be to cross an unwatched slab unnoticed (lower = easier to catch)",
                 fontsize=11)
    fig.tight_layout()
    fig.savefig(OUT / "plane_detect.png", dpi=140)
    plt.close(fig)


G_ORDERS = [2, 4, 6, 8]
G_CS = [2, 3, 4, 6, 8]
G_LS = [288, 1152]
G_KS = [0.05, 0.1, 0.2, 0.4]


G_NEW = [(o, c, L, k, W) for W in (60, 120, 200) for o in (2, 4, 6, 8, 12)
         for c, L in ((5, 500), (7, 840), (12, 960)) for k in (0.07, 0.15, 0.25) if k * c / np.pi < 0.5]


def _law_task(args):
    global WIDTH
    order, c, L, k0, W = args
    WIDTH, old = W, WIDTH
    try:
        region = w.LazyRegion(LO, L, c, "patched", f"order{order}")
        sim, _, nd, nu, E = _lazy_case(k0, c, L, edges="patched", scheme=f"order{order}", predict=False)
    finally:
        WIDTH = old
    phi = w.bulk_phase(k0, region)
    law = w.general_law(order, c, L, k0, W) if phi is not None else (np.nan, np.nan)
    return [order, c, L, k0, W, k0 * c / np.pi, phi if phi is not None else np.nan,
            sim["down"] / E, sim["up"] / E, *law]


def general_law():
    """E11: what a low-detail stretch gives away, from the scheme alone.

    Crossing wave: 2 (1 - cos phase), phase = interior error L (q - k) plus a
    small shift from the joins, averaged over the probe's spectrum. Echo:
    e k^4 (c^2 - 1)^2. See worlds.general_law. Checked separately on the
    original grid of 160 simulators and on new settings (G_NEW: other c, L, k
    and probe widths, and order 12).
    """
    from multiprocessing import Pool
    tasks = [(o, c, L, k, WIDTH) for o in G_ORDERS for c in G_CS for L in G_LS for k in G_KS]
    head = ["order", "coarsen", "length", "k0", "probe_width", "k_c_over_pi", "phase_error",
            "crossing_sim", "echo_sim", "crossing_law", "echo_law"]
    with Pool(2) as pool:
        rows = pool.map(_law_task, tasks)
        new = pool.map(_law_task, G_NEW)
    _write("general_law.csv", head, rows)
    _write("general_law_new_settings.csv", head, new)
    score = []
    for name, rs in (("original grid", rows), ("new settings", new)):
        ok = [r for r in rs if np.isfinite(r[6]) and r[5] < 0.5 and abs(r[6]) < 1]
        for part, f in (("crossing", lambda r: r[7] / r[9]), ("echo", lambda r: r[8] / r[10]),
                        ("sum", lambda r: (r[7] + r[8]) / (r[9] + r[10]))):
            q = np.array([f(r) for r in ok])
            score.append([name, part, len(q), int((np.abs(q - 1) < 0.25).sum()), q.min(), q.max()])
    _write("general_law_score.csv", ["set", "part", "cases", "within_25pct", "min_sim_over_law", "max_sim_over_law"], score)
    fig, ax = plt.subplots(1, 2, figsize=(11.5, 4.5))
    cols = {2: "#c0392b", 4: "#e67e22", 6: "#2e86c1", 8: "#1e8449"}
    for o in G_ORDERS:
        sub = [r for r in rows if r[0] == o and np.isfinite(r[6]) and r[5] < 0.5 and abs(r[6]) < 1]
        ax[0].plot([r[9] for r in sub], [r[7] for r in sub], "o", ms=4, color=cols[o],
                   label=f"order {o}, crossing", alpha=0.8)
        ax[0].plot([r[10] for r in sub], [r[8] for r in sub], "x", ms=5, color=cols[o], alpha=0.8)
    ax[0].plot([], [], "kx", ms=5, label="echoes")
    ax[0].plot([1e-13, 3], [1e-13, 3], "k-", lw=1, label="law = simulation")
    ax[0].set_xscale("log"); ax[0].set_yscale("log")
    ax[0].set_xlabel("law, nothing fitted to simulations")
    ax[0].set_ylabel("simulated distortion energy / probe energy")
    ax[0].set_title("Crossing wave and echoes, checked separately", fontsize=10)
    ax[0].legend(fontsize=8)
    nyq = nyquist_fraction()
    kappa = w.edge_constants(8, 4)[0]
    for tol, ls, col in ((0.003, "-", "#1b2631"), (0.03, "--", "#566573"), (0.3, ":", "#99a3a4")):
        sub = [r for r in nyq if r[1] == tol]
        ax[1].plot([r[0] for r in sub], [r[2] for r in sub], "o" + ls, color=col, ms=4,
                   label=f"interior only, error allowed {tol:g} rad")
        k_edge = np.sqrt(tol / (np.sqrt(kappa) * 15))          # echo amplitude = tol, c = 4
        ax[1].axhline(min(k_edge * 4 / np.pi, 1), color=col, lw=0.8, ls=ls)
    ax[1].axhline(1.0, color="#c0392b", lw=1)
    ax[1].text(2.2, 1.02, "sampling limit: 2 kept points per wavelength", fontsize=8, color="#c0392b")
    ax[1].text(9.5, 0.03, "flat lines: cap set by the edges", fontsize=8, color="#566573")
    ax[1].set_ylim(0, 1.1)
    ax[1].set_xlabel("order of the simulator's low-detail scheme")
    ax[1].set_ylabel("shortest hidden wave, fraction of sampling limit")
    ax[1].set_title("What a better interior scheme can and cannot buy (c = 4)", fontsize=10)
    ax[1].legend(fontsize=7.5, loc="upper left", bbox_to_anchor=(0.0, 0.93))
    fig.tight_layout()
    fig.savefig(OUT / "general_law.png", dpi=140)
    plt.close(fig)
    return rows


def nyquist_fraction():
    """Largest k c / pi whose phase error over L = 1152 stays under a tolerance,
    for c = 4 and scheme orders 2 to 16. From the dispersion relation only."""
    rows = []
    ks = np.linspace(0.002, np.pi / 4, 800)
    for order in range(2, 18, 2):
        region = w.LazyRegion(LO, 1152, 4, "patched", f"order{order}")
        ph = np.array([abs(v) if (v := w.bulk_phase(k, region)) is not None else np.inf for k in ks])
        for tol in (0.003, 0.03, 0.3):
            bad = np.where(ph > tol)[0]
            kmax = ks[bad[0] - 1] if len(bad) and bad[0] > 0 else (ks[-1] if not len(bad) else 0.0)
            rows.append([order, tol, kmax * 4 / np.pi])
    _write("nyquist_fraction.csv", ["order", "phase_tolerance_rad", "hidden_band_fraction_of_nyquist"], rows)
    return rows


def real_bounds():
    """E12: what a real photon-timing limit says about unwatched space."""
    rows = realdata.table()
    _write("real_bounds.csv", ["reference_photon_energy_GeV", "scheme_order", "max_grid_spacing_m"], rows)
    return rows


def critical_background():
    """E13: background level above which hiding with savings should stop.

    Predicted: where the background's peak (5.0 x rms over a run) meets the
    threshold that is caught half the time. Measured: the highest background
    in hide_round.csv with any point that saved compute and was caught less
    than half the time, and the next level up, where none did.
    """
    import csv as _csv
    th = list(_csv.DictReader(open(OUT / "hide_theory.csv")))
    hr = list(_csv.DictReader(open(OUT / "hide_round.csv")))
    rows = []
    for name in sorted({r["edges"] for r in th}):
        sub = sorted([(float(r["background_rms"]), float(r["theta_caught_half_the_time"]),
                       float(r["background_peak_over_run"])) for r in th if r["edges"] == name])
        b_c = None
        for (b0, t0, p0), (b1, t1, p1) in zip(sub, sub[1:]):
            if p0 <= t0 and p1 > t1:
                f = (t0 - p0) / ((t0 - p0) + (p1 - t1))
                b_c = float(np.exp(np.log(max(b0, 1e-5)) + f * (np.log(b1) - np.log(max(b0, 1e-5)))))
        bgs = sorted({float(r["background_rms"]) for r in hr if r["edges"] == name})
        okb = [b for b in bgs if any(r["edges"] == name and float(r["background_rms"]) == b
                                     and float(r["saved_fraction_background_only"]) > 0.05
                                     and float(r["caught_prob_mean"]) < 0.5 for r in hr)]
        last = max(okb) if okb else 0.0
        nxt = min([b for b in bgs if b > last], default=float("nan"))
        rows.append([name, b_c, last, nxt])
    _write("critical_background.csv", ["simulator", "predicted_critical_background_rms",
                                       "measured_highest_with_hidden_savings",
                                       "measured_next_level_with_none"], rows)
    return rows


def cost_to_hide():
    """E7: how fine must the grid be to pass both tests, and what does it cost?

    Hidden = both the direction test and the wavelength test stay under 3 sigma.
    Cost assumes 2 space dimensions plus a time step shrinking with the grid
    (a^-3); with a fixed time step it would be a^-2. 5-point stencil only.
    """
    rows = []
    for n_meas in [200, 2000, 20000, 200000]:
        for sigma in [1e-2, 1e-3, 1e-4]:
            a_iso = ob.hidden_spacing(1.0, n_meas // 2, sigma)
            a_scl = ob.hidden_spacing_scale(1.0, n_meas // 2, sigma)
            a = min(a_iso, a_scl)
            rows.append([n_meas, sigma, a_iso, a_scl, a, a**-3, a**-2])
    _write("cost_to_hide.csv", ["n_meas", "sigma", "hidden_k_max_a_direction_test",
                                "hidden_k_max_a_wavelength_test", "largest_hidden_k_max_a",
                                "relative_cost_space_and_time", "relative_cost_space_only"], rows)
    return rows


def memory_limit():
    """E14: how many bits must a world keep about an unseen wave? See memory.py.

    memory_limit.csv    guaranteed catch margin against any simulator, by bits kept
    memory_cheats.csv   particular simulators: average bits kept, how often two of our tests
                        catch them, how far a second detector gives them away, and the most
                        any test on the two detectors could gain
    memory_scaling.csv  both limits for louder and quieter waves and more demanding observers
    """
    from scipy.optimize import brentq
    from . import memory as mm
    rng = np.random.default_rng(14)
    ch = mm.Channel()
    ob = mm.Observer(ch, rng, runs=20000)
    z = rng.standard_normal((500, len(ch.B)))
    B = np.arange(0, 1301, 25)
    _write("memory_limit.csv", ["bits_kept", "guaranteed_margin"], np.stack([B, ch.guaranteed_catch(B)], 1).tolist())
    send, gamma = (z @ ch.prev, z @ ch.now), ch.cutoff(1000)

    def row(kind, setting, bits, y, second="", most=""):
        return [kind, setting, bits, ob.catches(z, y).mean(), (ch.score(z, y) <= gamma).mean(), second, most]

    honest = z @ ch.H + mm.SIGMA * rng.standard_normal((len(z), ch.H.shape[1]))
    rows = [row("honest world", "as programmed", 2 * mm.NREG * 64, honest, mm.second_detector(None, *send, True, rng).mean(), 0.0)]
    for c, o in ((2, 2), (2, 8), (4, 8), (8, 8)):
        g = mm.GridShortcut(c, o)
        rows.append(row("grid shortcut", f"1 point in {c}, order {o}", g.bits, g.record(ch, z, rng)))
    for d in (4, 6, 8, 10, 12, 14, 16):
        g = mm.FixedPoint(d)
        rows.append(row("full grid, short numbers", f"{d} digits", g.bits, g.record(ch, z, rng)))
    for honest_det, shares in ((True, (1000, 100, 16, 1, 0.1, 0.03, 0.01)), (False, (0.999, 0.25, 0.1))):
        for f in shares:
            r = mm.Rounder(f, not honest_det)
            most = mm.honest_detector_tv(f) if honest_det else min(1.0, np.sqrt(mm.noise_control_kl(f) / 2))
            rows.append(row("compressed, honest detectors" if honest_det else "compressed, noise passed off", f"error share {f}",
                            mm.index_bits(r, ch, rng), r.record(*send, rng), mm.second_detector(r, *send, False, rng).mean(), most))
    _write("memory_cheats.csv", ["kind", "setting", "mean_bits_kept", "caught_by_simple_tests", "caught_by_score_test",
                                 "second_detector_sd", "most_any_test_on_two_detectors_could_gain"], rows)
    out = []
    for rms, extra, waves in ((0.03, 1, 1), (0.1, 1, 1), (0.3, 1, 1), (0.3, 10, 1), (0.3, 100, 1), (0.3, 1, 1000), (0.3, 1, 1000000)):
        cc = ch if rms == 0.3 else mm.Channel(rms=rms)
        grid = np.arange(0, cc.bits + 5, 5.0)
        ok = grid[cc.guaranteed_catch(grid) >= 0.9]
        f = np.exp(brentq(lambda v: mm.honest_detector_tv(np.exp(v), extra, waves) - 0.1, np.log(1e-9), np.log(0.5)))
        out.append([rms, extra, waves, len(cc.B), cc.bits, ok.max() if len(ok) else 0, mm.index_bits(mm.Rounder(f, False), cc, rng), f])
    _write("memory_scaling.csv", ["wave_rms", "readings_multiplier", "waves_sent", "free_numbers", "readable_bits",
                                  "caught_for_sure_below", "hidden_at_mean_bits", "error_share"], out)
    return out


def main():
    for fn in (grid_dial, controls, timestep_dial, lazy_dial, lazy_length, scheme_compare, hide_round, hide_by_wavelength, plane_angles, plane_face_check, plane_detect, general_law, real_bounds, critical_background, cost_to_hide, memory_limit):
        rows = fn()
        print(f"== {fn.__name__}")
        for r in rows[:40]:
            print("  ", [round(v, 4) if isinstance(v, float) else v for v in r])


if __name__ == "__main__":
    main()
