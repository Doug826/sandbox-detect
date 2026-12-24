"""Draw the two README figures, in a light and a dark version, from saved
results and one short simulation:  python scripts/make_figures.py"""
import csv
import pathlib
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from simdetect import blackbox as bb, worlds as w  # noqa: E402
import json  # noqa: E402

THEMES = {"light": dict(bg="#f3f7f4", fg="#0b1325", dim="#4a5767", line="#c8d7d0", hit="#2c6a57", wave="#a8720a"),
          "dark": dict(bg="#0b1325", fg="#eef4f1", dim="#98aab2", line="#2b3c5c", hit="#a9cdbe", wave="#f2b53a")}
TRIGGERS = [("trigger_050", "0.05"), ("trigger_020", "0.02"), ("trigger_006", "0.006"), ("trigger_002", "0.002")]
plt.rcParams.update({"font.family": ["Inter", "DejaVu Sans"], "font.size": 13})


def catches():
    out = ROOT / "results" / "agent_full"
    base = json.loads((out / "baselines.json").read_text())

    def model(name):
        rows = list(csv.DictReader(open(out / f"runs_{name}.csv")))
        return [sum(r["world"] == k and r["verdict"] == "shortcut" for r in rows) for k, _ in TRIGGERS]

    def script(name):
        return [sum(v[name] == "shortcut" for key, v in base.items() if key.startswith(k)) for k, _ in TRIGGERS]
    return [("Averaging script", script("pooling")), ("Simple script", script("simple")),
            ("Claude Sonnet 5.6", model("claude-sonnet-5-6_neutral")), ("Claude Haiku 5.5", model("claude-haiku-5-5_clear"))]


def dots(theme):
    t = THEMES[theme]
    rows = catches()
    fig, ax = plt.subplots(figsize=(10.5, 4.6), facecolor=t["bg"])
    ax.set_facecolor(t["bg"])
    for i, (name, vals) in enumerate(rows):
        y = -i
        ax.text(-0.25, y, name, ha="right", va="center", color=t["fg"], fontsize=14)
        for j, v in enumerate(vals):
            for n in range(10):
                on = n < v
                ax.scatter(j * 2.6 + (n % 5) * 0.34, y + (0.14 if n < 5 else -0.14), s=105,
                           facecolor=t["hit"] if on else "none", edgecolor=t["hit"] if on else t["line"], linewidth=1.5)
            ax.text(j * 2.6 + 1.62, y, str(v), ha="left", va="center", color=t["fg"] if v else t["dim"], fontsize=13)
    for j, (_, lab) in enumerate(TRIGGERS):
        ax.text(j * 2.6 + 0.68, 0.74, lab, ha="center", color=t["fg"], fontsize=14)
    ax.text(0, 1.2, "The world switches to full detail for any test wave stronger than", color=t["dim"], fontsize=13)
    ax.text(0, -3.72, "easier to catch", color=t["dim"], fontsize=12)
    ax.text(3 * 2.6 + 1.95, -3.72, "harder to catch", color=t["dim"], ha="right", fontsize=12)
    ax.set_xlim(-3.4, 10.0); ax.set_ylim(-3.95, 1.5); ax.axis("off")
    fig.tight_layout(pad=0.6)
    fig.savefig(ROOT / "figures" / f"who_caught_it_{theme}.png", dpi=170, facecolor=t["bg"])
    plt.close(fig)


def traces(wl=40, kind="trigger_020"):
    """Noise-free arrivals for a strong and a faint test wave, honest and shortcut."""
    k0 = 2 * np.pi / wl
    s, _, win, _, _ = bb._template(k0)
    d_down, steps = bb._geometry()
    world, out = bb.World(kind, 0), []
    for a in (0.1, 0.01):
        up, now = w.wave_packet(bb.N, k0, bb.WIDTH, bb.START, bb.DT, a)
        tr, _ = bb._sim.simulate(up, now, world.region, steps, bb.DT, world.policy, theta=world.theta, detectors=(bb.D_UP, d_down))
        out.append((a, tr[d_down][0] / a))
    mid = int(np.argmax(np.abs(s)))
    sl = slice(mid - int(170 / bb.DT), mid + int(170 / bb.DT))
    return (np.arange(sl.start, sl.stop) - mid) * bb.DT, s[sl], [(a, u[sl]) for a, u in out]


def waves(theme, data):
    t = THEMES[theme]
    x, honest, runs = data
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.9), facecolor=t["bg"], sharey=True)
    titles = ("Strong test wave: the world notices\nand computes everything properly",
              "Faint test wave: the shortcut\nstays on, and shows")
    for ax, (a, u), title in zip(axes, runs, titles):
        ax.set_facecolor(t["bg"])
        ax.plot(x, honest, color=t["dim"], lw=5, alpha=0.45, solid_capstyle="round", label="honest world")
        ax.plot(x, u, color=t["wave"], lw=2, label="world with a shortcut")
        ax.set_title(title, color=t["fg"], fontsize=13.5, loc="left", pad=10)
        for sp in ("top", "right", "left"):
            ax.spines[sp].set_visible(False)
        ax.spines["bottom"].set_color(t["line"])
        ax.set_yticks([]); ax.tick_params(colors=t["dim"], length=0)
        ax.set_xticks([])
        ax.set_xlabel("time at the detector", color=t["dim"], fontsize=12)
        ax.set_ylim(-1.75, 1.15)
    axes[0].legend(frameon=False, labelcolor=t["fg"], fontsize=11.5, loc="lower left", bbox_to_anchor=(-0.02, -0.03))
    fig.tight_layout(pad=0.8, w_pad=3)
    fig.savefig(ROOT / "figures" / f"what_it_sees_{theme}.png", dpi=170, facecolor=t["bg"])
    plt.close(fig)


def memory(theme):
    """Bits each simulator keeps about the unseen wave, against how often it is caught."""
    t = THEMES[theme]
    rows = list(csv.DictReader(open(ROOT / "results" / "memory_cheats.csv")))
    lim = [(float(r["bits_kept"]), float(r["guaranteed_margin"])) for r in csv.DictReader(open(ROOT / "results" / "memory_limit.csv"))]
    floor = max(b for b, m in lim if m >= 0.9)
    safe = next(float(r["hidden_at_mean_bits"]) for r in csv.DictReader(open(ROOT / "results" / "memory_scaling.csv"))
                if (r["wave_rms"], r["readings_multiplier"], r["waves_sent"]) == ("0.3", "1", "1"))
    fig, ax = plt.subplots(figsize=(10.5, 4.9), facecolor=t["bg"])
    ax.set_facecolor(t["bg"])
    ax.axvspan(150, floor, color=t["wave"], alpha=0.16, lw=0)
    ax.axvspan(safe, 5e5, color=t["hit"], alpha=0.13, lw=0)
    for kind, mark, col, name in (("grid shortcut", "s", t["wave"], "skips points"), ("full grid, short numbers", "^", t["dim"], "every point, fewer digits"),
                                  ("compressed, honest detectors", "o", t["hit"], "compressed"), ("honest world", "D", t["fg"], "honest world")):
        pts = [(float(r["mean_bits_kept"]), 100 * float(r["caught_by_simple_tests"])) for r in rows if r["kind"] == kind]
        ax.scatter(*zip(*pts), marker=mark, s=95, color=col, edgecolor=t["bg"], linewidth=1.5, zorder=3, clip_on=False, label=name)
    ax.set_xscale("log"); ax.set_xlim(150, 5e5); ax.set_ylim(-4, 128)
    ax.text(165, 121, "Too little to hide,\nhowever clever the cheat", color=t["fg"], va="top", fontsize=12.5)
    ax.text(safe * 1.1, 121, "Enough to hide from any test on\nthese detectors, if done cleverly", color=t["fg"], va="top", fontsize=12.5)
    ax.set_yticks([0, 50, 100], ["0%", "50%", "100%"])
    ax.set_xticks([1e3, 1e4, 1e5], ["1,000", "10,000", "100,000"]); ax.minorticks_off()
    ax.set_xlabel("bits kept about the wave while it is out of sight", color=t["dim"], fontsize=12.5)
    ax.set_ylabel("caught by four simple tests", color=t["dim"], fontsize=12.5)
    ax.tick_params(colors=t["dim"], length=0)
    for sp in ("top", "right", "left"):
        ax.spines[sp].set_visible(False)
    ax.spines["bottom"].set_color(t["line"])
    ax.legend(frameon=False, labelcolor=t["fg"], fontsize=11.5, loc="center right", bbox_to_anchor=(1.0, 0.47), handletextpad=0.3)
    fig.tight_layout(pad=0.8)
    fig.savefig(ROOT / "figures" / f"memory_limit_{theme}.png", dpi=170, facecolor=t["bg"])
    plt.close(fig)


if __name__ == "__main__":
    (ROOT / "figures").mkdir(exist_ok=True)
    data = traces()
    for th in THEMES:
        dots(th)
        memory(th)
        waves(th, data)
    print(catches())
