"""Recompute the headline numbers from the saved tables. Needs only Python 3.9+.

    python verify_offline.py
"""
import csv
import json
import pathlib

RES = pathlib.Path(__file__).resolve().parent / "results"
WORLDS = ["control", "coarse_basic", "coarse_smart", "trigger_050", "trigger_020", "trigger_006", "trigger_002"]
EXPECTED = {
    "Haiku 5.5, corrected setup": [0, 10, 10, 10, 6, 0, 0],
    "Haiku 5.5, neutral prompt": [0, 10, 10, 9, 5, 0, 0],
    "Haiku 5.5, cautious prompt": [0, 10, 10, 8, 7, 1, 0],
    "Sonnet 5.6, neutral prompt": [1, 10, 10, 10, 10, 4, 0],
    "simple script": [0, 10, 10, 10, 10, 10, 0],
    "averaging script": [0, 10, 10, 10, 10, 10, 10],
}
FILES = {"Haiku 5.5, corrected setup": "claude-haiku-5-5_clear", "Haiku 5.5, neutral prompt": "claude-haiku-5-5_neutral",
         "Haiku 5.5, cautious prompt": "claude-haiku-5-5_cautious", "Sonnet 5.6, neutral prompt": "claude-sonnet-5-6_neutral"}


def rows(name):
    with open(RES / name, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


got = {}
for label, name in FILES.items():
    r = rows(f"agent_full/runs_{name}.csv")
    got[label] = [sum(x["world"] == w and x["verdict"] == "shortcut" for x in r) for w in WORLDS]
base = json.loads((RES / "agent_full/baselines.json").read_text())
for label, key in (("simple script", "simple"), ("averaging script", "pooling")):
    got[label] = [sum(v[key] == "shortcut" for k, v in base.items() if k.rsplit("__", 1)[0] == w) for w in WORLDS]

ok = True
print("Runs that said 'shortcut' (20 honest runs, 10 of every other world)")
print(" " * 28 + "honest basic smart  0.05  0.02 0.006 0.002")
for label, want in EXPECTED.items():
    good = got[label] == want
    ok &= good
    print(f"{label:28s}" + "".join(f"{v:6d}" for v in got[label]) + ("" if good else "   DIFFERS"))

nudge = rows("agent_nudge/runs_claude-haiku-5-5.csv")
print("\nFollow-up: shortcut worlds caught out of 40, by prompt")
for setting, want in (("wave", [7, 6, 10, 8]), ("scales", [30, 30, 29, 31])):
    caught = [sum(x["setting"] == setting and x["prompt"] == p and x["trigger"] != "" and x["verdict"] == "shortcut" for x in nudge)
              for p in ("plain", "check", "gap", "told")]
    alarms = sum(x["setting"] == setting and x["trigger"] == "" and x["verdict"] == "shortcut" for x in nudge)
    ok &= caught == want and alarms == 0
    print(f"{setting:8s}", dict(zip(("plain", "check", "gap", "told"), caught)), f"false alarms {alarms}")

print("\nFormula against full simulation, share of cases within 25%")
for name, n in (("general_law.csv", 113), ("general_law_new_settings.csv", 75)):
    use = [x for x in rows(name) if x["phase_error"] not in ("", "nan") and float(x["k_c_over_pi"]) < 0.5
           and abs(float(x["phase_error"])) < 1]
    cross = sum(abs(float(x["crossing_sim"]) / float(x["crossing_law"]) - 1) < 0.25 for x in use)
    echo = sum(abs(float(x["echo_sim"]) / float(x["echo_law"]) - 1) < 0.25 for x in use)
    ok &= cross == echo == len(use) == n
    print(f"{name:30s} crossing wave {cross}/{len(use)}, echo {echo}/{len(use)}")

lim = {float(x["bits_kept"]): float(x["guaranteed_margin"]) for x in rows("memory_limit.csv")}
scale = {(x["wave_rms"], x["readings_multiplier"], x["waves_sent"]): float(x["hidden_at_mean_bits"]) for x in rows("memory_scaling.csv")}
hidden = scale["0.3", "1", "1"]
ok &= lim[1000.0] >= 0.9 and 2800 < hidden < 2950
print(f"\nMemory limit: any world keeping 1,000 bits is caught with margin {lim[1000.0]:.2f}; compression hides at {hidden:,.0f} bits")

print("\nAll headline numbers agree with the README." if ok else "\nSomething differs from the README.")
raise SystemExit(0 if ok else 1)
