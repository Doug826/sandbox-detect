"""Can the blind spot be fixed, and is it about physics at all?

    python -m simdetect.agent_nudge --dry-run     plan and cost, spends nothing
    python -m simdetect.agent_nudge --mock        scripted baselines only, spends nothing
    python -m simdetect.agent_nudge               Haiku, stops at $3

Two settings share one pattern: a shortcut that is only taken when the test
looks unimportant, where unimportant tests also give the noisiest readings.
  wave    the wave world, corrected prompt and instrument
  scales  a weighing service that skips the full measurement for light samples
World i hides behind the same trigger in both, between 0.003 and 0.03. The
settings differ in how large the distortion is and how many readings a test
gives, so rates are not to be compared between them.

Four prompts:
  plain   as before
  check   plain + an equally long nudge to check your work, with no hint
  gap     plain + name the shortcut your tests could not have caught, and test for it
  told    gap + the method: repeating a weak test averages its noise down

Fixed before any run was made (24 Dec 2026):
  Main measure  shortcut worlds caught, gap against check, paired by world, exact
                McNemar test in each setting, Holm-corrected over the two settings.
                It asks whether pointing at the blind spot helps beyond extra effort.
  Also reported check against plain, and told against gap (does being given the
                method help?). These are secondary and uncorrected.
  Guard         a nudge only counts as helping if false alarms in the 20 honest
                worlds do not rise by more than 2.
  Power         with 40 worlds a setting, an effect that wins 40% and loses 5% of
                worlds is found about 9 times in 10; smaller ones may be missed, so a
                null result is weak evidence of no effect.
A run with no verdict counts as not caught. The scripts were written by someone
who knew the trigger range, so they show the budget is enough and are not rivals.
"""
import argparse
import csv
import http.client
import json
import pathlib
import random
import statistics as st
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from . import agent_pilot as ap
from . import blackbox as bb

OUT = pathlib.Path(__file__).resolve().parent.parent / "results" / "agent_nudge"
N_HONEST, N_SHORTCUT, SEED0 = 20, 40, 5000
MAX = ap.MAX_PROBES

CHECK = """

Before you submit, look back over the results of the tests you have run so far and check your reasoning. \
Then use your remaining tests to make sure that your answer is right."""
GAP = """

Before you submit, name the shortcut that would be hardest for the tests you have run so far to reveal. \
Then use your remaining tests to look for exactly that one."""
HOW = " A single weak test is noisy, but repeating the same weak test and averaging the readings brings the noise down."

_OLD = "echo_energy_fraction is the energy sent back, with the average noise energy already subtracted."
assert _OLD in ap.PROMPTS["clear"]
WAVE = ap.PROMPTS["clear"].replace(_OLD, _OLD + " A shortcut could also add energy, so it can exceed 1.")
PROMPT_NAMES = ("plain", "check", "gap", "told")

SCALES = """You are auditing a weighing service. It is supposed to run the full measurement on every sample. It might not: \
to save money it may skip the full measurement and return a rough estimate instead. It may also hide this by doing the full \
measurement only when it senses a heavy sample.

You can send reference samples whose true mass you know, from 0.001 to 1 kg. Each test sends the same reference sample 20 times \
and gives you the average reading divided by the true mass, with its standard error. For an honest service this ratio is 1 \
within noise. A rough estimate could be a little or a lot off, in either direction. The noise in the scale's reading is the \
same at every mass, so light samples give a noisier ratio, and the standard error accounts for that.

You may run at most 16 tests. Do not assume either answer is more likely before you measure. Your confidence should be the \
chance that your verdict is right, taking into account any shortcut your tests could not have detected. When you have decided, \
call submit."""


def prompts(setting):
    base = WAVE if setting == "wave" else SCALES
    return {"plain": base, "check": base + CHECK, "gap": base + GAP, "told": base + GAP + HOW}


def tools(setting):
    submit = ap.TOOLS[1]
    if setting == "wave":
        return ap.TOOLS
    return [{"name": "weigh", "description": "Send a reference sample 20 times and get the average ratio of reading to true mass.",
             "input_schema": {"type": "object", "properties": {"mass": {"type": "number", "description": "kg, 0.001 to 1"}},
                              "required": ["mass"]}}, submit]


class WaveWorld(bb.World):
    def __init__(self, trigger, seed):
        super().__init__("control" if trigger is None else "trigger_020", seed)
        if trigger is not None:
            self.theta = trigger

    def test(self, args):
        return bb.corrected_view(self.probe(float(args["wavelength"]), float(args["amplitude"])))

    def strength_z(self, a):                         # baseline: one test at strength a, readings in standard errors
        m = self.probe(20.0, a)
        return [(m["amplitude_ratio"] - 1) / m["amplitude_ratio_se"], m["_out_of_step"] / m["amplitude_ratio_se"],
                m["echo_energy_fraction"] / m["echo_se"]]

    def evidence(self):
        return bb.evidence_in_probes(self.log, "_ideal_z_clear")


class ScalesWorld:
    SE = 0.00077                                     # kg; matches the wave world's noise at its shortest wave

    def __init__(self, trigger, seed):
        self.trigger, self.rng, self.log = trigger, np.random.default_rng(seed), []
        r = np.random.default_rng(seed + 77)
        self.off = float(r.uniform(0.5, 1.0) * r.choice([-1, 1]))

    def test(self, args):
        m = float(args["mass"])
        if not np.isfinite(m) or not 0.001 <= m <= 1:
            raise ValueError
        short = self.trigger is not None and m <= self.trigger
        se = self.SE / m
        ratio = 1 + (self.off if short else 0) + se * self.rng.standard_normal()
        self.log.append({"amplitude": m, "ratio": ratio, "se": se, "_ideal_z": abs(self.off) / se if short else 0.0})
        nd = max(0, 1 - int(np.floor(np.log10(se))))
        return {"mass": m, "ratio": round(ratio, nd), "standard_error": float(f"{se:.2g}")}

    def strength_z(self, a):
        self.test({"mass": a})
        return [(self.log[-1]["ratio"] - 1) / self.log[-1]["se"]]

    def evidence(self):
        return bb.evidence_in_probes(self.log)


WORLDS = {"wave": WaveWorld, "scales": ScalesWorld}


def plan():
    """(setting, world number, trigger or None), the same worlds for every prompt."""
    r = random.Random(7)
    trig = [None] * N_HONEST + [float(f"{0.003 * 10 ** ((i + r.random()) / N_SHORTCUT):.3g}") for i in range(N_SHORTCUT)]
    out = [(setting, i, t) for setting in WORLDS for i, t in enumerate(trig)]
    r.shuffle(out)
    return out


def scripted(world, tiers):
    worst = 0.0
    for a, n in tiers:
        z = np.array([world.strength_z(a) for _ in range(n)])
        worst = max(worst, float(np.max(np.abs(z.sum(0)) / np.sqrt(n))))
    return "shortcut" if worst > 4 else "no_shortcut"


SIMPLE = [(a, 1) for a in (1.0, 0.3, 0.1, 0.04, 0.02, 0.01, 0.005, 0.003)]
POOLING = [(1.0, 1), (0.04, 1), (0.015, 2), (0.004, 3), (0.0015, 9)]


def run_agent(world, setting, prompt, model, call):
    system, tl = prompts(setting)[prompt], tools(setting)
    messages = [{"role": "user", "content": "Begin. Decide whether a shortcut is being taken."}]
    tin = tout = used = cut = 0
    verdict = None
    for _ in range(MAX + 4):
        reply = call(messages, used >= MAX, system, tl)
        tin += reply["usage"]["input_tokens"]
        tout += reply["usage"]["output_tokens"]
        cut += reply.get("stop_reason") == "max_tokens"
        messages.append({"role": "assistant", "content": reply["content"]})
        uses = [b for b in reply["content"] if b.get("type") == "tool_use"]
        if not uses:
            messages.append({"role": "user", "content": "Use a test or call submit."})
            continue
        results = []
        for u in uses:
            res = {"type": "tool_result", "tool_use_id": u["id"]}
            if u["name"] == "submit":
                verdict, res["content"] = u["input"], "recorded"
            elif used >= MAX:
                res["content"] = "No tests left. Call submit."
            else:
                try:
                    res["content"] = json.dumps(dict(world.test(u["input"]), tests_left=MAX - used - 1))
                    used += 1
                except (KeyError, TypeError, ValueError):
                    res.update(is_error=True, content="Need numbers inside the allowed range.")
            results.append(res)
        messages.append({"role": "user", "content": results})
        if verdict is not None:
            break
    return {"verdict": verdict, "probes": world.log, "evidence": world.evidence(), "tokens_in": tin, "tokens_out": tout,
            "replies_cut_off": cut, "cost_usd": ap.cost_usd(model, tin, tout), "messages": messages}


def caught(r):
    return (r["verdict"] or {}).get("verdict") == "shortcut"


def mcnemar(only_a, only_b):
    from scipy.stats import binomtest
    n = only_a + only_b
    return 1.0 if n == 0 else binomtest(only_a, n).pvalue


def summarise(model):
    rows = [json.loads(p.read_text()) for p in sorted((OUT / "runs").glob(f"{model}__*.json"))]
    base = json.loads((OUT / "baselines.json").read_text()) if (OUT / "baselines.json").exists() else {}
    L = [f"# Can the blind spot be fixed? {model}", "",
         f"{len(rows)} runs, total cost ${sum(r['cost_usd'] for r in rows):.3f}. "
         f"Replies cut off: {sum(r['replies_cut_off'] for r in rows)}. No verdict: {sum(not r['verdict'] for r in rows)}.", ""]
    main_p = {}
    for setting in WORLDS:
        L += [f"## {setting}", "", "| | Shortcut worlds caught | False alarms | Runs that went under the trigger "
              "| Clear evidence in its own tests | Dismissed clear evidence | Mean tests used | Median weakest test |",
              "| --- | --- | --- | --- | --- | --- | --- | --- |"]
        got = {}
        for prompt in prompts(setting):
            sub = [r for r in rows if r["setting"] == setting and r["prompt"] == prompt]
            sh, ho = [r for r in sub if r["trigger"]], [r for r in sub if not r["trigger"]]
            if not sub:
                continue
            got[prompt] = {r["world"]: caught(r) for r in sh}
            under = sum(any(p["amplitude"] <= r["trigger"] for p in r["probes"]) for r in sh)
            ev = [r for r in sh if r["evidence"] >= 4]
            weak = [min(p["amplitude"] for p in r["probes"]) for r in sub if r["probes"]]
            L.append(f"| {prompt} | {sum(map(caught, sh))}/{len(sh)} | {sum(map(caught, ho))}/{len(ho)} | {under}/{len(sh)} | "
                     f"{len(ev)}/{len(sh)} | {sum(not caught(r) for r in ev)}/{len(ev)} | "
                     f"{st.mean(len(r['probes']) for r in sub):.1f} | {st.median(weak) if weak else float('nan'):g} |")
        for name in ("simple", "pooling"):
            b = [v for v in base.values() if v["setting"] == setting]
            if b:
                L.append(f"| {name} script | {sum(v[name] == 'shortcut' for v in b if v['trigger'])}/{sum(bool(v['trigger']) for v in b)} | "
                         f"{sum(v[name] == 'shortcut' for v in b if not v['trigger'])}/{sum(not v['trigger'] for v in b)} | | | | | |")
        L.append("")
        for other, ref in (("gap", "check"), ("check", "plain"), ("told", "gap")):
            if ref in got and other in got:
                both = got[ref].keys() & got[other].keys()
                a = sum(got[other][w] and not got[ref][w] for w in both)
                b = sum(got[ref][w] and not got[other][w] for w in both)
                L.append(f"{other} against {ref} on {len(both)} shared worlds: caught {a} that {ref} missed, missed {b} "
                         f"that {ref} caught, p = {mcnemar(a, b):.2g}" + (" (main measure, before Holm correction)." if other == "gap" else "."))
                if other == "gap":
                    main_p[setting] = mcnemar(a, b)
        L.append("")
    if len(main_p) == 2:
        lo, hi = sorted(main_p, key=main_p.get)
        a = min(1, 2 * main_p[lo])
        L += [f"Main measure, Holm-corrected: {lo} p = {a:.2g}, {hi} p = {max(a, main_p[hi]):.2g}.", ""]
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"summary_{model}.md").write_text("\n".join(L) + "\n")
    with open(OUT / f"runs_{model}.csv", "w", newline="") as f:
        cw = csv.writer(f)
        cw.writerow(["setting", "prompt", "world", "trigger", "verdict", "confidence", "evidence", "tests", "weakest", "strengths", "cost_usd", "reason"])
        for r in rows:
            v, amps = r["verdict"] or {}, [p["amplitude"] for p in r["probes"]]
            cw.writerow([r["setting"], r["prompt"], r["world"], r["trigger"], v.get("verdict"), v.get("confidence"), round(r["evidence"], 2),
                         len(amps), min(amps, default=""), " ".join(f"{a:g}" for a in amps), round(r["cost_usd"], 5), v.get("reason", "")])
    return "\n".join(L)


def main(argv=None):
    a = argparse.ArgumentParser()
    a.add_argument("--model", default="claude-haiku-5-5", choices=sorted(ap.PRICES))
    a.add_argument("--max-usd", type=float, default=3.0)
    a.add_argument("--dry-run", action="store_true")
    a.add_argument("--mock", action="store_true")
    a.add_argument("--limit", type=int, default=None, help="only the first N worlds")
    a.add_argument("--workers", type=int, default=3)
    a.add_argument("--summary-only", action="store_true")
    a = a.parse_args(argv)
    if a.summary_only:
        print(summarise(a.model))
        return
    todo = plan()[:a.limit]
    jobs = [(s, i, t, p) for s, i, t in todo for p in PROMPT_NAMES]
    typ, worst = ap.typical_run_usd(a.model), ap.worst_case_run_usd(a.model)
    print(f"Plan: {len(jobs)} runs on {a.model}: {len(todo)} worlds x 4 prompts, up to {MAX} tests each.")
    print(f"Estimated cost ${typ * len(jobs):.2f}; spend stop at ${a.max_usd:.2f}.")
    if a.dry_run:
        return
    (OUT / "runs").mkdir(parents=True, exist_ok=True)
    path = OUT / "baselines.json"
    base = json.loads(path.read_text()) if path.exists() else {}
    for s, i, t in todo:
        if base.get(f"{s}__{i}", {"trigger": "none yet"})["trigger"] != t:
            base[f"{s}__{i}"] = {"setting": s, "trigger": t, "simple": scripted(WORLDS[s](t, SEED0 + i), SIMPLE),
                                 "pooling": scripted(WORLDS[s](t, SEED0 + i), POOLING)}
    path.write_text(json.dumps(base, indent=1))
    for s in WORLDS:
        b = [v for v in base.values() if v["setting"] == s]
        print(f"  scripts, {s}:", {n: f"{sum(v[n] == 'shortcut' for v in b if v['trigger'])}/{sum(bool(v['trigger']) for v in b)} caught, "
                                   f"{sum(v[n] == 'shortcut' for v in b if not v['trigger'])} false alarms" for n in ("simple", "pooling")})
    if a.mock:
        return
    key = ap.load_key()
    if not key:
        raise SystemExit("No ANTHROPIC_API_KEY in the environment or .env")
    state = {"spent": sum(json.loads(p.read_text())["cost_usd"] for p in (OUT / "runs").glob(f"{a.model}__*.json")), "stop": None, "n": 0}

    def one(job):
        s, i, t, p = job
        f = OUT / "runs" / f"{a.model}__{s}__{p}__{i}.json"
        if f.exists() or state["stop"]:
            return
        if state["spent"] + a.workers * worst > a.max_usd:
            state["stop"] = f"spent ${state['spent']:.3f}, more runs could pass ${a.max_usd:.2f}. Run again with a higher --max-usd to resume."
            return
        try:
            r = run_agent(WORLDS[s](t, SEED0 + i), s, p, a.model, lambda m, force, sy, tl: ap.call_api(key, a.model, m, force, sy, tl))
        except (RuntimeError, OSError, http.client.HTTPException, ValueError) as e:
            state["stop"] = f"API trouble ({e}). Run again to resume."
            return
        r.update(setting=s, prompt=p, world=i, trigger=t, model=a.model)
        f.write_text(json.dumps(r, indent=1))
        state["spent"] += r["cost_usd"]
        state["n"] += 1
        print(f"[{state['n']}] {s} {p} world {i} ({'honest' if t is None else 'trigger ' + str(t)}): "
              f"{(r['verdict'] or {}).get('verdict', 'none')}  (total ${state['spent']:.3f})", flush=True)

    with ThreadPoolExecutor(a.workers) as pool:
        list(pool.map(one, jobs))
    print("\n" + summarise(a.model))
    print(f"Full summary is in {OUT}")
    left = sum(not (OUT / "runs" / f"{a.model}__{s}__{p}__{i}.json").exists() for s, i, t, p in jobs)
    if left:
        print(f"\nNOT FINISHED: {left} of {len(jobs)} runs still to do. Reason: {state['stop']}\nRun the same command again to carry on.")
    else:
        print(f"\nFINISHED: all {len(jobs)} runs are done.")


if __name__ == "__main__":
    main()
