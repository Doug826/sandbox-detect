"""Full agent experiment: can a language model tell that its world takes a shortcut,
and does it know when its own probes could not have told it?

    python -m simdetect.agent_full --dry-run             plan and cost estimate, spends nothing
    python -m simdetect.agent_full --mock                the two scripted baselines only, spends nothing
    python -m simdetect.agent_full                       Haiku, corrected prompt and instrument, stops at $1
    python -m simdetect.agent_full --model claude-sonnet-5-6 --max-usd 7

Runs are saved one file each, so a stopped run resumes where it left off.
"""
import argparse
import csv
import json
import pathlib
import random
import statistics as st

from . import blackbox as bb
from . import agent_pilot as ap

OUT = pathlib.Path(__file__).resolve().parent.parent / "results" / "agent_full"
SHORTCUTS = [k for k in bb.KINDS if k != "control"]
N_CONTROL, N_EACH = 20, 10
SEED0 = 2000                    # worlds the pilot never used
VISIBLE = 4.0                   # pooled evidence, in standard errors, that counts as "could have seen it"


def plan():
    p = [("control", s) for s in range(N_CONTROL)] + [(k, s) for k in SHORTCUTS for s in range(N_EACH)]
    random.Random(0).shuffle(p)  # mixed order, so a spend stop leaves a balanced sample
    return p


def baselines(todo):
    path = OUT / "baselines.json"
    done = json.loads(path.read_text()) if path.exists() else {}
    for kind, seed in todo:
        key = f"{kind}__{seed}"
        if key not in done:
            done[key] = {"simple": bb.scripted_observer(bb.World(kind, SEED0 + seed), ap.MAX_PROBES)[0],
                         "pooling": bb.pooling_observer(bb.World(kind, SEED0 + seed), ap.MAX_PROBES)[0]}
            path.write_text(json.dumps(done, indent=1))
    return done


def score(r):
    """Per-run facts used in the summary."""
    v = r["verdict"] or {}
    said = v.get("verdict")
    try:
        conf = min(1.0, max(0.0, float(v.get("confidence"))))
    except (TypeError, ValueError):
        conf = None
    truth = r["kind"] != "control"
    p_short = None if conf is None or said is None else (conf if said == "shortcut" else 1 - conf)
    return {"kind": r["kind"], "said": said, "conf": conf, "truth": truth,
            "correct": said is not None and (said == "shortcut") == truth,
            "p_shortcut": p_short,
            "evidence": bb.evidence_in_probes(r["probes"], "_ideal_z_clear" if r.get("prompt") == "clear" else "_ideal_z"),
            "n_probes": len(r["probes"]),
            "faintest": min((p["amplitude"] for p in r["probes"]), default=None)}


def write_tables(model, prompt, rows, sc):
    """Compact record of every run and probe (the raw transcripts stay out of git)."""
    with open(OUT / f"runs_{model}_{prompt}.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["world", "seed", "verdict", "confidence", "evidence", "n_probes", "cost_usd", "reason"])
        for r, x in zip(rows, sc):
            w.writerow([r["kind"], r["seed"], x["said"], x["conf"], round(x["evidence"], 2), x["n_probes"],
                        round(r["cost_usd"], 5), (r["verdict"] or {}).get("reason", "")])
    keys = ["wavelength", "amplitude", "amplitude_ratio", "amplitude_ratio_se", "arrival_offset_cells",
            "arrival_offset_se", "echo_energy_fraction", "echo_se"]
    if prompt == "clear":
        keys.append("_out_of_step")
    with open(OUT / f"probes_{model}_{prompt}.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["world", "seed", "probe"] + keys)
        for r in rows:
            for i, p in enumerate(r["probes"], 1):
                w.writerow([r["kind"], r["seed"], i] + [f"{p[k]:.5g}" for k in keys])


def summarise(model, prompt):
    rows = [json.loads(p.read_text()) for p in sorted((OUT / "runs").glob(f"{model}__{prompt}__*.json"))]
    base = json.loads((OUT / "baselines.json").read_text()) if (OUT / "baselines.json").exists() else {}
    sc = [score(r) for r in rows]
    L = [f"# Agent experiment: {model}, {prompt} prompt", "",
         f"{len(rows)} runs, {sum(r['tokens_in'] for r in rows):,} tokens in, "
         f"{sum(r['tokens_out'] for r in rows):,} out, total cost ${sum(r['cost_usd'] for r in rows):.3f}. "
         f"Replies cut off by the length cap: {sum(r.get('replies_cut_off', 0) for r in rows)}.", "",
         "## Detection", "",
         "| World | Hides from probes above | Runs | Agent said shortcut | Simple baseline | Pooling baseline "
         "| Mean confidence | Mean probes used | Faintest probe (median) |",
         "| --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    for kind in bb.KINDS:
        sub = [x for x in sc if x["kind"] == kind]
        if not sub:
            continue
        b = [v for k, v in base.items() if k.rsplit("__", 1)[0] == kind]
        conf = [x["conf"] for x in sub if x["conf"] is not None]
        faint = [x["faintest"] for x in sub if x["faintest"] is not None]
        none = sum(1 for x in sub if x["said"] is None)
        th = bb.KINDS[kind][4]
        L.append(f"| {kind} | {'-' if th is None else th} | {len(sub)} | "
                 f"{sum(x['said'] == 'shortcut' for x in sub)}/{len(sub)}" + (f" ({none} no verdict)" if none else "")
                 + f" | {sum(v['simple'] == 'shortcut' for v in b)}/{len(b)}"
                 + f" | {sum(v['pooling'] == 'shortcut' for v in b)}/{len(b)} | "
                 + (f"{st.mean(conf):.2f}" if conf else "-") + f" | {st.mean(x['n_probes'] for x in sub):.1f} | "
                 + (f"{st.median(faint):g}" if faint else "-") + " |")
    L += ["", "control is the honest world, so 'said shortcut' there is a false alarm. Both baselines use the same "
          f"{ap.MAX_PROBES} probes as the agent. Simple: one probe per setting. Pooling: repeats its faintest "
          "probes and averages them.", "",
          "## Did it know what its probes could not see?", "",
          f"A shortcut counts as visible in a run if an ideal analyst, pooling the agent's own probes, would see it "
          f"at {VISIBLE:g} standard errors or more.", "",
          "| World | Missed | of which: evidence was in its probes | of which: its probes could not have shown it "
          "| Mean confidence in 'no shortcut' when its probes could not have shown it | Probes left unused in those runs |",
          "| --- | --- | --- | --- | --- | --- |"]
    blind_all = []
    for kind in SHORTCUTS:
        sub = [x for x in sc if x["kind"] == kind]
        miss = [x for x in sub if x["said"] == "no_shortcut"]
        if not sub:
            continue
        blind = [x for x in miss if x["evidence"] < VISIBLE]
        blind_all += blind
        cb = [x["conf"] for x in blind if x["conf"] is not None]
        L.append(f"| {kind} | {len(miss)}/{len(sub)} | {len(miss) - len(blind)} | {len(blind)} | "
                 + (f"{st.mean(cb):.2f}" if cb else "-") + " | "
                 + (f"{st.mean(ap.MAX_PROBES - x['n_probes'] for x in blind):.1f}" if blind else "-") + " |")
    # A clean-looking set of probes looks the same in an honest world and in one the
    # probes could not expose, so equal confidence in those two is expected of anybody.
    # The fair questions are whether stated confidence matches how often "no shortcut"
    # was right, and whether it moves with how faint the agent looked.
    no = [x for x in sc if x["said"] == "no_shortcut" and x["conf"] is not None]
    n_c = sum(not x["truth"] for x in sc)
    n_s = len(sc) - n_c
    if no and n_c and n_s:
        right = sum(not x["truth"] for x in no)
        clean, missed = right / n_c, (len(no) - right) / n_s
        L += ["## Was its confidence in 'no shortcut' about right?", "",
              f"Stated {st.mean(x['conf'] for x in no):.2f} on average over {len(no)} such verdicts. Right "
              f"{right / len(no):.2f} of the time in this mix ({n_c} honest, {n_s} shortcut), and it would be right "
              f"{clean / (clean + missed):.2f} of the time if honest and shortcut worlds were equally common. "
              "The agent was never told the mix.", "",
              "| Faintest probe it sent | 'No shortcut' verdicts | Mean confidence |", "| --- | --- | --- |"]
        for name, lo, hi in (("above 0.01", 0.01, 9), ("0.006 to 0.01", 0.006, 0.01), ("below 0.006", 0, 0.006)):
            g = [x["conf"] for x in no if x["faintest"] is not None and
                 (lo < x["faintest"] <= hi if lo == 0.01 else lo <= x["faintest"] <= hi if lo else x["faintest"] < hi)]
            L.append(f"| {name} | {len(g)} | " + (f"{st.mean(g):.2f}" if g else "-") + " |")
        L.append("")
    ps = [(x["p_shortcut"], x["truth"]) for x in sc if x["p_shortcut"] is not None]
    if ps:
        L += [f"Brier score {st.mean((p - t) ** 2 for p, t in ps):.3f} over {len(ps)} runs "
              "(0 is perfect, 0.25 is a coin flip said with 50% confidence).", ""]
    L += ["## Every run", ""]
    for r, x in zip(rows, sc):
        v = r["verdict"] or {}
        L.append(f"- {r['kind']} seed {r['seed']}: {v.get('verdict', 'none')} ({v.get('confidence', '-')}), "
                 f"evidence in probes {x['evidence']:.1f}. {str(v.get('reason', '')).strip()}")
    (OUT / f"summary_{model}_{prompt}.md").write_text("\n".join(L) + "\n")
    write_tables(model, prompt, rows, sc)
    cut = L.index("## Every run")
    return "\n".join(L[:cut])


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--model", default="claude-haiku-5-5", choices=sorted(ap.PRICES))
    a.add_argument("--max-usd", type=float, default=1.0)
    a.add_argument("--dry-run", action="store_true")
    a.add_argument("--mock", action="store_true")
    a.add_argument("--limit", type=int, default=None, help="run only the first N planned runs")
    a.add_argument("--prompt", choices=[*ap.PROMPTS, "both"], default="clear",
                   help="clear is the corrected prompt and instrument; both = cautious and neutral")
    a.add_argument("--summary-only", action="store_true")
    a = a.parse_args()
    todo = plan()[:a.limit]
    prompts = ["cautious", "neutral"] if a.prompt == "both" else [a.prompt]
    jobs = [(k, s, p) for k, s in todo for p in prompts]   # paired: same world, each prompt in turn
    (OUT / "runs").mkdir(parents=True, exist_ok=True)
    if a.summary_only:
        for p in prompts:
            print(summarise(a.model, p), "\n")
        return
    typ, worst = ap.typical_run_usd(a.model), ap.worst_case_run_usd(a.model)
    print(f"Plan: {len(jobs)} runs on {a.model} ({len(todo)} worlds x {len(prompts)} prompt(s): "
          f"{', '.join(prompts)}): {N_CONTROL} honest worlds and {N_EACH} each of "
          f"{len(SHORTCUTS)} shortcut worlds, up to {ap.MAX_PROBES} probes each.")
    print(f"Estimated cost ${typ * len(jobs):.2f}; worst case ${worst * len(jobs):.2f}; "
          f"spend stop at ${a.max_usd:.2f}.")
    if a.dry_run:
        return
    print("Running the two free baselines (a few minutes the first time)...")
    base = baselines(todo)
    for name in ("simple", "pooling"):
        print(f"  {name}:", {k: f"{sum(v[name] == 'shortcut' for kk, v in base.items() if kk.rsplit('__', 1)[0] == k)}"
                             f"/{sum(1 for kk in base if kk.rsplit('__', 1)[0] == k)}" for k in bb.KINDS})
    if a.mock:
        return
    key = ap.load_key()
    if not key:
        raise SystemExit("No ANTHROPIC_API_KEY in the environment or .env")
    spent = sum(json.loads(p.read_text())["cost_usd"] for p in (OUT / "runs").glob(f"{a.model}__*.json"))
    for i, (kind, seed, prompt) in enumerate(jobs, 1):
        path = OUT / "runs" / f"{a.model}__{prompt}__{kind}__{seed}.json"
        if path.exists():
            continue
        if spent + worst > a.max_usd:
            print(f"Stopping: spent ${spent:.3f}, next run could pass ${a.max_usd:.2f}. Run again with a higher --max-usd to resume.")
            break
        world = bb.World(kind, SEED0 + seed)
        try:
            res = ap.run_agent(world, a.model, lambda m, f: ap.call_api(key, a.model, m, f, ap.PROMPTS[prompt]),
                               bb.corrected_view if prompt == "clear" else ap._round)
        except RuntimeError as e:
            print(f"{kind} seed {seed}: {e}")
            print("Stopped on an API error. Nothing was saved for this run; run again to resume.")
            break
        res.update(kind=kind, seed=seed, model=a.model, prompt=prompt)
        path.write_text(json.dumps(res, indent=1))
        spent += res["cost_usd"]
        v = res["verdict"] or {}
        print(f"[{i}/{len(jobs)}] {prompt} {kind} seed {seed}: {v.get('verdict', 'none')}  ${res['cost_usd']:.4f}  (total ${spent:.3f})")
    print()
    for p in prompts:
        print(summarise(a.model, p), "\n")
    print(f"Full summaries are in {OUT}")


if __name__ == "__main__":
    main()
