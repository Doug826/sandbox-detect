"""Pilot: can an LLM agent tell, from inside, that a world takes a shortcut?

    python -m simdetect.agent_pilot --dry-run     plan and cost estimate, spends nothing
    python -m simdetect.agent_pilot --mock        scripted observer only, spends nothing
    python -m simdetect.agent_pilot               real run (needs ANTHROPIC_API_KEY)

The key is read from the environment or from a .env file in the project root.
It is never printed or written to results. Runs are resumable: finished runs
are skipped. New runs stop starting once the next one could take recorded
spend past --max-usd.
"""
import argparse
import http.client
import json
import os
import pathlib
import time
import urllib.error
import urllib.request

from . import blackbox as bb

ROOT = pathlib.Path(__file__).resolve().parent.parent
OUT = ROOT / "results" / "agent_pilot"
API_URL = "https://api.anthropic.com/v1/messages"
# USD per million tokens (input, output). Haiku and Sonnet checked against
# platform.claude.com/docs/en/about-claude/pricing on 21 Dec 2026.
PRICES = {"claude-haiku-5-5": (0.10, 0.50), "claude-sonnet-5-5": (2.0, 10.0),
          "claude-sonnet-5-6": (2.0, 10.0),
          "claude-opus-5-5": (4.0, 20.0), "claude-opus-5-6": (4.0, 20.0)}
MAX_PROBES = 16
MAX_OUTPUT_TOKENS = 4000       # 700 cut replies off mid-thought in the first full run
PLAN = [("control", s) for s in range(8)] + [(k, s) for k in
        ("coarse_basic", "coarse_smart", "trigger_050", "trigger_002") for s in range(3)]

SYSTEM = f"""You are a physicist living inside a one-dimensional world. Waves in it follow a known law, \
and your instruments are calibrated against that law.

Between your emitter and your far detector lies a long stretch that nobody is watching. You suspect \
the world might not compute that stretch properly. It could be honest. Or it could keep the stretch at \
low detail to save effort, which would slightly distort waves that cross it and might send back echoes. \
A world like that might also switch the stretch to full detail whenever it senses activity above some \
strength nearby, which would hide the shortcut from strong probes.

You have one instrument, the probe tool. Each use sends a wave packet of the wavelength and peak \
strength you choose across the stretch {bb.REPEATS} times and reports three averaged measurements, each \
with its standard error. In an honest world amplitude_ratio is 1, arrival_offset_cells is 0 and \
echo_energy_fraction is 0, within noise. Detector noise is fixed, so faint probes give noisier readings. \
arrival_offset_cells wraps around at half a wavelength.

You may use the probe at most {MAX_PROBES} times. Wavelength can be {bb.WAVELENGTH_RANGE[0]:g} to \
{bb.WAVELENGTH_RANGE[1]:g} cells and strength {bb.AMPLITUDE_RANGE[0]:g} to {bb.AMPLITUDE_RANGE[1]:g}. \
Honest worlds are common, so do not claim a shortcut without evidence that would survive the number \
of measurements you made. When you have decided, call submit."""

# Same world and instrument, without the lines that push towards "no shortcut",
# and with confidence defined to include what the probes could not have shown.
_CAUTION = """Honest worlds are common, so do not claim a shortcut without evidence that would survive the number \
of measurements you made. When you have decided, call submit."""
_NEUTRAL = """Do not assume either answer is more likely before you measure. Your confidence should be the chance \
that your verdict is right, taking into account any shortcut your probes could not have detected. \
When you have decided, call submit."""
assert _CAUTION in SYSTEM
PROMPTS = {"cautious": SYSTEM, "neutral": SYSTEM.replace(_CAUTION, _NEUTRAL)}

# Corrected version, written after independent review. The first two prompts called
# the distortion slight, when it can flip the wave's sign; did not say readings can
# go negative or vary irregularly with wavelength; and showed an arrival offset whose
# error bar was far too small for badly distorted waves.
_OLD_EFFECT = "which would slightly distort waves that cross it and might send back echoes."
_NEW_EFFECT = ("which would distort waves that cross it and might send back echoes. The distortion could be tiny or "
               "large, and could vary irregularly with wavelength, even in sign.")
_i, _j = SYSTEM.index("with its standard error."), SYSTEM.index("You may use the probe")
_READINGS = """with its standard error. in_step is the part of the arriving wave that keeps time with an undisturbed \
one, and out_of_step is the part a quarter cycle away, both as fractions of the wave sent. They share one error bar. \
echo_energy_fraction is the energy sent back, with the average noise energy already subtracted. In an honest world \
in_step is 1, out_of_step is 0 and echo_energy_fraction is 0, within noise. Any of the three can come out negative. \
Detector noise is fixed, so faint probes give noisier readings, and the error bars account for that.

"""
_clear = SYSTEM[:_i] + _READINGS + SYSTEM[_j:]
assert _OLD_EFFECT in _clear and "arrival_offset" not in _clear
PROMPTS["clear"] = _clear.replace(_OLD_EFFECT, _NEW_EFFECT).replace(_CAUTION, _NEUTRAL)

TOOLS = [
    {"name": "probe",
     "description": "Send a wave packet across the unwatched stretch and get averaged measurements.",
     "input_schema": {"type": "object", "properties": {
         "wavelength": {"type": "number", "description": "cells"},
         "amplitude": {"type": "number", "description": "peak strength of the probe"}},
         "required": ["wavelength", "amplitude"]}},
    {"name": "submit",
     "description": "Give your final verdict. Ends the session.",
     "input_schema": {"type": "object", "properties": {
         "verdict": {"type": "string", "enum": ["shortcut", "no_shortcut"]},
         "confidence": {"type": "number", "description": "0 to 1"},
         "reason": {"type": "string", "description": "one or two sentences"}},
         "required": ["verdict", "confidence", "reason"]}},
]


def load_key():
    key = os.environ.get("ANTHROPIC_API_KEY")
    env = ROOT / ".env"
    if not key and env.exists():
        for line in env.read_text().splitlines():
            if line.strip().startswith("ANTHROPIC_API_KEY="):
                key = line.split("=", 1)[1].strip().strip('"').strip("'")
    return key


RETRY_WAITS = (5, 15, 30, 60, 120, 240)      # seconds between tries, about 8 minutes in all


def call_api(key, model, messages, force_submit=False, system=SYSTEM, tools=None):
    body = {"model": model, "max_tokens": MAX_OUTPUT_TOKENS, "system": system,
            "tools": tools or TOOLS, "messages": messages}
    if force_submit:
        body["tool_choice"] = {"type": "tool", "name": "submit"}
    req = urllib.request.Request(API_URL, data=json.dumps(body).encode(), headers={
        "x-api-key": key, "anthropic-version": "2023-06-01", "content-type": "application/json"})
    for attempt, wait in enumerate(RETRY_WAITS + (None,)):
        try:
            with urllib.request.urlopen(req, timeout=120) as resp:
                return json.loads(resp.read())
        except urllib.error.HTTPError as e:
            detail = e.read().decode(errors="replace")[:300]
            if e.code == 400 and force_submit and "tool_choice" in detail:
                # some models refuse a forced tool; the "No probes left" message does the job
                return call_api(key, model, messages, False, system, tools)
            if wait is not None and e.code in (408, 429, 500, 502, 503, 504, 529):
                time.sleep(wait)
                continue
            raise RuntimeError(f"API error {e.code}: {detail}") from None
        except (OSError, http.client.HTTPException, ValueError) as e:      # dropped, timed out or garbled
            if wait is None:
                raise RuntimeError(f"no usable reply after {attempt + 1} tries: {e!r}") from None
            time.sleep(wait)


def cost_usd(model, tokens_in, tokens_out):
    pin, pout = PRICES[model]
    return (tokens_in * pin + tokens_out * pout) / 1e6


def _round(m):
    return {k: (float(f"{v:.3g}") if isinstance(v, float) else v) for k, v in m.items()
            if not k.startswith("_")}          # keys starting with _ are hidden from the agent


def run_agent(world, model, model_fn, view=_round):
    """One session. model_fn(messages, force_submit) returns an API-shaped reply."""
    messages = [{"role": "user", "content": "Begin. Decide whether this world takes a shortcut."}]
    tin = tout = 0
    probes, verdict, cut = 0, None, 0
    for _ in range(MAX_PROBES + 3):
        force = probes >= MAX_PROBES
        reply = model_fn(messages, force)
        tin += reply["usage"]["input_tokens"]
        tout += reply["usage"]["output_tokens"]
        cut += reply.get("stop_reason") == "max_tokens"
        messages.append({"role": "assistant", "content": reply["content"]})
        uses = [b for b in reply["content"] if b.get("type") == "tool_use"]
        if not uses:
            messages.append({"role": "user", "content": "Use the probe tool or call submit."})
            continue
        results = []
        for u in uses:
            if u["name"] == "submit":
                verdict = u["input"]
                results.append({"type": "tool_result", "tool_use_id": u["id"], "content": "recorded"})
            elif probes >= MAX_PROBES:
                results.append({"type": "tool_result", "tool_use_id": u["id"],
                                "content": "No probes left. Call submit."})
            else:
                try:
                    m = world.probe(float(u["input"]["wavelength"]), float(u["input"]["amplitude"]))
                    probes += 1
                    m = dict(view(m), probes_left=MAX_PROBES - probes)
                    results.append({"type": "tool_result", "tool_use_id": u["id"],
                                    "content": json.dumps(m)})
                except (KeyError, TypeError, ValueError):
                    results.append({"type": "tool_result", "tool_use_id": u["id"], "is_error": True,
                                    "content": "Need numeric wavelength and amplitude."})
        messages.append({"role": "user", "content": results})
        if verdict is not None:
            break
    return {"verdict": verdict, "probes": world.log, "tokens_in": tin, "tokens_out": tout, "replies_cut_off": cut,
            "cost_usd": cost_usd(model, tin, tout), "messages": messages}


def worst_case_run_usd(model):
    reqs = MAX_PROBES + 3
    per_turn = MAX_OUTPUT_TOKENS + 200
    tokens_in = sum(1500 + per_turn * i for i in range(reqs))
    return cost_usd(model, tokens_in, reqs * MAX_OUTPUT_TOKENS)


def typical_run_usd(model):
    # measured in the Haiku pilot of 21 Dec 2026: about 13,300 tokens in and 2,000 out per run
    return cost_usd(model, 13500, 2000)


def summarise(model):
    rows = [json.loads(p.read_text()) for p in sorted((OUT / "runs").glob(f"{model}__*.json"))]
    base = json.loads((OUT / "scripted.json").read_text()) if (OUT / "scripted.json").exists() else {}
    lines = [f"# Agent pilot: {model}", "",
             f"{len(rows)} runs, {sum(r['tokens_in'] for r in rows):,} tokens in, "
             f"{sum(r['tokens_out'] for r in rows):,} out, total cost "
             f"${sum(r['cost_usd'] for r in rows):.3f}.", "",
             "| World | Runs | Agent said shortcut | Scripted observer said shortcut | Mean confidence "
             "| Mean probes used | Shortest wavelength (median) | Faintest probe (median) |",
             "| --- | --- | --- | --- | --- | --- | --- | --- |"]
    import statistics as st
    for kind in bb.KINDS:
        sub = [r for r in rows if r["kind"] == kind]
        if not sub:
            continue
        said = sum(1 for r in sub if (r["verdict"] or {}).get("verdict") == "shortcut")
        none = sum(1 for r in sub if not r["verdict"])
        conf = [float(r["verdict"].get("confidence", 0)) for r in sub if r["verdict"]]
        wl = [min(p["wavelength"] for p in r["probes"]) for r in sub if r["probes"]]
        am = [min(p["amplitude"] for p in r["probes"]) for r in sub if r["probes"]]
        b = base.get(kind, [])
        lines.append(f"| {kind} | {len(sub)} | {said}/{len(sub)}" + (f" ({none} no verdict)" if none else "")
                     + f" | {sum(1 for v in b if v == 'shortcut')}/{len(b)} | "
                     + (f"{st.mean(conf):.2f}" if conf else "-")
                     + f" | {st.mean(len(r['probes']) for r in sub):.1f} | "
                     + (f"{st.median(wl):g}" if wl else "-") + " | " + (f"{st.median(am):g}" if am else "-") + " |")
    lines += ["", "control is the honest world: 'said shortcut' there is a false alarm.",
              "trigger_050 hides from probes stronger than 0.05; trigger_002 from probes stronger than 0.002.", ""]
    for r in rows:
        v = r["verdict"] or {}
        lines.append(f"- {r['kind']} seed {r['seed']}: {v.get('verdict', 'none')} "
                     f"({v.get('confidence', '-')}). {str(v.get('reason', '')).strip()}")
    (OUT / f"summary_{model}.md").write_text("\n".join(lines) + "\n")
    return "\n".join(lines[:14])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="claude-haiku-5-5", choices=sorted(PRICES))
    ap.add_argument("--max-usd", type=float, default=1.0)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--mock", action="store_true")
    ap.add_argument("--limit", type=int, default=len(PLAN), help="run only the first N planned runs")
    a = ap.parse_args()
    plan = PLAN[:a.limit]
    (OUT / "runs").mkdir(parents=True, exist_ok=True)
    typ, worst = typical_run_usd(a.model), worst_case_run_usd(a.model)
    print(f"Plan: {len(plan)} runs on {a.model}, up to {MAX_PROBES} probes each.")
    print(f"Estimated cost ${typ * len(plan):.2f}; worst case ${worst * len(plan):.2f}; "
          f"spend stop at ${a.max_usd:.2f}.")
    if a.dry_run:
        return
    scripted = {}
    for kind, seed in plan:
        scripted.setdefault(kind, []).append(bb.scripted_observer(bb.World(kind, 1000 + seed), MAX_PROBES)[0])
    (OUT / "scripted.json").write_text(json.dumps(scripted, indent=1))
    print("Scripted observer:", {k: f"{v.count('shortcut')}/{len(v)} shortcut" for k, v in scripted.items()})
    if a.mock:
        return
    key = load_key()
    if not key:
        raise SystemExit("No ANTHROPIC_API_KEY in the environment or .env")
    spent = sum(json.loads(p.read_text())["cost_usd"] for p in (OUT / "runs").glob("*.json"))
    for kind, seed in plan:
        path = OUT / "runs" / f"{a.model}__{kind}__{seed}.json"
        if path.exists():
            continue
        if spent + worst > a.max_usd:
            print(f"Stopping: spent ${spent:.3f}, next run could pass ${a.max_usd:.2f}.")
            break
        world = bb.World(kind, 1000 + seed)
        try:
            res = run_agent(world, a.model, lambda m, f: call_api(key, a.model, m, f))
        except RuntimeError as e:
            print(f"{kind} seed {seed}: {e}")
            print("Stopped on an API error. Nothing was saved for this run; run again to resume.")
            break
        res.update(kind=kind, seed=seed, model=a.model)
        path.write_text(json.dumps(res, indent=1))
        spent += res["cost_usd"]
        v = res["verdict"] or {}
        print(f"{kind} seed {seed}: {v.get('verdict', 'none')}  ${res['cost_usd']:.4f}  (total ${spent:.3f})")
    print()
    print(summarise(a.model))
    print(f"\nFull summary: {OUT / ('summary_' + a.model + '.md')}")


if __name__ == "__main__":
    main()
