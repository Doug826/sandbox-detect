import json
import functools
import numpy as np
from simdetect import worlds as w, observers as ob


def test_full_field_simulation_matches_dispersion_formula():
    for mode in [(3, 0), (2, 2), (5, 1)]:
        measured, (kx, ky) = w.measure_omega_full_field(48, mode, a=1.0, dt=0.3)
        assert abs(measured - w.omega_grid(kx, ky, 1.0, 0.3)) < 1e-6 * measured


def test_leading_order_grid_anisotropy():
    x = 0.2
    v_axis = w.omega_grid(1.0, 0.0, x)
    v_diag = w.omega_grid(np.sqrt(0.5), np.sqrt(0.5), x)
    # cos(4 theta) is +1 on axis, -1 on diagonal: difference = 2 * amplitude
    assert abs((v_diag - v_axis) / 2 - ob.grid_anisotropy_amplitude(x)) < 0.02 * x**2 / 96


def test_false_alarm_rate_in_exact_world():
    p = ob.power(w.omega_exact, 1.0, 2000, 1e-3, trials=1500, seed=11)
    assert p["anisotropic"] < 0.03 and p["scale_dependent"] < 0.03


def test_odd_exact_world_is_not_called_a_grid():
    fn = functools.partial(w.omega_odd_exact, eps=1e-3)
    p = ob.power(fn, 1.0, 2000, 1e-3, trials=500, seed=5)
    assert p["anisotropic"] > 0.95 and p["grid_like"] < 0.05


def test_power_matches_theory_midrange():
    x, n, s = 0.25, 2000, 1e-3
    p = ob.power(functools.partial(w.omega_grid, a=x), 1.0, n, s, trials=800, seed=2)
    assert abs(p["anisotropic"] - ob.predicted_isotropy_power(x, n // 2, s)) < 0.08


def test_no_shortcut_means_no_difference():
    reg = w.LazyRegion(1600, 288, 1)
    up, now = w.wave_packet(8192, 0.2, 120, 600, 0.5)
    f, _ = w.simulate(up, now, reg, 1500, 0.5, "fine", detectors=(2000,))
    z, _ = w.simulate(up, now, reg, 1500, 0.5, "lazy", detectors=(2000,))
    assert np.allclose(f[2000], z[2000])


def test_exact_transfer_matches_simulation():
    reg = w.LazyRegion(1600, 576, 4)
    d_down = reg.hi + 600
    up, now = w.wave_packet(8192, 0.1, 120, 600, 0.5)
    steps = int((2 * 576 + 1400 + 900) / 0.5)
    f, _ = w.simulate(up, now, reg, steps, 0.5, "fine", detectors=(1200, d_down))
    z, _ = w.simulate(up, now, reg, steps, 0.5, "lazy", detectors=(1200, d_down))
    pd, pu = w.predict_lazy_traces(f[d_down][0], f[1200][0], reg, 1200, 0.5)
    E = np.sum(f[d_down][0] ** 2)
    assert np.sum((pd - z[d_down][0]) ** 2) < 1e-4 * E
    assert np.sum((pu - (z[1200][0] - f[1200][0])) ** 2) < 1e-4 * E


def test_adaptive_with_huge_threshold_equals_lazy_and_tiny_equals_fine():
    reg = w.LazyRegion(1600, 288, 4)
    up, now = w.wave_packet(8192, 0.1, 120, 600, 0.5)
    z, _ = w.simulate(up, now, reg, 3000, 0.5, "lazy", detectors=(2500,))
    a, fr = w.simulate(up, now, reg, 3000, 0.5, "adaptive", theta=1e9, detectors=(2500,))
    assert np.allclose(z[2500], a[2500]) and fr[0] == 1.0
    f, _ = w.simulate(up, now, reg, 3000, 0.5, "fine", detectors=(2500,))
    b, fr = w.simulate(up, now, reg, 3000, 0.5, "adaptive", theta=-1.0, detectors=(2500,))
    assert np.allclose(f[2500], b[2500]) and fr[0] == 0.0


def test_two_term_phase_formula_matches_exact_solver():
    for c, k, L in [(2, 0.05, 768), (4, 0.05, 1536), (3, 0.025, 768)]:
        om = 4 * np.arcsin(np.sin(k / 2) * 0.5)
        T, _ = w.lazy_transfer(om, w.LazyRegion(1600, L, c), 0.5)
        assert abs(np.angle(T) - w.lazy_phase_leading(k, c, L)) < 0.05 * abs(w.lazy_phase_leading(k, c, L)) + 1e-4


def test_c_kernel_matches_numpy():
    from simdetect import fast
    for edges in ("linear", "patched"):
        reg = w.LazyRegion(1600, 288, 4, edges)
        up, now = w.wave_packet(8192, 0.1, 120, 600, 0.5)
        bp, bn = w.background_field(8192, 0.02, 0.5, seed=1)
        for pol, th in [("fine", None), ("lazy", None), ("adaptive", 0.05), ("incoming", 0.05)]:
            a, fa = w.simulate(up + bp, now + bn, reg, 2500, 0.5, pol, theta=th, detectors=(1200, 2500))
            b, fb = fast.simulate(up + bp, now + bn, reg, 2500, 0.5, pol, theta=th, detectors=(1200, 2500))
            for d in (1200, 2500):
                assert np.allclose(a[d], b[d], atol=1e-10)
            assert abs(fa[0] - fb[0]) < 1e-12


def test_packet_peak_equals_amplitude():
    for k0 in (0.05, 0.1, 0.2):
        _, now = w.wave_packet(8192, k0, 120, 600, 0.5, amp=0.3)
        assert abs(np.abs(now).max() - 0.3) < 0.01


def test_c_kernel_matches_numpy_with_many_switches_and_wrap():
    from simdetect import fast
    for edges, lo in (("linear", 1600), ("patched", 100)):
        reg = w.LazyRegion(lo, 240, 3, edges)
        bp, bn = w.background_field(8192, 0.05, 0.5, seed=3)
        for pol in ("adaptive", "incoming"):
            a, fa = w.simulate(bp, bn, reg, 1500, 0.5, pol, theta=0.15, detectors=(50, 3000))
            b, fb = fast.simulate(bp, bn, reg, 1500, 0.5, pol, theta=0.15, detectors=(50, 3000))
            assert 0.1 < fa[0] < 0.9              # genuinely switching
            for d in (50, 3000):
                assert np.allclose(a[d], b[d], atol=1e-10)


def test_schedule_replay_reproduces_adaptive_run_and_is_linear():
    from simdetect import fast
    reg = w.LazyRegion(1600, 288, 4, "patched")
    up, now = w.wave_packet(8192, 0.1, 120, 600, 0.5, 0.01)
    bp, bn = w.background_field(8192, 0.005, 0.5, seed=2)
    tr, _, sch = fast.simulate(up + bp, now + bn, reg, 2500, 0.5, "adaptive", theta=0.02,
                               detectors=(2500,), return_schedule=True)
    rp, _ = fast.simulate(up + bp, now + bn, reg, 2500, 0.5, "scheduled", schedule=sch, detectors=(2500,))
    assert np.allclose(tr[2500], rp[2500])
    p1, _ = fast.simulate(up, now, reg, 2500, 0.5, "scheduled", schedule=sch, detectors=(2500,))
    p2, _ = fast.simulate(bp, bn, reg, 2500, 0.5, "scheduled", schedule=sch, detectors=(2500,))
    assert np.allclose(p1[2500] + p2[2500], tr[2500], atol=1e-12)


def test_general_solver_reproduces_closed_form():
    for edges in ("linear", "patched"):
        reg = w.LazyRegion(1600, 576, 4, edges)
        for k in (0.05, 0.2, 0.6):
            om = 4 * np.arcsin(np.sin(k / 2) * 0.5)
            T1, R1 = w.lazy_transfer(om, reg, 0.5)
            T2, R2 = w.lazy_transfer_general(om, reg, 0.5)
            assert abs(T1 - T2) < 1e-9 and abs(R1 - R2) < 1e-9


def test_matched_scheme_sim_matches_general_solver_and_c():
    from simdetect import fast
    reg = w.LazyRegion(1600, 576, 4, "patched", "matched")
    d_down = reg.hi + 600
    up, now = w.wave_packet(8192, 0.1, 120, 600, 0.5)
    steps = int((2 * 576 + 1400 + 900) / 0.5)
    f, _ = fast.simulate(up, now, reg, steps, 0.5, "fine", detectors=(1200, d_down))
    z, _ = fast.simulate(up, now, reg, steps, 0.5, "lazy", detectors=(1200, d_down))
    zn, _ = w.simulate(up, now, reg, steps, 0.5, "lazy", detectors=(1200, d_down))
    assert np.allclose(z[d_down], zn[d_down], atol=1e-10)
    pd, pu = w.predict_lazy_traces(f[d_down][0], f[1200][0], reg, 1200, 0.5)
    E = np.sum(f[d_down][0] ** 2)
    assert np.sum((pd - z[d_down][0]) ** 2) < 1e-6 * E
    assert np.sum((pu - (z[1200][0] - f[1200][0])) ** 2) < 1e-6 * E


def test_plane_c_matches_numpy():
    from simdetect import plane
    rng = np.random.default_rng(0)
    for edges, scheme in (("linear", "second"), ("patched", "matched")):
        slab = plane.Slab(24, 40, 4, edges, scheme)
        n = 96
        bp, bn = plane.beam(n, 0.3, 0.4, (12, 30), 6, 10, 0.5)
        a = plane.run(bp, bn, slab, 60, 0.5)
        b = plane.run_numpy(bp, bn, slab, 60, 0.5)
        assert np.allclose(a[1], b[1], atol=1e-10)


def test_plane_with_uniform_y_reproduces_1d_ring():
    from simdetect import plane, fast
    for edges, scheme in (("linear", "second"), ("patched", "matched")):
        n, lo, L, c = 256, 64, 96, 4
        up1, now1 = w.wave_packet(n, 0.2, 12, 30, 0.5)
        slab = plane.Slab(lo, L, c, edges, scheme)
        a = plane.run(np.repeat(up1[:, None], n, 1), np.repeat(now1[:, None], n, 1), slab, 300, 0.5)
        reg = w.LazyRegion(lo, L, c, edges, scheme)
        tr, _ = fast.simulate(up1, now1, reg, 300, 0.5, "lazy", buffer=10, detectors=tuple(range(n)))
        ring_final = np.array([tr[d][0][-1] for d in range(n)])
        assert np.allclose(a[1][:, 7], ring_final, atol=1e-10)


def test_plane_recording_matches_final_column():
    from simdetect import plane
    slab = plane.Slab(24, 40, 4, "patched", "second")
    bp, bn = plane.beam(96, 0.3, 0.4, (12, 30), 6, 10, 0.5)
    a, b, rd, ru = plane.run(bp, bn, slab, 50, 0.5, record=(80, 10))
    assert np.allclose(rd[-1], b[80]) and np.allclose(ru[-1], b[10])
    assert np.allclose(rd[-2], a[80])


def test_high_order_scheme_c_numpy_and_solver_agree():
    from simdetect import fast
    reg = w.LazyRegion(1600, 576, 4, "patched", "order8")
    assert abs(w.LazyRegion(1600, 576, 4, "patched", "matched").a2 - (1 - 16) / (12 * 256)) < 1e-12
    d_down = reg.hi + 600
    up, now = w.wave_packet(8192, 0.2, 120, 600, 0.5)
    steps = int((2 * 576 + 1400 + 900) / 0.5)
    f, _ = fast.simulate(up, now, reg, steps, 0.5, "fine", detectors=(1200, d_down))
    z, _ = fast.simulate(up, now, reg, steps, 0.5, "lazy", detectors=(1200, d_down))
    zn, _ = w.simulate(up, now, reg, steps, 0.5, "lazy", detectors=(1200, d_down))
    assert np.allclose(z[d_down], zn[d_down], atol=1e-9)
    pd, pu = w.predict_lazy_traces(f[d_down][0], f[1200][0], reg, 1200, 0.5)
    E = np.sum(f[d_down][0] ** 2)
    assert np.sum((pd - z[d_down][0]) ** 2) < 1e-5 * E


def test_bulk_phase_leading_orders():
    k, L = 0.05, 1152
    for c in (2, 4):
        p2 = w.bulk_phase(k, w.LazyRegion(1600, L, c, "patched", "second"))
        assert abs(p2 - L * k**3 * (c**2 - 1) / 24) < 0.03 * abs(p2)
        p4 = w.bulk_phase(k, w.LazyRegion(1600, L, c, "patched", "matched"))
        assert abs(p4 - L * k**5 * (4 * c**2 - 1) * (c**2 - 1) / 720) < 0.05 * abs(p4)


def test_real_bound_second_order_matches_closed_form():
    from simdetect import realdata as rd
    import math
    closed = math.sqrt(12) * rd.HBARC_GEV_M / rd.EQG2_GEV
    for e in (300.0, 5000.0):
        assert abs(rd.spacing_bound(2, e) - closed) < 1e-6 * closed
    assert rd.spacing_bound(4, 1000.0) < rd.spacing_bound(8, 1000.0) < rd.sampling_bound(1000.0)


def test_agent_loop_with_stub_model():
    from simdetect import agent_pilot as ap, blackbox as bb
    calls = {"n": 0}

    def stub(messages, force):
        calls["n"] += 1
        if calls["n"] <= 2:
            content = [{"type": "tool_use", "id": f"t{calls['n']}", "name": "probe",
                        "input": {"wavelength": 30, "amplitude": 1.0}}]
        else:
            content = [{"type": "tool_use", "id": "s", "name": "submit",
                        "input": {"verdict": "shortcut", "confidence": 0.9, "reason": "late"}}]
        return {"content": content, "usage": {"input_tokens": 1000, "output_tokens": 100}}

    res = ap.run_agent(bb.World("coarse_basic", 3), "claude-haiku-5-5", stub)
    assert res["verdict"]["verdict"] == "shortcut" and len(res["probes"]) == 2
    assert abs(res["cost_usd"] - (3000 * 0.10 + 300 * 0.50) / 1e6) < 1e-12
    last = json.loads(res["messages"][2]["content"][0]["content"])
    assert last["probes_left"] == ap.MAX_PROBES - 1 and abs(last["arrival_offset_cells"]) > 0.5


def test_honest_world_reads_as_predicted():
    from simdetect import blackbox as bb
    m = bb.World("control", 5).probe(40, 0.5)
    assert abs(m["amplitude_ratio"] - 1) < 5 * m["amplitude_ratio_se"]
    assert abs(m["arrival_offset_cells"]) < 5 * m["arrival_offset_se"]


def test_honest_world_is_clean_over_the_whole_allowed_range():
    from simdetect import blackbox as bb
    world = bb.World("control", 9)
    lo, hi = bb.WAVELENGTH_RANGE
    for wl in np.linspace(lo, hi, 10):
        m = world.probe(float(wl), 1.0)
        assert abs(m["amplitude_ratio"] - 1) < 4.5 * m["amplitude_ratio_se"]
        assert abs(m["arrival_offset_cells"]) < 4.5 * m["arrival_offset_se"]
        assert abs(m["echo_energy_fraction"]) < 4.5 * m["echo_se"]


def test_agent_never_sees_hidden_fields_and_evidence_measure_works():
    from simdetect import blackbox as bb, agent_pilot as ap
    seen = ap._round(bb.World("control", 1).probe(30, 0.5))
    assert not any(k.startswith("_") for k in seen)
    honest, hidden, found = bb.World("control", 2), bb.World("trigger_020", 2), bb.World("trigger_020", 3)
    for w in (honest, hidden):
        for a in (1.0, 0.3, 0.1):
            w.probe(20, a)
    found.probe(20, 0.01)
    assert bb.evidence_in_probes(honest.log) < 1      # nothing to see
    assert bb.evidence_in_probes(hidden.log) < 1      # shortcut there, but strong probes cannot show it
    assert bb.evidence_in_probes(found.log) > 4       # one faint probe exposes it


def test_pooling_baseline_catches_the_hardest_world_without_false_alarms():
    from simdetect import blackbox as bb
    assert bb.scripted_observer(bb.World("trigger_002", 7))[0] == "no_shortcut"
    assert bb.pooling_observer(bb.World("trigger_002", 7))[0] == "shortcut"
    assert bb.pooling_observer(bb.World("control", 7))[0] == "no_shortcut"


def test_full_experiment_runs_end_to_end_with_a_fake_model(tmp_path, monkeypatch):
    from simdetect import blackbox as bb, agent_pilot as ap, agent_full as af
    import json
    monkeypatch.setattr(af, "OUT", tmp_path)
    (tmp_path / "runs").mkdir()

    def fake(messages, force):          # three strong probes, then a confident "no shortcut"
        n = sum(1 for m in messages if m["role"] == "assistant")
        use = ({"type": "tool_use", "id": f"t{n}", "name": "probe", "input": {"wavelength": 20, "amplitude": 0.5}}
               if n < 3 else {"type": "tool_use", "id": f"t{n}", "name": "submit",
                              "input": {"verdict": "no_shortcut", "confidence": 0.9, "reason": "clean"}})
        return {"content": [use], "usage": {"input_tokens": 10, "output_tokens": 5}}

    for kind in ("control", "trigger_006"):
        res = ap.run_agent(bb.World(kind, 1), "claude-haiku-5-5", fake)
        res.update(kind=kind, seed=0, model="claude-haiku-5-5")
        (tmp_path / "runs" / f"claude-haiku-5-5__neutral__{kind}__0.json").write_text(json.dumps(res))
    text = af.summarise("claude-haiku-5-5", "neutral")
    assert "| trigger_006 | 1/1 | 0 | 1 | 0.90 | 13.0 |" in text      # missed, and could not have seen it
    assert len(af.plan()) == 80 and len(set(af.plan())) == 80


def test_prompts_differ_only_in_the_closing_instruction():
    from simdetect import agent_pilot as ap
    a, b = ap.PROMPTS["cautious"], ap.PROMPTS["neutral"]
    assert "Honest worlds are common" in a and "Honest worlds are common" not in b
    assert a.split("Honest worlds")[0] == b.split("Do not assume")[0]


def test_main_loop_runs_both_prompts_resumes_and_counts_cut_replies(tmp_path, monkeypatch, capsys):
    from simdetect import agent_pilot as ap, agent_full as af
    calls = []

    def fake(key, model, messages, force, system):
        calls.append(system)
        if len(messages) == 1:
            return {"stop_reason": "max_tokens", "content": [{"type": "text", "text": "..."}],
                    "usage": {"input_tokens": 10, "output_tokens": 5}}
        return {"stop_reason": "tool_use", "usage": {"input_tokens": 10, "output_tokens": 5},
                "content": [{"type": "tool_use", "id": "t", "name": "submit",
                             "input": {"verdict": "no_shortcut", "confidence": 0.6, "reason": "x"}}]}

    monkeypatch.setattr(af, "OUT", tmp_path)
    monkeypatch.setattr(ap, "load_key", lambda: "fake")
    monkeypatch.setattr(ap, "call_api", fake)
    monkeypatch.setattr("sys.argv", ["agent_full", "--limit", "2", "--prompt", "both"])
    af.main()
    assert len(list((tmp_path / "runs").glob("*.json"))) == 4 and set(calls) == {ap.PROMPTS["cautious"], ap.PROMPTS["neutral"]}
    assert "cut off by the length cap: 2" in capsys.readouterr().out
    n = len(calls)
    af.main()
    assert len(calls) == n          # finished runs are skipped


def test_forced_submit_falls_back_when_the_model_refuses_it(monkeypatch):
    import io, json, urllib.error
    from simdetect import agent_pilot as ap
    bodies = []

    def fake_open(req, timeout):
        body = json.loads(req.data)
        bodies.append(body)
        if "tool_choice" in body:
            raise urllib.error.HTTPError("u", 400, "bad", {}, io.BytesIO(b"tool_choice not supported with thinking"))
        return io.BytesIO(b'{"ok": 1}')

    monkeypatch.setattr(ap.urllib.request, "urlopen", fake_open)
    assert ap.call_api("k", "claude-sonnet-5-6", [], True, "sys") == {"ok": 1}
    assert len(bodies) == 2 and bodies[1]["system"] == "sys"


def test_law_edge_constant_matches_the_hand_result_for_order_2():
    for c in (2, 4, 8):
        e, s = w.edge_constants(2, c)
        assert abs(e * 128 - 1) < 0.05 and abs(s) < 1e-3


def test_law_predicts_crossing_and_echo_separately_on_an_unseen_case():
    from simdetect import experiments as ex
    r = ex._law_task((6, 5, 500, 0.15, 100))
    assert abs(r[7] / r[9] - 1) < 0.25 and abs(r[8] / r[10] - 1) < 0.25


def test_corrected_instrument_has_honest_error_bars_even_for_badly_distorted_waves():
    from simdetect import blackbox as bb
    for kind, wl, amp in (("trigger_020", 20, 0.01), ("trigger_020", 40, 0.004), ("control", 20, 0.0015)):
        world = bb.World(kind, 3)
        logs = [world.probe(wl, amp) for _ in range(150)]
        for key in ("amplitude_ratio", "_out_of_step"):
            sd = np.std([m[key] for m in logs])
            assert 0.8 < sd / logs[0]["amplitude_ratio_se"] < 1.25
    seen = bb.corrected_view(logs[0])
    assert not any(k.startswith("_") or "offset" in k for k in seen)


def test_clear_prompt_describes_the_corrected_readings():
    from simdetect import agent_pilot as ap
    t = ap.PROMPTS["clear"]
    assert "in_step" in t and "slightly" not in t and "offset" not in t and "Honest worlds are common" not in t


def test_nudge_experiment_end_to_end_with_a_fake_model(tmp_path, monkeypatch, capsys):
    from simdetect import agent_nudge as an, agent_pilot as ap
    monkeypatch.setattr(an, "OUT", tmp_path)
    monkeypatch.setattr(ap, "load_key", lambda: "fake")
    names = set()

    def fake(key, model, messages, force, system, tools):       # goes weak only when nudged
        names.add(tools[0]["name"])
        n = sum(m["role"] == "assistant" for m in messages)
        weak = "hardest for the tests" in system
        if n < 4:
            a = 0.002 if weak else 0.5
            args = {"mass": a} if tools[0]["name"] == "weigh" else {"wavelength": 20, "amplitude": a}
            block = {"type": "tool_use", "id": f"t{n}", "name": tools[0]["name"], "input": args}
        else:
            block = {"type": "tool_use", "id": f"t{n}", "name": "submit",
                     "input": {"verdict": "shortcut" if weak else "no_shortcut", "confidence": 0.7, "reason": "x"}}
        return {"content": [block], "stop_reason": "tool_use", "usage": {"input_tokens": 10, "output_tokens": 5}}

    monkeypatch.setattr(ap, "call_api", fake)
    an.main(["--limit", "8"])
    out = capsys.readouterr().out
    assert "FINISHED: all 32 runs are done" in out and "NOT FINISHED" not in out
    assert len(list((tmp_path / "runs").glob("*.json"))) == 32 and names == {"weigh", "probe"}
    assert "gap against check" in out and "missed 0 that check caught" in out


def test_nudge_plan_is_paired_and_triggers_are_spread():
    from simdetect import agent_nudge as an
    trig = [t for _, _, t in an.plan() if t]
    assert len(an.plan()) == 120 and len(trig) == 80 and min(trig) >= 0.003 and max(trig) <= 0.03
    for setting in an.WORLDS:
        t = an.prompts(setting)
        assert t["gap"].startswith(t["plain"]) and t["told"].startswith(t["gap"]) and t["check"].startswith(t["plain"])
        assert abs(len(t["check"]) - len(t["gap"])) < 30
    by = {s: {i: t for q, i, t in an.plan() if q == s} for s in an.WORLDS}
    assert by["wave"] == by["scales"]


def test_memory_pieces():
    from simdetect import memory as mm
    ch = mm.Channel()
    z = np.random.default_rng(0).standard_normal(len(ch.B))
    prev, now = mm.right_moving(z @ ch.B)
    full, _ = mm._sim.simulate(prev, now, w.LazyRegion(mm.LO, mm.L, 1), int(mm.T_END / mm.DT), mm.DT, "fine", detectors=mm.DETS)
    y = np.concatenate([full[d][0][int(mm.T0 / mm.DT):] for d in mm.DETS])
    assert np.abs(y - z @ ch.H).max() < 1e-9                       # the jump and the step-by-step world agree
    s = z @ ch.prev, z @ ch.now
    assert np.abs(np.array(mm.from_modes(mm.to_modes(*s), *s)) - np.array(s)).max() < 1e-12
    m = ch.guaranteed_catch([0, 0.5 * ch.bits, ch.bits + 100], draws=5000)
    assert m[0] > 0.95 and m[1] > 0.95 and m[2] == 0
    # small errors: the bound follows the fourth-cumulant formula 0.03 f^4 per number
    assert abs(mm.noise_control_kl(0.1, 1000) / (1000 * 0.03 * 1e-4) - 1) < 0.1


def test_api_call_survives_dropped_connections_but_not_a_bad_key(monkeypatch):
    import io, urllib.error
    import pytest
    from simdetect import agent_pilot as ap
    waits, replies = [], [TimeoutError("timed out"), urllib.error.URLError("reset"),
                          urllib.error.HTTPError("u", 529, "busy", {}, io.BytesIO(b"overloaded")), io.BytesIO(b'{"ok": 1}')]

    def fake_open(req, timeout):
        r = replies.pop(0)
        if isinstance(r, Exception):
            raise r
        return r

    monkeypatch.setattr(ap.urllib.request, "urlopen", fake_open)
    monkeypatch.setattr(ap.time, "sleep", waits.append)
    assert ap.call_api("k", "claude-haiku-5-5", []) == {"ok": 1} and waits == [5, 15, 30]
    replies.append(urllib.error.HTTPError("u", 401, "no", {}, io.BytesIO(b"bad key")))
    with pytest.raises(RuntimeError, match="401"):
        ap.call_api("k", "claude-haiku-5-5", [])
