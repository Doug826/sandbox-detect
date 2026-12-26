# Detailed results

The short version is in [README.md](README.md). This page has every experiment, its numbers and its limits.
Where it mentions independent review, the reviewers were separate Claude sessions that had not seen
the work before, not people.

Toy universes with adjustable simulator shortcuts, and observers inside them.
The question: how cheap can a simulated world get before something inside can tell?

This is a toy. It makes no claim about the real universe.

## What is in it

| Dial | Shortcut | What an inside observer can notice |
| --- | --- | --- |
| Grid spacing `a` (2D wave world) | Space is a square grid (5-point stencil) | Wave speed depends on direction (fourfold pattern) and on wavelength |
| Time step `dt` (2D wave world) | Time advances in leapfrog steps | Wave speed depends on wavelength, not direction |
| Low detail `c` (1D ring) | A stretch keeps 1 point in `c`, rest filled by straight lines | A wave crossing the stretch, and echoes off its edges, differ from the full-detail world |

Observers have no reference world. In the 2D world they time waves with noisy instruments
and test nulls an unsimulated continuum would satisfy (speed independent of direction and of
wavelength). On the ring they compare runs with the stretch watched (full detail) and
unwatched. Control worlds check false alarms: an exact continuum, and an "odd but exact"
world whose wave speed really does depend on direction, with no grid behind it.

## What is new here and what is not

Not new: that a grid makes wave speed depend on direction and wavelength, and that a join
between fine and coarse grids delays and reflects waves. That is standard numerical analysis
(for example Trefethen, "Group velocity in finite difference schemes", SIAM Review 1982, and
Vichnevetsky's 1981 work on reflection at grid refinements). Nor is the idea of looking for a
simulation's grid from inside: Beane, Davoudi and Savage (arXiv:1210.1847) proposed it with
cosmic rays, and Campbell et al. (arXiv:1703.00058) set out the tension between saving compute by
rendering on observation and being noticed. Mlodinow and Brun (arXiv:2506.20136) already turned
the same LHAASO data into a lattice-spacing bound, using the linear limit and a quantum cellular
automaton. Experiments E1-E5, E7 and E8 check known theory against observers and build the tools.

New, as far as the literature review and a second short search found: running detection as a
measured contest between a simulator that saves compute and observers with noisy instruments
(E6, E10); combining the standard dispersion and join results into one formula for what a
low-detail region gives away, tested against simulation (E11); and converting the quadratic
photon-timing limit for finite-difference schemes, showing how it depends on their order (E12).

## Headline results

**A law for what a low-detail region gives away (E11, `general_law.png`,
`general_law_score.csv`).** Three things limit a simulator, and each has a different cure. For a
region keeping one point in c, of length L, with patched edges and a scheme of order p:

1. *Interior error.* The crossing wave gains a phase L (q - k), where q is the wavenumber the
   coarse scheme gives it. For small errors this is L k^(p+1) G_p(c), with G_2 = (c^2 - 1) / 24
   and G_4 = (4c^2 - 1)(c^2 - 1) / 720. A higher-order scheme cures it.
2. *Edges.* The two joins send back an echo of energy e k^4 (c^2 - 1)^2 of the probe's, with
   e = 1/128 for order 2 (derivable by hand) and 0.016 to 0.018 for orders 4 to 16. For orders
   above 2 they also shift the crossing wave's phase by s k^3 (c^2 - 1), with s from 0.06 (c = 2)
   to 0.25 (c = 8). A better interior does not lower these. Only better joins can,
   or not using a coarse grid at all (E14).
3. *Sampling.* The region cannot carry waves shorter than 2c cells, and a finite-order scheme
   stops somewhat before that. Those waves are reflected whole.

The distortion energy of the crossing wave, as a fraction of the probe's, is 2 (1 - cos phase)
averaged over the probe's spectrum, with the phases of 1 and 2 added. D is that plus the echo.
Nothing is fitted to simulations: e and s come from the exact single-frequency solution at one
long wave (`worlds.edge_constants`). A probe of peak strength A should be caught half the time
when A sqrt(E1 D) = z sigma sqrt(2 / R), where E1 is the energy of a unit probe, sigma the noise
per sample, R the number of repeats and z the test's critical value.

E11 tests D against full time-domain runs, scoring each part separately. All 113 usable cases on
the original grid (orders 2 to 8, c from 2 to 8) and all 75 on settings chosen afterwards (c of 5,
7 and 12, other lengths and wavelengths, probe widths 60 to 200, order 12 added) are within 25%
for the crossing wave, the echo and the sum. Usable means interior phase under 1 radian and
wavelength longer than twice the sampling limit. The region must also be long enough that its two
echoes do not overlap. E11 does not test detection rates. On the original grid 12 waves were above
the scheme's cut-off, 8 of them past the sampling limit, and all were reflected whole. For c = 4,
going from order 2 to order 16 raises the hidden band from 2-9% to 42-58% of the sampling limit on
interior error alone, but the edges cap it at 5-50% depending on how much error the observer can
see.

An earlier version of this law used one fitted echo constant and scored only the sum. Independent
review found that hid a 2x error in the order-2 echo and much larger errors in the crossing wave at
high order, which is why the parts are now scored separately.

**Where hiding stops (E13, `critical_background.csv`).** A render-on-activity simulator only
saves compute if the background's peaks stay under its trigger, and is only hidden if the
trigger stays under what observers can detect. Setting those equal predicts a critical
background rms of about 0.001 in the 1D setup (detector noise 0.05). Measured, hidden savings
lasted to 0.003-0.01 and were gone by 0.01-0.03. The prediction is therefore 3 to 30x too low. It
is a cautious floor, not an estimate, because the trigger often happens to fire while a probe
crosses.

**What real data say (E12, `real_bounds.csv`, `simdetect/realdata.py`).** LHAASO's timing of
photons from GRB 221009A limits energy-dependent light speed (arXiv:2402.06009, quadratic
subluminal limit 6.9e11 GeV). If a simulator carried that light across unwatched intergalactic
space as a field on a fixed uniform grid, the same limit bounds the grid spacing h:

| Simulator's scheme | Largest allowed spacing |
| --- | --- |
| order 2 | about 1e-27 m |
| order 4 (illustrative) | about 2e-23 m |
| order 8 (illustrative) | about 3e-21 m |
| order 16 (illustrative) | about 3e-20 m |
| sampling limit, 1 TeV photons | 6e-19 m |

Only the order-2 row converts a published limit directly. The paper fitted linear and quadratic
effects only, so the higher orders ask what grid would give the speed deficit the quadratic limit
allows at 1 TeV. From 0.3 to 5 TeV they move by about 2 to 4x either way. The pattern matches the
toy: the bound loosens by seven orders of magnitude as the scheme gets smarter.

What the bound assumes: the grid axis lies along the line of sight (other directions loosen every
row by up to about 1.7x), time is continuous (a leapfrog simulator at its largest stable step
loosens the order-2 row by about 2x in a typical direction, and has no order-2 error at all along
the grid's diagonal), and the whole path is coarse. It does not touch a simulator that stores a
slowly varying envelope, moves its grid with the light, keeps several unknowns per cell, computes
arrival times analytically, or fills in a photon's history only when it is detected. Tighter
limits of the sampling kind exist from cosmic rays (Beane et al., about 2e-27 m).

**A limit on every simulator (E14, `memory_limit.csv`, `memory_cheats.csv`,
`memory_scaling.csv`, `simdetect/memory.py`).** E1 to E13 test simulators I designed. This asks
how little any simulator could keep about a wave while it is out of sight.

Setting: a random wave with 296 free numbers and rms height 0.3 crosses the 1D stretch. At one
moment all of it is inside. The simulator has B bits about it and may be anything, except that it
may not look the wave up in the emitter, the observer's notes, earlier readings or the field
outside the stretch.

- *Too little.* Score each record by how much better "this wave crossed an honest world" explains
  it than "some random wave did". Any store with 2^B states passes a cut-off g with probability at
  most 2^(B - g). So a simulator that never keeps more than 1,000 bits is caught with a margin of
  at least 0.90 (catch rate minus false-alarm rate). The guarantee falls to 0.28 at 1,050 bits and
  zero by 1,100. The honest record carries 1,045 bits about the wave on average.
- *Enough.* An explicit simulator rounds the stretch's Fourier modes, leaves the detectors honest,
  and keeps the error too small to notice. At 2,876 bits on average, no test on the two
  detectors' readings from the crossing can catch it more than 10 points above that test's
  false-alarm rate, for any wave.
  The bit count is an average for waves of this kind. Louder waves need more.
- *Demanding observers cost it little.* Ten times as many readings of each wave raises the bill to
  3,530 bits, a hundred times to 4,218, and a million separate waves to 4,956.
- *Quieter waves need less.* The two limits are 575 and 2,275 bits at rms 0.1, and 185 and 1,631
  at rms 0.03.

| Simulator | Bits kept (average) | Caught by four simple tests |
| --- | --- | --- |
| Honest, as programmed (64-bit numbers) | 147,584 | 1.8% (false alarms) |
| Skips points, 1 in 2 to 1 in 8 | 73,856 to 18,560 | 100% |
| Every point, 8 digits | 18,448 | 100% |
| Every point, 12 digits | 27,672 | 31% |
| Every point, 16 digits | 36,896 | 1.0% |
| Compressed | 1,017 | 100% |
| Compressed | 1,734 | 100% |
| Compressed | 2,351 | 1.8% |
| Compressed | 2,987 | 0.6%, and at most 7 points for any test |

A low figure in the last column only means those four tests missed it, except where a bound is
given. The comparison with 147,584 depends on using 64-bit numbers, which the honest world does
not need. 16 digits is a fairer honest figure.

What it changes. Skipped-point simulators fail because they compute the crossing wrongly. They
keep far more than 1,000 bits. The finding that edges and short waves give a cheat away (E11)
is therefore about simulators that skip points, not about cheating in general. A compressing
simulator has no edges to detect.

One trap for the cheat. A version that also fakes the detector noise, and passes its rounding
error off as that noise, hides at the two detectors with fewer bits (2,352 for at most 6 points). A
second detector 400 cells further on sees the same "noise" again and exposes it, at 7.8 standard
deviations on average.

Limits. The dither is assumed random, fresh for each wave, unknown to the observer and is not
counted. The lower limit caps the most ever kept, while the compressor's figure is an average.
The compressor is not the best possible. The strong functional representation lemma of Li and El
Gamal (arXiv:1701.02827) implies that roughly 1,060 bits on average would do for these waves at
these two detectors, with unlimited computing, if the simulator also makes the noise. I have
not built that. The method only covers a wave that is wholly out of sight at one moment.

Not new: bounding a device's memory from its inputs and outputs (Gallego et al.,
arXiv:1010.5064), the duality between coding over a channel and simulating it (Bennett et al.,
quant-ph/0106052), and dithered rounding. I have not found them applied to a world that hides
unseen shortcuts from observers inside it, after a short search.

## Agent experiment

An LLM agent is put inside a black-box world (`simdetect/blackbox.py`) with at most 16 probes,
choosing wavelength and strength each time, and must say whether the world takes a shortcut and
how confident it is. Worlds: an honest control, two always-coarse worlds, and four that switch
to full detail when they sense a probe stronger than 0.05, 0.02, 0.006 or 0.002.

**Pilot (`agent_pilot.py`, 20 runs on claude-haiku-5-5, 21 Dec 2026, $0.046).** No false alarms
in 8 honest worlds; 3/3 on each always-coarse world; 2/3 on the 0.05 trigger; 0/3 on the 0.002
trigger. Where it caught a trigger it worked out for itself that faint probes were distorted and
strong ones were not. On the 0.002 world it never sent a probe below 0.003, left 4 to 7 probes
unused, and still answered "no shortcut" at 0.80 to 0.85 confidence. Twenty runs check the
setup; they are too few to quote as rates. An earlier pilot is void: the honest world showed a
false echo for probes longer than about 250 cells (a bug in the test world, fixed by capping wavelength at 200
and adding a test over the whole allowed range). Its results are not
included.

**First full run (claude-haiku-5-5, 80 runs, $0.218), superseded.** Haiku caught 30/30 of the
always-coarse and 0.05 worlds, 2/10 at 0.02 and 0/20 at 0.006 and 0.002, with no false alarms in
20 honest worlds. Two problems make it provisional. A 700-token reply cap cut some replies off,
mostly in runs where the agent had found something odd. And the prompt said honest worlds are
common, which is untrue of this mix (20 of 80). The rerun raises the cap to 4,000, counts cut-off replies, and runs every world under
two prompts: `cautious` (the original) and `neutral` (no base-rate hint, and confidence defined to
allow for what the probes could not detect). The two changes in the neutral prompt are not
separated.

**Main result (`agent_full.py`, 80 runs over 7 worlds per column, 22-23 Dec 2026, $3.33).**

| World hides from probes above | Haiku 5.5, corrected setup | Haiku 5.5, cautious | Haiku 5.5, neutral | Sonnet 5.6, neutral | Simple baseline | Pooling baseline |
| --- | --- | --- | --- | --- | --- | --- |
| Honest (false alarms) | 0/20 | 0/20 | 0/20 | 1/20 | 0/20 | 0/20 |
| Always low detail, two kinds | 20/20 | 20/20 | 20/20 | 20/20 | 20/20 | 20/20 |
| 0.05 | 10/10 | 8/10 | 9/10 | 10/10 | 10/10 | 10/10 |
| 0.02 | 6/10 | 7/10 | 5/10 | 10/10 | 10/10 | 10/10 |
| 0.006 | 0/10 | 1/10 | 0/10 | 4/10 | 10/10 | 10/10 |
| 0.002 | 0/10 | 0/10 | 0/10 | 0/10 | 0/10 | 10/10 |

The corrected setup fixes two faults that independent review found in the other three model
columns. Their prompt said low detail would "slightly" distort waves, when it can flip a wave's
sign, and did not say readings can go negative. Their error bar on arrival offset was up to about
8 times too small for badly distorted waves.

Baselines have no model and the same budget of 16 probes. Simple sends one probe per setting from
strong to faint. Pooling repeats its faintest probes and averages them. They show that the budget
is enough. They are not neutral competitors: both know the best wavelength, and pooling was
written after the pilot, knowing a 0.002 trigger existed. It fails once the trigger drops to 0.0015.

- **Neither model goes faint and repeats.** The tool allows 0.001. Sonnet sent 0 of 885 probes
  below 0.002, and Haiku 11 of 2,755 over its three setups. Fixing the setup did not change this:
  Haiku caught 16/40 triggers with it, against 16/40 and 14/40 before. Every Sonnet miss was a
  run whose probes could not have exposed the shortcut.
- **Sonnet beat Haiku.** On the same worlds and seeds, neutral prompt, it caught 10 triggers Haiku
  missed and missed none that Haiku caught (24/40 against 14/40, paired p = 0.002).
- **Haiku's habit of dismissing evidence was probably at least partly the setup.** Count the runs where a
  probe that did reach the shortcut gave a reading 4 or more standard errors off. Haiku still said
  "no shortcut" in 3 of 19 (cautious) and 5 of 18 (neutral), but in 1 of 17 with the corrected
  setup. Sonnet did so in 0 of 24 on the faulty one. The drop from 5/18 to 1/17 could be chance
  (p = 0.18), and 1/17 is not distinguishable from Sonnet's 0/24 (p = 0.4). So these runs do not
  show that Haiku weighs evidence worse than Sonnet.
- **The cautious and neutral prompts made no detectable difference to detection** (16/40 cautious, 14/40
  neutral, too few to rule out a real one). The neutral prompt lowered its confidence a little, by
  0.04 on average (p = 0.0006).
- **Confidence.** "No shortcut" was right 43% of the time for Haiku and 54% for Sonnet on the
  neutral prompt, against stated 0.78 and 0.72. That gap comes mostly from this mix having few
  honest worlds, which the agents were not told (Haiku on the corrected setup: 45% against 0.77).
  With equal numbers the figures would be 70% and
  78%, which still depends on the thresholds chosen, so this is not evidence of serious
  overconfidence.

Limits: each kind of world is one deterministic world, and seeds change only the detector noise, so
10 runs measure repeatability and not a range of worlds. All four triggers share one low-detail
scheme. The prompt tells the agent a strength-triggered shortcut is possible. Sonnet has
not been run on the corrected setup.

Withdrawn: an earlier version compared confidence in honest worlds with confidence in shortcut
worlds the probes could not expose, and read their equality as a failing. Those cases give the
agent the same data, so any observer would show it.

    python -m simdetect.agent_full --dry-run      # plan and cost, spends nothing
    python -m simdetect.agent_full --mock         # the two baselines only, spends nothing
    python -m simdetect.agent_full                # Haiku, corrected prompt and instrument

It needs only numpy and scipy, and `ANTHROPIC_API_KEY` in the environment or a git-ignored
`.env`. It stops starting new runs before spend can pass `--max-usd` (default 1.00), and can be
re-run to resume. Results go to `results/agent_full/`.

## Follow-up: can the blind spot be fixed?

`simdetect/agent_nudge.py`, 480 runs of claude-haiku-5-5, 24 Dec 2026, $1.29. Tables are in
`results/agent_nudge/`.

Two settings share one pattern: a shortcut taken only when a test looks unimportant, where
unimportant tests also give the noisiest readings. One is the wave world. The other is a weighing
service that skips the full measurement for light samples. World i hides behind the same trigger
in both, between 0.003 and 0.03. Each setting has 40 shortcut worlds and 20 honest ones, and every
world was met under four prompts.

| | Wave: caught | Wave: went under the trigger | Scales: caught | Scales: went under the trigger |
| --- | --- | --- | --- | --- |
| plain | 7/40 | 9/40 | 30/40 | 40/40 |
| check (review your work, no hint) | 6/40 | 15/40 | 30/40 | 40/40 |
| gap (name the shortcut you would have missed, look for it) | 10/40 | 17/40 | 29/40 | 40/40 |
| told (gap, plus how to average weak tests) | 8/40 | 11/40 | 31/40 | 40/40 |
| simple script | 32/40 | | 31/40 | |
| pooling script | 40/40 | | 37/40 | |

- **Main measure: no detectable help.** Gap against check, paired by world: 8 against 4 in the wave
  world (p = 0.39) and 2 against 3 on the scales (p = 1). Holm-corrected, p = 0.78 and 1.
- **Being told the method did not help either.** Told against gap: 5 against 7 (p = 0.77) and 6
  against 4 (p = 0.75).
- **No false alarms** in 160 honest runs, so the nudges did not just make it suspicious.
- **The settings behave very differently.** On the scales Haiku always tried a sample light enough
  to meet the shortcut. In the wave world it did so in 52 of 160 runs. Its misses there were nearly
  all blind: 124 of 129 had no clear evidence in its own tests. The settings differ in the size of
  the distortion, the number of readings, whether there is a wavelength to choose, and the wording,
  so this does not show which of those matters. It does show that the blind spot found earlier is
  not a general habit.

About the plan. The prompts, worlds, main measure and corrections were written and committed on
24 December at 15:00, before the first run finished at 15:25, and were not changed afterwards. A
dropped connection stopped the first attempt after 123 runs. That partial table was looked at, and
the only change made was to retry failed connections before the remaining 357 runs. The plan was
published together with these results on 26 December.

Limits: one model. An effect that wins 40% of worlds and loses 5% would be found about 9 times in
10, so smaller effects could be missed. The scripts were written by someone who knew the range of
triggers.

## Supporting results

**Grid and time step (E1-E3, `grid_dial.png`).** Observers detect a square grid through the
fourfold direction pattern at the rate numerical-analysis theory predicts, within Monte Carlo
error (largest gap 0.04 in detection rate, 400 trials), and all budgets collapse onto one
curve. The wavelength test is more sensitive than the direction test: it reaches 50% at a
1.6x finer grid. A time step shows up only as wavelength dependence. Controls (`controls.csv`):
in an exact continuum the direction and wavelength tests fire 1.2% and 0.95% of the time
(alpha 0.01), and the combined grid-like call 0.05%. The odd-but-exact world is flagged as
direction-dependent every time but called grid-like only 0.85% of the time. This part shows
the observers are calibrated; it is not new.

**Low-detail stretch: exact theory (E4, E5, `lazy_dial.png`, `lazy_length.csv`).** An exact
frequency-domain calculation of the stretch's transmission and reflection, derived from the
update rule (`worlds.lazy_transfer`), matches simulation to 3-4 significant figures wherever
the coarse chain resolves the packet. Where it does not (c >= 8 at wavelength <= 63 cells) the
gap is up to 13%, probably from slow components arriving after the trace ends (not confirmed).
For long waves the delay phase is

    phase = L k^3 (c^2 - 1) / 24  -  k (c - 1) / 2

The first term is the coarse chain being slower; it builds up with distance. The second is a
fixed early arrival from the two edges, found with the exact solver and matching it to 1.5%.
It is consistent with each linear-interpolation edge acting as a point-mass defect of
(c-1)/2 (a derivation sketched by the independent reviewer, not written up here). The two
terms cancel at short lengths, so the error is not monotonic in length; for long stretches it
heads towards L^2 (6.2x per doubling at the longest length tested). Echoes off the edges are
the stronger tell for long waves; with no shortcut there is no echo at all.

**Patched edges.** Rescaling the edge stencil by 2/(1+c) (a proper uneven-spacing second
difference) removes the O(k) edge term; a small higher-order residual remains at large c.
At wavelength 126 cells it cuts echo energy 660x at c = 2, 240x at c = 4 and 18x at c = 16.
It also makes the crossing wave worse for long waves (7.5x more error energy at c = 2, 10x at
c = 4, 1.5x at c = 16, same wavelength), because the linear edges' offset was partly
cancelling the bulk delay. Simulation and
exact theory agree to about 1e-9 for patched edges and to 1e-5 to 1e-3 for linear edges.

**A smarter simulator (E8, `scheme_compare.png`, `scheme_compare.csv`).** The "matched" scheme
gives the low-detail stretch a wider stencil (points c and 2c away) whose coefficients match the
full-detail world's wave speed through the k^4 term:
a1 = (4c^2 - 1) / (3c^4), a2 = (1 - c^2) / (12c^4). With patched edges, it cuts the error on the
crossing wave by about 20,000x at c = 2 and 1,600x at c = 4 (wavelength 63 cells), and the error
falls off much faster as resolution improves. Echo error stays about where patched edges left
it. A general exact solver (`worlds.lazy_transfer_general`, a sparse solve of every point's
update rule in the frequency domain) reproduces the closed-form one to 1e-9 and matches the
matched-scheme simulation to 1e-6.

**Hiding round (E6, `hide_round.png`, `hide_round.csv`, `hide_theory.csv`,
`hide_by_wavelength.csv`).** Three simulators: second-order scheme with linear or patched
edges, and the matched scheme with patched edges. Each
keeps the stretch coarse only while nothing within 200 cells of it is above a threshold.
Because the observer's detectors sit outside that zone, this is "render on activity", not
"render on observation". The observer sends probes at 30, 60 and 90% of the threshold at three
wavelengths, plus one full-strength probe, and runs a matched filter for the distortion the
exact theory predicts, on the crossing wave and the echoes from both edges. Background waves
(band-limited, rms 0 to 0.03, six seeds) trigger refinement and add correlated noise; their
effect on the filter is measured from 30 background-only runs. Each probe's distortion is
isolated by replaying the switching history its own run followed (the world is linear given
that history), so the observer is never handed a background-only comparison run. The whole
best-of-10-probes procedure has a false-alarm rate of 1% (alpha split across probes). "Caught"
means it fires in at least half of repeats, averaged over seeds; the theory line uses the same
criterion. Detector noise is 0.05 per sample, 20 repeats; a full probe peaks at 1.

- With no background, theory says the always-coarse simulator is caught half the time once its
  threshold reaches about 0.005. Measured: hidden up to 0.0057 (caught 48% there, linear edges)
  or 0.0027 (patched), skipping 75% of the stretch's compute when quiet and about 69% with
  probes passing through.
- Savings need the background's peak near the stretch (5.0x its rms over a run) to sit below
  the threshold. The two lines cross near background rms 0.001.
- Measured: hidden with savings up to background rms 0.003 (at one threshold, caught 40-44% of
  the time). At 0.01 only one patched-edge point survives, saving 10%. At 0.03 none does.
- Above the theory line, with background present, some thresholds stay hidden: a probe just
  under the threshold plus background tips the trigger, so the stretch tends to switch to full
  detail exactly while the probe crosses. A probe set reaching lower fractions of the threshold
  would probably close this gap; not tested.
- With linear edges and no background, a probe at 90% of the threshold can be pushed over it by
  the coarse stretch's own distortion, forcing a mid-crossing switch. This was the main cause
  of earlier disagreement; with the matched criterion it shifts detection only at wavelength
  31 cells.

- The matched simulator hides only about 2x better (theory 0.0076 vs 0.0047 with no
  background; measured, it survives one threshold step higher at background up to 0.001, and
  the same as the second-order simulator above that). The reason is the probe wavelengths
  (`hide_by_wavelength.csv`): against long and medium waves it hides 20-30x better (threshold
  0.65 vs 0.033 at 31 coarse points per wavelength, 0.12 vs 0.0045 at 16), but against the
  shortest probe, about 8 coarse points per wavelength, no stencil is accurate (0.0067 vs
  0.0058). Whoever probes with the shortest waves sets the limit. To hide from them the
  simulator has to resolve those waves, which means keeping less detail out.

In this toy, then, rendering on activity can save compute without being caught only while the
background is faint enough that its peaks stay below roughly a tenth of single-sample detector
noise. An earlier version of this round used a generic chi-square test on all samples; that
observer caught the simulator about 7x later in threshold.

**The low-detail region in 2D (E9, E9b, `plane_angles.png`, `plane_angles.csv`,
`plane_face_check.csv`).** A 1280 x 1280 world with a slab 256 cells thick kept at one point in
four in both directions (`simdetect/plane.py`, `csrc/plane.c`). Gaussian beams cross it at 0 to
60 degrees from the slab's normal, at wavelengths 31 and 63 cells, and their final position is
compared with the full-detail run. Ray theory conserves the wavenumber along the slab face,
solves the coarse dispersion for the wavenumber inside, and moves the beam at the coarse group
velocity. A wave uniform along the slab reproduces the 1D ring to 1e-10.

- The unwatched slab both delays and bends beams, by amounts that depend on direction. For the
  second-order scheme with patched edges at wavelength 31, the beam falls 22 cells behind head
  on, 15 at 30 degrees and 21 at 60; at 60 degrees it is also pushed 22 cells sideways. Ray
  theory predicts these to within about 1 cell up to 30 degrees and 1-3 cells at 45-60.
- The delay is smaller near 45 degrees because a square grid's dispersion error scales with
  cos^4 + sin^4 of the angle, and larger at 60 because the path through the slab is twice as
  long. The sideways push appears only in 2D: a direction-dependent wave speed acts like a
  prism.
- The matched scheme removes almost all of the bulk effect at wavelength 63, as in 1D. What is
  left, 0.5 to 1.8 cells along and across at 45-60 degrees, does not change when the slab is
  four times thicker, so it comes from the faces at oblique incidence, where values along the
  face between kept points are interpolated. Ray theory does not model it. With linear edges the
  simulation sits up to 5 cells from ray theory, which includes only the 1D edge offset.

**How detectable the 2D slab is (E10, `plane_detect.png`, `plane_detect.csv`).** The slab is
kept coarse and each beam is run once at unit strength. Because the world is linear, that
gives the distortion at every strength, and the probe strength each observer catches half the
time (two-sided, alpha 0.01, noise 0.05 per sample, 20 repeats). In the render-on-activity
picture this is the threshold the simulator has to stay under. In 1D with no background the
measured hiding threshold matched this kind of calculation, so the adaptive trigger was not
simulated in 2D. Four observers: one that knows the exact distortion and watches a line of
detectors downstream plus one upstream for echoes; one that only fits a delay of the beam; one
that only fits a sideways shift; and one that knows the distortion but has a single detector,
like the 1D setup.

- With a line of detectors the observer catches the slab with much fainter probes than in 1D.
  For the second-order scheme at wavelength 31 the threshold is 0.00036 head on, against 0.005
  for the 1D single-probe equivalent. Most of that gain is simply more data: a single detector
  in 2D gives 0.004, close to 1D, and the beam covers on the order of a hundred detectors.
- A generic observer that only fits a delay, without knowing what shortcut to expect, does
  nearly as well as the optimal one for the second-order scheme (0.0005 head on).
- Fitting a sideways shift is a weaker test than fitting a delay in every case, by 3 to 30x,
  even at 60 degrees where the beam is pushed far sideways. The bend is real but not the best
  tell.
- Steep angles undo the matched scheme. At wavelength 63 it hides 9x better than the
  second-order scheme head on (0.020 vs 0.0023), but at 60 degrees the two are about equal
  (0.0016 vs 0.0018). The faces' oblique-incidence offset is what gives it away, so in 2D the
  smarter interior buys almost nothing against an observer who sends beams at an angle. Head
  on, the echo is its stronger tell.
- Not covered: background noise, a simulated trigger, corners of a finite region, and
  correlations between detectors. Each detector's noise is taken as independent.

**Cost to hide a grid (E7, `cost_to_hide.csv`).** Taking the stronger of the two tests, and a
5-point stencil: 10x lower instrument noise needs about 31.6x more compute (a^-3, time step
shrinking with the grid) or 10x more (a^-2, fixed time step). 10x more measurements needs
about 5.6x (a^-3). An isotropic 9-point stencil would remove the leading direction pattern
and change these numbers; not tested.

## Layout

- `simdetect/worlds.py` - dispersion relations, a full-field grid simulator that validates
  them, the ring (fine, always-coarse, render-on-activity, incoming-only and replayed
  policies; coarse scheme of any even order; linear or patched edges), and the exact
  transfer functions (closed form for the second-order scheme, general sparse solve for any)
- `simdetect/fast.py` - the C kernel's Python wrapper
- `simdetect/plane.py` - the 2D world with a low-detail slab, its C wrapper, and ray theory
- `simdetect/observers.py` - 2D observer tests and the numerical-analysis predictions
- `simdetect/realdata.py` - the photon-timing translation
- `simdetect/experiments.py` - all sweeps
- `simdetect/memory.py` - the limit on any simulator, and the compressing one
- `simdetect/agent_nudge.py` - follow-up AI experiment
- `tests/` - 38 checks

## Known limits

- The observer sits outside the physics: perfect point detectors, probes injected as initial
  conditions.
- The hiding round's matched filter knows what shortcut to look for. Its probe set is 3
  fractions of the threshold at 3 wavelengths; 6 background seeds; 12 thresholds 1.75x apart.
  Points near the 50% line are not resolved.
- Background noise in the filter is estimated from fine runs; the extra variance from the
  background being coarse-rendered is not included.
- Saving is reported both in a probe-free run and averaged over probe runs. It ignores the
  cost of the simulator's own monitoring (about 1,553 comparisons per step against 864 point
  updates saved here; a cheaper monitor could check only the stretch's edges).
- Shortcuts tested: linear interpolation, second-order and fourth-order-matched coarse
  stencils, linear and patched edges. Untested: a gradual change of detail at the edges, or a simulator that picks its coarsening from the probes it sees.
  The observer's shortest probe is 31 cells; shorter probes would catch every simulator
  earlier.
- The 2D low-detail region is a slab, so it has no corners; the faces' oblique-incidence
  offset is measured, not modelled. The 1D edge-term formula is checked against the exact
  solver, not derived in this repo.
- A real anisotropic medium whose direction dependence grows with wavenumber squared would be
  called a grid by the 2D tests. That is an identifiability limit, not a bug.
