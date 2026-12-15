# sandbox-detect

Toy universes with adjustable simulator shortcuts, and observers inside them.
The question: how cheap can a simulated world get before something inside can tell?

This is a first version. It makes no claim about the real universe.

## What is in it

One world: a massless wave field (speed 1). Three shortcut dials:

| Dial | Shortcut | What an inside observer could notice |
| --- | --- | --- |
| Grid spacing `a` | Space is a square grid | Wave speed depends on direction (fourfold pattern) and on wavelength |
| Time step `dt` | Time advances in steps | Wave speed depends on wavelength, not direction |
| Rendering on demand `c` | An unwatched stretch keeps 1 point in `c` | A wave crossing the stretch, or echoing off it, differs depending on whether the stretch was watched |

Observers have no reference world. They launch waves, time them with noisy
instruments, and test nulls an unsimulated continuum would satisfy: speed
independent of direction, speed independent of wavelength, and results
independent of whether a region was being watched.

Control worlds check for false alarms: an exact continuum, and an "odd but
exact" world whose wave speed really does depend on direction, with no grid behind it.

## Results so far

**Grid and time step (E1-E3).** Observers detect a square grid through a fourfold direction
pattern in wave speed, at exactly the rate numerical-analysis theory predicts, and all budgets
collapse onto one curve. A time step shows up only as wavelength dependence. Control worlds:
about 1% false alarms in an exact continuum, and an odd-but-exact anisotropic world is flagged
as anisotropic but not as a grid. Nothing new here; it shows the observers are calibrated.

**Rendering on demand (E4, E5).** An exact frequency-domain calculation of the stretch's
transmission and reflection, derived from the update rule, matches the simulation to 3-4
significant figures (`lazy_dial.png`). For long waves, the delay phase is

    phase = L k^3 (c^2 - 1) / 24  -  k (c - 1) / 2

The first term is the coarse stretch being slower, building up with distance. The second is a
fixed early arrival of (c-1)/2 cells from the two edges, identified from the exact solver and
checked to 1.5%, not derived. The edge term explains why the error is not monotonic in path
length (`lazy_length.csv`): at short lengths the two terms cancel. For long paths the bulk term
wins and the error energy grows as L^2. The echo off the edges is the stronger tell for long
waves; in an unshortcut world there is no echo at all.

**Patched edges.** The (c-1)/2 offset comes entirely from the edge points' stencil, which
over-weights the second derivative by (1+c)/2. Rescaling it by 2/(1+c) (a proper uneven-spacing
second difference) removes the offset exactly and cuts the echo 10-100x, leaving only the bulk
slowdown. Simulation and exact theory agree to about 1e-9 for both versions.

**Hiding round (E6, `hide_round.png`, `hide_round.csv`, `hide_theory.csv`).** The simulator
keeps the stretch coarse only while nothing near it is above a threshold. Four simulators:
two triggers (any activity near the stretch; only waves arriving in the buffers) times two
edge stencils. Observers send probes at 30, 60 and 90% of the threshold and at full strength,
at three wavelengths, and watch both the wave that crosses and the echo. Background waves fill
the world (rms 0 to 0.3, three random seeds); they trigger refinement and add noise at the
detectors. Detector noise is 0.05 per sample; a full probe peaks at 1.

- Theory (green line): a probe just under the threshold is coarse-rendered, so the exact
  transfer function predicts the largest threshold that stays hidden: about 0.02, flat until
  the background noise starts to matter. Savings need the background's peak near the stretch
  (4.8 x its rms over a run) to sit below the threshold.
- Measured: with no background every simulator stays hidden up to a threshold of 0.006-0.011
  and skips 75% of the stretch's compute. With background rms 0.001, only the patched-edge
  simulators still manage it (at one or two thresholds). At 0.003 and above, nothing does:
  thresholds low enough to stay hidden never get to go coarse, and higher ones are caught.
- Measured hiding is worse than the theory line, by up to about 2x in threshold. The cause:
  the coarse stretch distorts a probe just under the threshold, the distorted wave leaves the
  stretch above the threshold, and that forces a switch to full detail mid-crossing, which
  leaves a bigger error than staying coarse. Triggering only on incoming waves does not fix
  this, because the trigger cannot tell an outgoing distorted wave from an incoming one.
- So in this toy, rendering on demand pays off without being caught only when background
  activity is about 50 times below single-sample detector noise.

**Cost to hide a grid (cost_to_hide.csv).** In this 2D world, staying hidden from instruments
ten times better costs roughly 30 times more compute.

## Run it

    pip install numpy scipy matplotlib pytest
    python -m pytest -q
    python -m simdetect.experiments

Tables and figures land in `results/`. The full run takes about 25 minutes on two cores,
almost all of it the hiding round. The ring simulation runs in C (`csrc/ring.c`, compiled
automatically with gcc on first use); a numpy version in `worlds.simulate` is kept and tested
to agree with it.

## Layout

- `simdetect/worlds.py` - dispersion relations, a full-field grid simulator used to validate them, the rendering-on-demand ring (fixed, lazy and adaptive policies) and its exact transfer function
- `simdetect/observers.py` - the statistical tests, plus what numerical analysis predicts
- `simdetect/experiments.py` - the sweeps
- `tests/` - checks, including that the full grid simulation matches the formula used in sweeps

## Known limits

- Grid and time-step results are, by design, a check of observers against known numerical-analysis theory. The observers match it; nothing new is claimed there.
- Grid sweeps use the dispersion relation, not a field simulation per trial. A test confirms the two agree for single modes.
- The hiding round uses three background seeds and 14 thresholds, treats background at the detectors as extra noise, and measures saving in a probe-free run. 'Caught' means any seed gave a detection chance above 5%.
- The edge term in the phase formula, and its disappearance with patched edges, were found with the exact solver and checked against it, not derived by hand.
- Rendering on demand is tested in 1D only.
- The observer sits outside the physics and gets clean readouts plus Gaussian noise. Thresholds scale with the noise level chosen.
- A real anisotropic medium whose direction dependence grows with wavenumber squared would be called a grid by these tests. That is an identifiability limit, not a bug.
