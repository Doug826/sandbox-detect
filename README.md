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

**Hiding round (E6).** The simulator keeps the stretch coarse only while nothing above a
threshold is near it. Observers answer with probes of any strength (`hide_round.png`).

- In a quiet world, a threshold below about 0.01 of a full probe (5x under detector noise)
  stays hidden and still skips 75% of the stretch's compute.
- Background waves trigger refinement. Once the background is near the threshold, the savings
  vanish. A threshold set above the background is caught.
- So rendering on demand can save compute and stay hidden only in a world whose background
  activity sits below what its own observers can measure.

**Cost to hide a grid (cost_to_hide.csv).** In this 2D world, staying hidden from instruments
ten times better costs roughly 30 times more compute.

## Run it

    pip install numpy scipy matplotlib pytest
    python -m pytest -q
    python -m simdetect.experiments

Tables and figures land in `results/`. The full run takes about three minutes.

## Layout

- `simdetect/worlds.py` - dispersion relations, a full-field grid simulator used to validate them, the rendering-on-demand ring (fixed, lazy and adaptive policies) and its exact transfer function
- `simdetect/observers.py` - the statistical tests, plus what numerical analysis predicts
- `simdetect/experiments.py` - the sweeps
- `tests/` - checks, including that the full grid simulation matches the formula used in sweeps

## Known limits

- Grid and time-step results are, by design, a check of observers against known numerical-analysis theory. The observers match it; nothing new is claimed there.
- Grid sweeps use the dispersion relation, not a field simulation per trial. A test confirms the two agree for single modes.
- The hiding round uses one background realisation, a coarse grid of thresholds, and treats background at the detector as extra noise. Its saving is measured in a probe-free run.
- The edge term in the phase formula is empirical (checked against the exact solver), and it comes from linear interpolation at the edges; a better edge stencil would change it.
- Rendering on demand is tested in 1D only.
- The observer sits outside the physics and gets clean readouts plus Gaussian noise. Thresholds scale with the noise level chosen.
- A real anisotropic medium whose direction dependence grows with wavenumber squared would be called a grid by these tests. That is an identifiability limit, not a bug.
