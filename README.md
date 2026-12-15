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
| Rendering on demand `c` | An unwatched stretch keeps 1 point in `c` | A wave crossing the stretch arrives differently depending on whether the stretch was watched |

Observers have no reference world. They launch waves, time them with noisy
instruments, and test nulls an unsimulated continuum would satisfy: speed
independent of direction, speed independent of wavelength, and results
independent of whether a region was being watched.

Control worlds check for false alarms: an exact continuum, and an "odd but
exact" world whose wave speed really does depend on direction, with no grid behind it.

## Run it

    pip install numpy scipy matplotlib pytest
    python -m pytest -q
    python -m simdetect.experiments

Tables and figures land in `results/`. The full run takes about a minute.

## Layout

- `simdetect/worlds.py` - dispersion relations, a full-field grid simulator used to validate them, and the rendering-on-demand ring
- `simdetect/observers.py` - the statistical tests, plus what numerical analysis predicts
- `simdetect/experiments.py` - the sweeps
- `tests/` - checks, including that the full grid simulation matches the formula used in sweeps

## Known limits

- Grid and time-step results are, by design, a check of observers against known numerical-analysis theory. The observers match it; nothing new is claimed there.
- Grid sweeps use the dispersion relation, not a field simulation per trial. A test confirms the two agree for single modes.
- The rendering-on-demand theory line is a leading-order phase estimate and is off by a small factor where it matters.
- The observer sits outside the physics and gets clean readouts plus Gaussian noise. Thresholds scale with the noise level chosen.
- A real anisotropic medium whose direction dependence grows with wavenumber squared would be called a grid by these tests. That is an identifiability limit, not a bug.
