# Can a simulated world hide its shortcuts?

A simulation can save computing power by skipping detail nobody seems to be watching, the way a video game doesn't draw what's behind you. This project builds small simulated worlds that do this, then tests whether something inside can tell. Some of the testers were simple scripts and some were AI models.

Doug Christopher, 23 December 2026. Exploratory work, not peer reviewed. These are toy worlds, and they say nothing directly about whether our own universe is simulated.

## Main results

**In the wave world, the AI models rarely looked where a shortcut would hide.** Some of the worlds switch to full detail when they sense a strong test wave, so only faint waves can expose them. With 16 test waves each, Claude Haiku 5.5 caught 16 of 40 such runs and Claude Sonnet 5.6 caught 24. A script that sent very faint waves and averaged repeats caught all 40 with the same budget.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/who_caught_it_dark.png">
  <img alt="Runs caught out of ten at four trigger strengths. Averaging script 10, 10, 10, 10. Simple script 10, 10, 10, 0. Claude Sonnet 5.6 10, 10, 4, 0. Claude Haiku 5.5 10, 6, 0, 0." src="figures/who_caught_it_light.png">
</picture>

Each filled dot is a run that caught the shortcut. The scripts were written by someone who knew how the worlds worked, so they show the budget was enough and aren't a fair rival. Haiku's runs here use a corrected setup. Sonnet's use an earlier one with two faults, described in [RESULTS.md](RESULTS.md#agent-experiment). In 20 honest worlds, Haiku and both scripts raised no false alarms and Sonnet raised one.

**Telling the model about its blind spot didn't fix it, and the blind spot depends on the setting.** In a follow-up, Haiku met the same kind of cheat in the wave world and in a made-up weighing service that skips the full measurement for light samples. Asking it to name the cheat its tests would have missed, and then look for exactly that, made no detectable difference. Neither did telling it how.

| Prompt | Wave world | Weighing service |
| --- | --- | --- |
| Plain | 7 of 40 caught | 30 of 40 |
| Check your work | 6 of 40 | 30 of 40 |
| Name what you'd have missed and look for it | 10 of 40 | 29 of 40 |
| The same, plus how to do it | 8 of 40 | 31 of 40 |

There were no false alarms in 160 honest runs. On the scales Haiku tried a sample light enough to meet the cheat every time. In the wave world it mostly didn't. So "models don't look where a cheat would hide" isn't a general rule. The two settings differ in several ways, and this test can't say which one matters. The plan was fixed before the first run and didn't change.

**One formula predicts how much a skipped region gives away.** It adds the error a wave picks up while crossing the region to the echo sent back by the region's edges. It has nothing fitted to the simulations, and it matched them within 25% in all 113 original test cases and in 75 more with settings chosen afterwards.

**There's a limit on how much any cheat can throw away.** Skipping points gets caught, but a cleverer cheat could compress the hidden wave instead. So how little can a world remember and still get away with it? In my test setup, a world that never keeps more than about 1,000 bits about the wave can be caught almost every time, however it works: the catch rate beats the false-alarm rate by at least 90 percentage points. A compression scheme built for this project gets by on about 2,900 bits on average. No test on the same two detectors, however good, can beat its false-alarm rate by more than 10 points. The honest world, as programmed, keeps 147,584.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/memory_limit_dark.png">
  <img alt="Bits kept about the hidden wave against how often the cheat is caught. Below 1,000 bits any cheat is caught. Skipping points is caught at 18,560 to 73,856 bits. Compression goes unnoticed from about 2,400 bits and is proven hidden from about 2,900." src="figures/memory_limit_light.png">
</picture>

Roughly, a world has to remember about as much as its inhabitants could read back. The cheat isn't allowed to look the wave up anywhere else, such as in the observer's own notes. The maths comes from information theory, and what's new here is applying it to this question. The skipped-point worlds are caught because they work the crossing out wrongly, not because they store too little.

**Real light from a gamma-ray burst sets a limit too.** If space were a simple fixed grid that nobody was watching, published timing of high-energy photons would need its points to be closer than about 1e-27 metres. That rests on several assumptions, listed in [RESULTS.md](RESULTS.md).

## Quick check

Needs Python 3.9 or later and nothing else:

    python verify_offline.py

It recomputes the numbers above from the saved results and says whether they agree.

## Run it

    pip install numpy scipy matplotlib pytest
    python -m pytest -q
    python -m simdetect.experiments

This needs gcc, because the simulations run in C, so on Windows use WSL. The tests take about three minutes and the full set of experiments about an hour and a half on two cores.

The AI runs cost money and need an Anthropic API key in `ANTHROPIC_API_KEY` or a git-ignored `.env` file. The first command below shows the plan and the likely cost without spending anything:

    python -m simdetect.agent_full --dry-run
    python -m simdetect.agent_full

## What's here

- `RESULTS.md`: every experiment, with numbers, limits and claims that were withdrawn
- `simdetect/`: the worlds, the observers, the formula and the AI test harness
- `csrc/`: the simulation code in C
- `results/`: tables and plots, including every test wave the models sent and every verdict they gave
- `tests/`: 38 checks
- `scripts/make_figures.py`: redraws the figures on this page

## How this was made

I directed Claude, Anthropic's AI model, throughout the project. I chose the question, decided which directions to take and ran the AI tests on my own account. Claude wrote the code, worked out the formula and drafted the text. Separate Claude sessions then reviewed the work. They found real mistakes, which are fixed, and `RESULTS.md` says where a claim changed. No physicist or numerical analyst has checked it, and Claude models testing Claude models is worth bearing in mind.

## Earlier work this builds on

The effects of grids on waves are standard numerical analysis, for example Trefethen (SIAM Review, 1982). Beane, Davoudi and Savage ([arXiv:1210.1847](https://arxiv.org/abs/1210.1847)) proposed looking for a simulation's grid from inside. Campbell and colleagues ([arXiv:1703.00058](https://arxiv.org/abs/1703.00058)) discussed simulations that only compute what is observed. Mlodinow and Brun ([arXiv:2506.20136](https://arxiv.org/abs/2506.20136)) set a grid limit from the same gamma-ray burst. The memory limit uses the link between coding and simulating a channel (Bennett and colleagues, [quant-ph/0106052](https://arxiv.org/abs/quant-ph/0106052)) and is close to tests that bound a device's memory from its behaviour (Gallego and colleagues, [arXiv:1010.5064](https://arxiv.org/abs/1010.5064)). The photon data are from LHAASO ([arXiv:2402.06009](https://arxiv.org/abs/2402.06009)).

## Licence

MIT, see [LICENSE](LICENSE).
