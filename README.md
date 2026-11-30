# Tyre degradation at the 2023 Spanish Grand Prix

**Essentials of Data Science Group Project**

- [Project demonstration video](https://www.youtube.com/watch?v=V7vJWIi2bX0)
- [Final project report](https://docs.google.com/document/d/1ORtppaQXtEb85kv6hks4-PcMTdvnfSigP-eEEweXvoE/edit?tab=t.0)
- [Visualisation notebook](https://colab.research.google.com/drive/1DmKUtQ7cO29PhqAbHGTI2visvTzj-WDL#scrollTo=BpPZe5JBbga-)

## Project overview

When a Formula 1 driver pits, the replacement tyres may already have laps on them. We test how accounting for that prior use changes estimates of starting pace, tyre degradation, and lap-time forecasts.

We adapt Cappello and Hoegh’s Bayesian state-space model and apply it to Max Verstappen’s 2023 Spanish Grand Prix. Verstappen ran fresh mediums, fresh hards, and a soft set that had already completed two laps.


## Project files

| File | Purpose |
| --- | --- |
| `collect_data.py` | Downloads practice and race lap timing for Verstappen and Pérez with FastF1. |
| `preprocess_data.py` | Flags usable observations, calculates tyre age when each stint begins, and prepares the pace priors. |
| `tyre_degradation.stan` | Defines the state-space model and its tyre reset rules. |
| `fit_models.py` | Fits both models to Verstappen’s race and exports estimates, diagnostics, and a plot. |
| `evaluate_models.py` | Refits both models using earlier observations and scores their forecasts on the same held-out laps. |



## How to run

Run the commands from the project root, where the Python scripts and `tyre_degradation.stan` are located. You’ll need Python, [uv](https://docs.astral.sh/uv/), `make`, and a C++ compiler. The models run on the CPU.

### 1. Set up the environment

If the repository already has a `pyproject.toml` with the dependencies listed, run:

```bash
uv sync
```

If you only have the scripts, run `uv init` once, then add the dependencies below. In an existing project, run `uv add` only if the dependencies are missing.

```bash
uv add "fastf1==3.9.2" "cmdstanpy==1.3.2" numpy pandas matplotlib
```

Install CmdStan once if it’s missing:

```bash
uv run python -c "import cmdstanpy; raise SystemExit(not cmdstanpy.install_cmdstan(version='2.39.0', cores=2))"
```

### 2. Prepare the data

```bash
uv run collect_data.py
uv run preprocess_data.py
```

Sign in locally if FastF1 prompts for your F1 TV account. You can skip collection and preprocessing if these three files are already in `data/`:

- `verstappen_race_model.csv` holds the race timeline, lap times and observation flags, tyre ages, and estimated fuel.
- `pace_priors.csv` records the selected median pace and its source for each compound.
- `prior_laps.csv` lists the individual laps used to compute those medians.

### 3. Fit the models

```bash
uv run fit_models.py
```

This fits the baseline and freshness models. To include the optional reference fit with the paper’s half-second offsets, run `uv run fit_models.py --paper-reference`.

### 4. Evaluate the forecasts

```bash
uv run evaluate_models.py --quick  # Smoke test with fewer forecast laps and draws
uv run evaluate_models.py          # Full forecast comparison
```

The default fits use four chains, each with 1,000 warmup iterations and 1,500 saved draws. Both Python scripts accept `--warmup` and `--draws` to change these counts per chain. Check sampling diagnostics on the full run before reporting scores.

For each forecast, the script fits on eligible race times strictly before the target lap. It scores the last quarter of usable laps in each eligible stint and separately reports the first usable lap on the used soft set. When the hard prior comes from Pérez’s race, targets start after that source window is available. With the default race proxy on laps 32–36, this means targets begin no earlier than lap 38, so the medium stint has no forecast score.



## Results

| Output | What it contains |
| --- | --- |
| `results/<run>/comparison.csv` | Posterior medians and 95% credible intervals for fresh pace, race-stint reset, degradation, and the prior-use adjustment. |
| `results/<run>/reset_gaps.png` | Hard–medium and soft–medium differences in estimated race-stint starting pace. |
| `results/<run>/diagnostics.csv` | Sampling checks, including divergences, R-hat, and effective sample size. |
| `results/<run>/lap_fit.csv` | Lap times and fitted predictions using the full set of observed race times. |
| `results/<run>/baseline/` and `freshness/` | Each fit’s Stan inputs, run logs, summaries, and posterior draws. |
| `results/forecasts/<run>/forecast_metrics.csv` | Held-out RMSPE, CRPS, and MAE for both models. Check `FitsFlagged` before citing a score. |
| `results/forecasts/<run>/forecast_laps.csv` | Actual and predicted times, intervals, and diagnostics for each forecast. |
| `results/forecasts/<run>/run_settings.json` | Sampler settings and the list of forecast laps. |

RMSPE and MAE measure point-forecast error in seconds. CRPS also accounts for the spread of the predicted lap times. Lower values indicate better forecasts. Use the held-out scores to compare predictive performance and the full fits to describe the estimated reset and degradation.


## Dataset and model comparison

FastF1 supplied [practice and race timing for Verstappen and Pérez](data/spanish_gp_2023_raw.csv). Both models retain all 66 race laps on Verstappen’s timeline and use 59 lap times for fitting. The same [pace anchors](data/pace_priors.csv) are used in both fits. They come from Verstappen’s FP2 medium and soft runs and Pérez’s hard-tyre race stint.

The baseline resets to the fitted starting pace for the incoming compound. The age-adjusted model adds the number of prior laps on the set multiplied by the fitted compound-specific degradation rate. The adjustment applies to Verstappen’s used soft set, which had two prior laps.

[Processed race laps](data/verstappen_race_model.csv) · [Laps used to estimate the pace anchors](data/prior_laps.csv)

## Key findings

| Measure | Baseline | Age-adjusted |
| --- | ---: | ---: |
| Estimated fresh-equivalent soft pace | 76.859 s | 76.714 s |
| Estimated starting pace of the fitted soft set | 76.859 s | 76.862 s |
| RMSPE across eight held-out late-stint laps | 0.3995 s | 0.3992 s |
| Absolute forecast error on lap 54, the first usable soft lap | 0.516 s | 0.718 s |

The model estimated a **0.150 s prior-use penalty** for the soft set (95% credible interval of 0.031–0.280 s). The adjustment mostly changed the estimated fresh-equivalent soft pace. The estimated pace of the set Verstappen actually fitted and late-stint forecast error changed very little. Lap 54 was evaluated separately. Both models had sampling divergences in the lap 47 forecast fit.

[Posterior estimates](results/20261128T202137_273793Z/comparison.csv) · [Reset-gap plot](results/20261128T202137_273793Z/reset_gaps.png) · [Forecast metrics](results/forecasts/full_20261129T162056_118535Z/forecast_metrics.csv) · [Per-lap forecasts](results/forecasts/full_20261129T162056_118535Z/forecast_laps.csv)

## References

- Cappello, C., & Hoegh, A. (2026). [A state-space approach to modeling tire degradation in Formula 1 racing](https://doi.org/10.1177/22150218261446170). *Journal of Sports Analytics*.
- Heilmeier, A., Thomaser, A., Graf, M., & Betz, J. (2020). [Virtual Strategy Engineer](https://doi.org/10.3390/app10217805). *Applied Sciences, 10*(21), 7805.
- [FastF1](https://github.com/theOehrly/Fast-F1).
