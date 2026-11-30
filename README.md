# Tyre degradation at the 2023 Spanish Grand Prix

**Essentials of Data Science Group Project**

- [Project demonstration video](PASTE_YOUTUBE_URL_HERE)
- [Final project report](PASTE_REPORT_URL_HERE)
- **Visualisation notebook** — add the Colab or GitHub notebook link here once uploaded.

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
