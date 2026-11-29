"""Score held-out lap forecasts from the baseline and tyre-freshness fits."""

import argparse
from datetime import datetime, timezone
import json
from math import ceil
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from cmdstanpy import CmdStanModel, cmdstan_path

from fit_models import FITS, MAX_TREE_DEPTH, chain_initial_values, load_inputs, sampling_diagnostics


MODELS = ("baseline", "freshness")
LAP_FIELDS = ("compound", "stint_start", "prior_tyre_laps", "race_fuel_kg")


def forecast_targets(race, first_allowed_lap, quick):
    """Use each stint's last quarter, plus the first usable lap on a used set."""
    selected = []
    for _, stint in race.loc[race["UsedByModel"]].groupby("Compound", sort=False):
        if stint.empty:
            continue
        late = stint.iloc[ceil(0.75 * len(stint)):].index
        first_used = stint.iloc[0]
        candidates = stint.loc[stint["LapNumber"].ge(first_allowed_lap)].copy()
        candidates["LateStint"] = candidates.index.isin(late)
        candidates["FirstUsableOnUsedSet"] = (
            candidates["LapNumber"].eq(first_used["LapNumber"])
            & (first_used["PriorTyreLaps"] > 0)
        )
        candidates = candidates.loc[candidates["LateStint"] | candidates["FirstUsableOnUsedSet"]]
        if quick:
            candidates = candidates.sort_values(
                ["FirstUsableOnUsedSet", "LapNumber"], ascending=[False, True]
            ).head(1)
        selected.append(candidates)
    return pd.concat(selected).sort_values("LapNumber")


def fold_input(data, target, model_name):
    use_freshness, use_paper_offsets, _ = FITS[model_name]
    earlier = [
        (lap, time)
        for lap, time in zip(data["observed_lap"], data["lap_time"])
        if lap < target
    ]
    if not earlier:
        raise ValueError(f"Lap {target} has no earlier observed times.")
    observed_laps, lap_times = zip(*earlier)

    # Keep the state on every lap through the target, including pit/out-laps.
    # Only actual lap times strictly earlier than the target enter the likelihood.
    return dict(
        data,
        **{field: data[field][:target] for field in LAP_FIELDS},
        n_laps=target,
        n_observed=len(earlier),
        observed_lap=list(observed_laps),
        lap_time=list(lap_times),
        use_freshness=use_freshness,
        use_paper_offsets=use_paper_offsets,
    )


def empirical_crps(draws, actual):
    """Score predictive draws using their empirical distribution."""
    ordered = np.sort(draws)
    n = len(ordered)
    ranks = np.arange(1, n + 1)
    half_pairwise_distance = np.dot(2 * ranks - n - 1, ordered - actual) / n**2
    return float(np.abs(ordered - actual).mean() - half_pairwise_distance)


def forecast_row(fit, model_name, target_row, training_laps):
    # The target is the last simulated lap in this fold.
    actual = float(target_row.ObservedLapTimeSeconds)
    point_prediction = float(fit.stan_variable("expected_lap_time")[:, -1].mean())
    draws = fit.stan_variable("predicted_lap_time")[:, -1]
    lower, upper = np.quantile(draws, [0.025, 0.975])
    diagnostic, _ = sampling_diagnostics(model_name, fit, np.nan)
    del diagnostic["InSamplePredictive95Coverage"]
    return dict(
        diagnostic,
        LapNumber=int(target_row.LapNumber),
        Compound=target_row.Compound,
        TrainingObservations=training_laps,
        LateStint=bool(target_row.LateStint),
        FirstUsableOnUsedSet=bool(target_row.FirstUsableOnUsedSet),
        ActualSeconds=actual,
        ForecastSeconds=point_prediction,
        Forecast95Low=lower,
        Forecast95High=upper,
        ErrorSeconds=point_prediction - actual,
        CRPSSeconds=empirical_crps(draws, actual),
    )


def metrics_table(forecasts, quick):
    late = forecasts.loc[forecasts["LateStint"]]
    first_used = forecasts.loc[forecasts["FirstUsableOnUsedSet"]]
    rows = []
    for name in MODELS:
        groups = [
            ("All late-stint laps", late),
            *late.groupby("Compound", sort=False),
            ("First usable lap on used set", first_used),
        ]
        for label, group in groups:
            group = group.loc[group["Model"].eq(name)]
            if group.empty:
                continue
            errors = group["ErrorSeconds"].to_numpy()
            rows.append({
                "Model": name,
                "ForecastGroup": label,
                "ForecastLaps": len(group),
                "RMSPESeconds": float(np.sqrt(np.mean(errors**2))),
                "CRPSSeconds": float(group["CRPSSeconds"].mean()),
                "MAESeconds": float(np.mean(np.abs(errors))),
                "FitsFlagged": int(group["ReviewDiagnostics"].sum()),
                "QuickRun": quick,
            })
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--output-dir", type=Path, default=Path("results/forecasts"))
    parser.add_argument("--quick", action="store_true", help="Test at most one forecast per stint.")
    parser.add_argument("--chains", type=int)
    parser.add_argument("--parallel-chains", type=int)
    parser.add_argument("--warmup", type=int, help="Warmup iterations per chain.")
    parser.add_argument("--draws", type=int, help="Saved draws per chain.")
    parser.add_argument("--seed", type=int, default=2023)
    parser.add_argument("--hard-anchor-sd", type=float, default=1.25)
    args = parser.parse_args()

    defaults = (2, 200, 100) if args.quick else (4, 1000, 1500)
    chains = defaults[0] if args.chains is None else args.chains
    warmup = defaults[1] if args.warmup is None else args.warmup
    draws = defaults[2] if args.draws is None else args.draws
    parallel = chains if args.parallel_chains is None else args.parallel_chains
    if (
        chains < 2 or min(warmup, draws, parallel) < 1 or not 0 < args.seed <= 2**32 - 1
        or not np.isfinite(args.hard_anchor_sd) or args.hard_anchor_sd <= 0
    ):
        parser.error("Use at least two chains and positive sampler settings and hard-anchor SD.")

    try:
        data, race, _ = load_inputs(args.data_dir, args.hard_anchor_sd)
        cmdstan_path()
        prior_laps = pd.read_csv(args.data_dir / "prior_laps.csv")
        race_anchors = prior_laps.loc[prior_laps["Session"].eq("R"), "LapNumber"]
        # Give the other driver a lap to finish the last race-anchor observation.
        first_allowed_lap = int(race_anchors.max()) + 2 if len(race_anchors) else 2
        targets = forecast_targets(race, first_allowed_lap, args.quick)
        if targets.empty:
            raise ValueError("No eligible forecast laps after the prior observations are available.")
    except (OSError, KeyError, ValueError) as exc:
        parser.error(str(exc))

    stan_file = Path(__file__).resolve().with_name("tyre_degradation.stan")
    model = CmdStanModel(stan_file=str(stan_file))
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
    label = "quick" if args.quick else "full"
    run_dir = args.output_dir / f"{label}_{timestamp}"
    run_dir.mkdir(parents=True)
    print(f"Forecast laps: {targets['LapNumber'].tolist()}", flush=True)
    print(f"Results directory: {run_dir.resolve()}", flush=True)

    rows = []
    with TemporaryDirectory(prefix="tyre-forecasts-") as work:
        for target_row in targets.itertuples(index=False):
            target = int(target_row.LapNumber)
            # Use matched seeds and starting values for the two models in each fold.
            seed = 1 + (args.seed + target - 1) % (2**32 - 1)
            for name in MODELS:
                print(f"Lap {target} ({target_row.Compound}), {name}", flush=True)
                fold = fold_input(data, target, name)
                with TemporaryDirectory(prefix=f"{name}_{target}_", dir=work) as fold_dir:
                    fit = model.sample(
                        data=fold, output_dir=fold_dir, seed=seed,
                        inits=chain_initial_values(seed, chains, fold),
                        chains=chains, parallel_chains=min(chains, parallel),
                        iter_warmup=warmup, iter_sampling=draws, step_size=0.01,
                        adapt_delta=0.99, max_treedepth=MAX_TREE_DEPTH, show_progress=False,
                    )
                    rows.append(forecast_row(fit, name, target_row, fold["n_observed"]))
            # Save completed forecast pairs as the run progresses.
            pd.DataFrame(rows).to_csv(run_dir / "forecast_laps.csv", index=False)

    metrics = metrics_table(pd.DataFrame(rows), args.quick)
    metrics.to_csv(run_dir / "forecast_metrics.csv", index=False)
    settings = {
        "quick": args.quick, "chains": chains, "warmup_per_chain": warmup,
        "draws_per_chain": draws, "seed": args.seed, "hard_anchor_sd": args.hard_anchor_sd,
        "first_allowed_lap": first_allowed_lap, "forecast_laps": targets["LapNumber"].tolist(),
    }
    (run_dir / "run_settings.json").write_text(json.dumps(settings, indent=2) + "\n", encoding="utf-8")
    print(metrics.to_string(index=False))
    if args.quick or metrics["FitsFlagged"].any():
        print("Review sampling diagnostics before reporting these scores.")


if __name__ == "__main__":
    main()
