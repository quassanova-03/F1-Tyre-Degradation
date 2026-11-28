"""Fit and compare the Barcelona 2023 tyre models with CmdStanPy.

Run from the folder containing the preprocessing script's data/ output.
The paper-style reference changes prior centers while using the same
prior spreads and race observations as the other fits.
"""

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import shutil

from cmdstanpy import CmdStanModel, cmdstan_path
import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
from matplotlib import pyplot as plt


COMPOUNDS = ["HARD", "MEDIUM", "SOFT"]
FITS = {
    "baseline": (0, 0, "Data-based baseline"),
    "freshness": (1, 0, "Tyre freshness"),
    "paper_reference": (0, 1, "Paper-style offsets"),
}
MAX_TREE_DEPTH = 12


def load_inputs(data_dir, hard_anchor_sd):
    race = pd.read_csv(
        data_dir / "verstappen_race_model.csv",
        dtype={"StintStart": "boolean", "UseForFit": "boolean"},
    ).sort_values("LapNumber").reset_index(drop=True)
    anchors = pd.read_csv(data_dir / "pace_priors.csv").set_index("Compound").loc[COMPOUNDS]
    prior_laps = pd.read_csv(data_dir / "prior_laps.csv")

    lap_numbers = race["LapNumber"].to_numpy()
    if not np.array_equal(lap_numbers, np.arange(1, 67)):
        raise ValueError("The race input must contain one row for each of laps 1–66.")
    if not race["Driver"].eq("VER").all() or not race["Session"].eq("R").all():
        raise ValueError("Only Verstappen's race laps belong in the race input.")
    expected_codes = race["Compound"].map({"HARD": 1, "MEDIUM": 2, "SOFT": 3})
    if expected_codes.isna().any() or not expected_codes.eq(race["CompoundCode"]).all():
        raise ValueError("Race compound codes must be 1=HARD, 2=MEDIUM, 3=SOFT.")
    stint_start = race["CompoundCode"].ne(race["CompoundCode"].shift())
    if race["StintStart"].isna().any() or not stint_start.eq(race["StintStart"]).all():
        raise ValueError("The three stint starts must match the compound changes.")
    stint_ages = race.loc[stint_start, ["Compound", "PriorTyreLaps"]].set_index("Compound")
    if not stint_ages.index.is_unique or set(stint_ages.index) != set(COMPOUNDS):
        raise ValueError("This analysis expects one race stint per compound.")
    ages = race["PriorTyreLaps"].to_numpy(dtype=float)
    race_fuel = race["EstimatedFuelKg"].to_numpy(dtype=float)
    if not (np.isfinite(ages).all() and np.isfinite(race_fuel).all()):
        raise ValueError("Race tyre ages and estimated fuel must be present on every lap.")

    # The launch time is not a normal flying lap. Keep its state and fuel.
    used = race["UseForFit"].fillna(False) & race["LapNumber"].gt(1)
    observed = race.loc[used, "ObservedLapTimeSeconds"]
    if not len(observed) or not np.isfinite(observed).all():
        raise ValueError("Check the observed lap times in the race input.")
    if set(race.loc[used, "Compound"]) != set(COMPOUNDS):
        raise ValueError("Each compound must have at least one observed race time.")
    race["UsedByModel"] = used

    if not anchors.index.is_unique:
        raise ValueError("Expected exactly one pace prior per compound.")
    reference_ages = []
    anchor_fuel = []
    unknown_fuel = []
    n_unknown_fuel = 0
    for compound, anchor in anchors.iterrows():
        selected = prior_laps.loc[prior_laps["Compound"].eq(compound)]
        if (
            len(selected) != anchor["NumberOfLaps"]
            or not selected["Driver"].eq(anchor["Driver"]).all()
            or not selected["Session"].eq(anchor["Session"]).all()
            or not np.isclose(selected["LapTimeSeconds"].median(), anchor["MedianLapTimeSeconds"])
        ):
            raise ValueError(f"{compound}: pace_priors.csv and prior_laps.csv differ.")
        tyre_ages = selected["TyreAgeAtLapStart"].to_numpy(dtype=float)
        if not np.isfinite(tyre_ages).all() or (tyre_ages < 0).any():
            raise ValueError(f"{compound}: selected laps need valid tyre ages.")
        reference_ages.append(float(np.median(tyre_ages)))

        if anchor["Session"] == "R":
            fuel_kg = selected["EstimatedFuelKg"].median()
            if not np.isfinite(fuel_kg) or fuel_kg < 0:
                raise ValueError(f"{compound}: the race anchor needs its estimated fuel.")
            anchor_fuel.append(float(fuel_kg))
            unknown_fuel.append(0)
        else:
            n_unknown_fuel += 1
            unknown_fuel.append(n_unknown_fuel)
            anchor_fuel.append(0.0)

    # CmdStan uses one-based row indices for observed_lap.
    data = {
        "n_laps": len(race),
        "n_observed": len(observed),
        "observed_lap": race.loc[used, "LapNumber"].astype(int).tolist(),
        "lap_time": observed.astype(float).tolist(),
        "compound": race["CompoundCode"].astype(int).tolist(),
        "stint_start": stint_start.astype(int).tolist(),
        "prior_tyre_laps": ages.tolist(),
        "race_fuel_kg": race_fuel.tolist(),
        "anchor_median": anchors["MedianLapTimeSeconds"].astype(float).tolist(),
        "anchor_age": reference_ages,
        "anchor_sd": [hard_anchor_sd, 0.75, 0.75],
        "known_anchor_fuel_kg": anchor_fuel,
        "n_unknown_fuel": n_unknown_fuel,
        "unknown_fuel_index": unknown_fuel,
        "practice_fuel_max_kg": 110.0,
    }
    return data, race, stint_ages.loc[COMPOUNDS, "PriorTyreLaps"].to_numpy(dtype=float)


def interval_rows(model_name, quantity, labels, units, draws):
    low, median, high = np.quantile(draws, [0.025, 0.5, 0.975], axis=0)
    return pd.DataFrame({
        "Model": model_name, "Quantity": quantity, "Tyre": labels, "Unit": units,
        "Median": median, "CrI95Low": low, "CrI95High": high,
    })


def summarize_fit(name, fit, race, stint_ages, use_freshness):
    fresh = fit.stan_variable("fresh_pace")
    degradation = fit.stan_variable("degradation")
    adjustment = use_freshness * degradation * stint_ages
    effective_reset = fresh + adjustment
    gap_labels = ["Hard minus medium", "Soft minus medium"]
    comparison = pd.concat([
        interval_rows(name, "Fresh reset", COMPOUNDS, "s", fresh),
        interval_rows(name, "Race stint reset", COMPOUNDS, "s", effective_reset),
        interval_rows(name, "Degradation per lap", COMPOUNDS, "s/lap", degradation),
        interval_rows(name, "Prior-use adjustment", COMPOUNDS, "s", adjustment),
        interval_rows(name, "Fresh reset gap", gap_labels, "s", fresh[:, [0, 2]] - fresh[:, [1]]),
        interval_rows(
            name, "Race stint reset gap", gap_labels, "s",
            effective_reset[:, [0, 2]] - effective_reset[:, [1]],
        ),
    ], ignore_index=True)

    expected = np.median(fit.stan_variable("expected_lap_time"), axis=0)
    pred_low, pred_high = np.quantile(fit.stan_variable("predicted_lap_time"), [0.025, 0.975], axis=0)
    checks = race[["LapNumber", "Compound", "LapTimeSeconds", "UsedByModel"]].assign(
        Model=name, FittedMedianSeconds=expected,
        Predictive95Low=pred_low, Predictive95High=pred_high,
    )
    used = checks.loc[checks["UsedByModel"]]
    coverage = used["LapTimeSeconds"].between(used["Predictive95Low"], used["Predictive95High"]).mean()
    return comparison, checks, float(coverage)


def sampling_diagnostics(name, fit, coverage):
    summary = fit.summary()
    model_params = summary.loc[
        summary.index.str.match(r"^(fresh_pace\[|degradation\[|fuel_effect$|sigma_lap$|sigma_state$)")
    ]
    rank_stats = model_params[["R_hat", "ESS_bulk", "ESS_tail"]]
    methods = fit.method_variables()
    divergences = int(methods["divergent__"].sum())
    depth_hits = int((methods["treedepth__"] >= MAX_TREE_DEPTH).sum())
    max_rhat = rank_stats["R_hat"].max()
    min_bulk = rank_stats["ESS_bulk"].min()
    min_tail = rank_stats["ESS_tail"].min()
    flagged = (
        not np.isfinite(rank_stats.to_numpy()).all()
        or divergences > 0 or depth_hits > 0 or max_rhat > 1.01
        or min_bulk < 400 or min_tail < 400
    )
    return {
        "Model": name, "Divergences": divergences, "MaxTreeDepthHits": depth_hits,
        "MaxRhat": max_rhat, "MinBulkESS": min_bulk, "MinTailESS": min_tail,
        "InSamplePredictive95Coverage": coverage, "ReviewDiagnostics": flagged,
    }, summary


def plot_gaps(comparison, model_names, destination):
    gaps = comparison.loc[comparison["Quantity"].eq("Race stint reset gap")]
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.5), sharey=True, sharex=True, layout="constrained")
    for axis, (label, rows) in zip(axes, gaps.groupby("Tyre", sort=False)):
        rows = rows.set_index("Model").loc[model_names]
        y = np.arange(len(rows))
        axis.errorbar(
            rows["Median"], y,
            xerr=[rows["Median"] - rows["CrI95Low"], rows["CrI95High"] - rows["Median"]],
            fmt="o", color="#175e88", capsize=4,
        )
        axis.axvline(0, color="#777777", linestyle="--", linewidth=1)
        axis.set_title(label)
        axis.set_xlabel("Reset gap (seconds)")
        axis.set_yticks(y, [FITS[name][2] for name in model_names])
    axes[0].invert_yaxis()
    fig.suptitle("Barcelona 2023 race stint resets · medians and 95% credible intervals")
    fig.savefig(destination, dpi=180)
    plt.close(fig)


def chain_initial_values(seed, chains, data):
    rng = np.random.default_rng(seed)
    starting_degradation = np.array([0.015, 0.035, 0.055])
    return [
        {
            "fuel_effect": rng.uniform(0.02, 0.04),
            "sigma_lap": rng.uniform(0.22, 0.40),
            "sigma_state": rng.uniform(0.07, 0.14),
            "degradation": (starting_degradation * rng.uniform(0.7, 1.3, 3)).tolist(),
            "practice_fuel_fraction": rng.uniform(0.3, 0.7, data["n_unknown_fuel"]).tolist(),
            "anchor_error": rng.normal(0, 0.15, 3).tolist(),
            "state_error": rng.normal(0, 0.15, data["n_laps"]).tolist(),
        }
        for _ in range(chains)
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--output-dir", type=Path, default=Path("results"))
    parser.add_argument("--chains", type=int, default=4)
    parser.add_argument("--parallel-chains", type=int, default=4)
    parser.add_argument("--warmup", type=int, default=1000)
    parser.add_argument("--draws", type=int, default=1500, help="Saved draws per chain.")
    parser.add_argument("--seed", type=int, default=2023)
    parser.add_argument("--hard-anchor-sd", type=float, default=1.25, help="Prior uncertainty in seconds.")
    parser.add_argument("--paper-reference", action="store_true", help="Also fit the half-second offsets.")
    args = parser.parse_args()
    if (
        args.chains < 2 or min(args.parallel_chains, args.warmup, args.draws, args.seed) < 1
        or not np.isfinite(args.hard_anchor_sd) or args.hard_anchor_sd <= 0
    ):
        parser.error("Use at least two chains and positive sampler settings and hard-anchor SD.")
    try:
        data, race, stint_ages = load_inputs(args.data_dir, args.hard_anchor_sd)
        cmdstan_path()
    except (OSError, KeyError, ValueError) as exc:
        parser.error(str(exc))

    stan_file = Path(__file__).resolve().with_name("tyre_degradation.stan")
    model = CmdStanModel(stan_file=str(stan_file))
    run_name = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
    run_dir = args.output_dir / run_name
    run_dir.mkdir(parents=True)
    shutil.copy2(stan_file, run_dir / stan_file.name)
    names = ["baseline", "freshness"]
    if args.paper_reference:
        names.append("paper_reference")

    print(f"Fitting {data['n_observed']} observed times on {data['n_laps']} race laps.")
    print(f"Results directory: {run_dir.resolve()}")
    comparisons, checks, diagnostics = [], [], []
    for index, name in enumerate(names):
        use_freshness, use_paper_offsets, _ = FITS[name]
        fit_dir = run_dir / name
        fit_dir.mkdir()
        model_data = dict(data, use_freshness=use_freshness, use_paper_offsets=use_paper_offsets)
        input_path = fit_dir / "stan_input.json"
        input_path.write_text(json.dumps(model_data, indent=2, allow_nan=False), encoding="utf-8")
        fit = model.sample(
            data=str(input_path), output_dir=str(fit_dir), seed=args.seed + index,
            inits=chain_initial_values(args.seed + index, args.chains, model_data),
            chains=args.chains, parallel_chains=min(args.parallel_chains, args.chains),
            iter_warmup=args.warmup, iter_sampling=args.draws,
            step_size=0.01, adapt_delta=0.99, max_treedepth=MAX_TREE_DEPTH, show_progress=False,
        )
        comparison, lap_check, coverage = summarize_fit(name, fit, race, stint_ages, use_freshness)
        diagnostic, summary = sampling_diagnostics(name, fit, coverage)
        summary.to_csv(fit_dir / "stan_summary.csv")
        comparisons.append(comparison)
        checks.append(lap_check)
        diagnostics.append(diagnostic)

    comparison = pd.concat(comparisons, ignore_index=True)
    comparison.to_csv(run_dir / "comparison.csv", index=False)
    pd.concat(checks, ignore_index=True).to_csv(run_dir / "lap_fit.csv", index=False)
    diagnostics = pd.DataFrame(diagnostics)
    diagnostics.to_csv(run_dir / "diagnostics.csv", index=False)
    plot_gaps(comparison, names, run_dir / "reset_gaps.png")
    print(diagnostics.to_string(index=False))
    if diagnostics["ReviewDiagnostics"].any():
        print("Some fits need a diagnostics review before using the results.")


if __name__ == "__main__":
    main()
