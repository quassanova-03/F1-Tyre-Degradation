"""Prepare Verstappen's race laps and three compound pace priors."""

import argparse
from pathlib import Path

import pandas as pd


# Match the compound order in the authors' Extension 1 Stan model.
COMPOUND_CODES = {"HARD": 1, "MEDIUM": 2, "SOFT": 3}
PRACTICE_SESSIONS = ("FP1", "FP2", "FP3")
STINT_KEYS = ["Session", "Driver", "Stint"]
RACE_LAPS = 66
PRACTICE_WINDOWS = {
    "MEDIUM": ("VER", "FP2", 13, 17),
    "SOFT": ("VER", "FP2", 24, 28),
}
PEREZ_HARD_WINDOW = ("PER", "R", 32, 36)
WINDOW_SIZE = 5
MIN_CLEAN_LAPS = 3


def read_laps(path):
    laps = pd.read_csv(
        path,
        dtype={
            "TrackStatus": "string",
            "LapNumber": "Int64",
            "Stint": "Int64",
            "TyreLife": "Int64",
            "FreshTyre": "boolean",
            "IsAccurate": "boolean",
            "Deleted": "boolean",
            "FastF1Generated": "boolean",
        },
    ).sort_values(["Session", "Driver", "LapNumber"])
    lap_keys = ["Session", "Driver", "LapNumber"]
    if laps["LapNumber"].isna().any() or laps.duplicated(lap_keys).any():
        raise ValueError("The raw CSV has missing or duplicate lap numbers.")

    # Keep the actual first row of the stint, including any untimed out-lap.
    starts = laps.drop_duplicates(STINT_KEYS)[STINT_KEYS + ["LapNumber", "TyreLife"]]
    starts = starts.rename(columns={"LapNumber": "StintStartLap", "TyreLife": "FirstTyreLife"})
    laps = laps.merge(starts, on=STINT_KEYS, validate="many_to_one")
    laps["PriorTyreLaps"] = laps.pop("FirstTyreLife") - 1
    laps["StintLapNumber"] = laps["LapNumber"] - laps["StintStartLap"] + 1
    laps["TyreAgeAtLapStart"] = laps["TyreLife"] - 1

    # Use the paper's linear fuel assumption on the original race lap numbers.
    race_fuel = 110.0 * (RACE_LAPS - laps["LapNumber"]) / (RACE_LAPS - 1)
    laps["EstimatedFuelKg"] = race_fuel.where(laps["Session"].eq("R"))

    laps["CleanTiming"] = (
        laps["LapTimeSeconds"].gt(0)
        & laps["PitInTime"].isna()
        & laps["PitOutTime"].isna()
        & ~laps["Deleted"].fillna(False)
        & ~laps["FastF1Generated"].fillna(False)
    )
    return laps


def prepare_verstappen_race(laps):
    race = laps.loc[laps["Session"].eq("R") & laps["Driver"].eq("VER")].copy()
    if race["LapNumber"].tolist() != list(range(1, RACE_LAPS + 1)):
        raise ValueError("Expected Verstappen's complete race, laps 1 through 66.")

    race["CompoundCode"] = race["Compound"].map(COMPOUND_CODES)
    if race[["Stint", "CompoundCode", "PriorTyreLaps"]].isna().any().any():
        raise ValueError("Verstappen's race has missing stint, slick compound, or tyre-age data.")
    if race["PriorTyreLaps"].lt(0).any():
        raise ValueError("Verstappen's race has a negative starting tyre age.")

    race["StintStart"] = race["StintLapNumber"].eq(1)
    race["PitAfterLap"] = race["StintStart"].shift(-1, fill_value=False)
    status = race["TrackStatus"]
    race["UseForFit"] = race["CleanTiming"] & status.notna() & ~status.str.contains(r"[4567]", na=False)
    race["ObservedLapTimeSeconds"] = race["LapTimeSeconds"].where(race["UseForFit"])
    return race.drop(columns="CleanTiming")


def select_window(pool, window):
    driver, session, first, last = window
    selected = pool.loc[
        pool["Driver"].eq(driver)
        & pool["Session"].eq(session)
        & pool["LapNumber"].between(first, last)
    ]
    if len(selected) == last - first + 1 and selected["Stint"].nunique() == 1:
        return selected
    return None


def steady_run(pool, preferred_driver):
    candidates = []
    for _, stint in pool.groupby(STINT_KEYS, sort=False):
        # A pit lap, deleted lap, or other gap breaks a run of consecutive laps.
        run_id = stint["LapNumber"].diff().ne(1).fillna(True).cumsum()
        for _, run in stint.groupby(run_id, sort=False):
            for size in range(min(len(run), WINDOW_SIZE), MIN_CLEAN_LAPS - 1, -1):
                for start in range(len(run) - size + 1):
                    window = run.iloc[start : start + size]
                    times = window["LapTimeSeconds"]
                    spread = times.max() - times.min()
                    if spread <= 2.0:
                        score = (-size, window["Driver"].iloc[0] != preferred_driver, spread)
                        candidates.append((score, window))
    if candidates:
        return min(candidates, key=lambda candidate: candidate[0])[1]
    return None


def choose_prior_laps(laps, overrides):
    usable = laps.loc[
        laps["CleanTiming"] & laps["TrackStatus"].eq("1") & laps["Stint"].notna()
    ]
    practice = usable.loc[
        usable["Session"].isin(PRACTICE_SESSIONS) & usable["IsAccurate"].fillna(False)
    ]
    perez_race = usable.loc[
        usable["Session"].eq("R") & usable["Driver"].eq("PER")
    ]

    chosen = []
    for compound in COMPOUND_CODES:
        practice_pool = practice.loc[practice["Compound"].eq(compound)]
        race_pool = perez_race.loc[perez_race["Compound"].eq(compound)]

        if compound in overrides:
            window = overrides[compound]
            pool = race_pool if window[1] == "R" else practice_pool
            selected = select_window(pool, window)
            if selected is None:
                raise ValueError(f"{compound}: override must contain clean laps in one stint.")
        else:
            selected = None
            if compound in PRACTICE_WINDOWS:
                selected = select_window(practice_pool, PRACTICE_WINDOWS[compound])
            if selected is None:
                if compound == "HARD":
                    selected = steady_run(practice_pool.loc[practice_pool["Driver"].eq("PER")], "PER")
                else:
                    selected = steady_run(practice_pool, "VER")
            if selected is None and compound == "HARD":
                selected = select_window(race_pool, PEREZ_HARD_WINDOW)
                if selected is None:
                    selected = steady_run(race_pool, "PER")

        if selected is None:
            raise ValueError(f"{compound}: no suitable stint found. Check the raw CSV and --window.")
        source = "perez_race_proxy" if selected["Session"].iloc[0] == "R" else "practice"
        chosen.append(selected.assign(Source=source))
    return pd.concat(chosen, ignore_index=True)


def summarize_priors(selected):
    return selected.groupby("Compound", sort=False, as_index=False).agg(
        Source=("Source", "first"),
        Driver=("Driver", "first"),
        Session=("Session", "first"),
        Stint=("Stint", "first"),
        LapNumbers=("LapNumber", lambda values: ",".join(values.astype(str))),
        NumberOfLaps=("LapNumber", "size"),
        FirstTyreAgeLaps=("TyreAgeAtLapStart", "first"),
        MedianLapTimeSeconds=("LapTimeSeconds", "median"),
        MedianEstimatedFuelKg=("EstimatedFuelKg", "median"),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument(
        "--window",
        action="append",
        nargs=5,
        metavar=("COMPOUND", "DRIVER", "SESSION", "FIRST", "LAST"),
        default=[],
        help="Use an exact window of at least three clean laps. Repeat for other compounds.",
    )
    args = parser.parse_args()

    overrides = {}
    for compound, driver, session, first, last in args.window:
        try:
            first, last = int(first), int(last)
        except ValueError:
            parser.error("--window FIRST and LAST must be lap numbers.")
        valid_session = (
            session in PRACTICE_SESSIONS or (compound, driver, session) == ("HARD", "PER", "R")
        )
        if (
            compound not in COMPOUND_CODES
            or driver not in ("VER", "PER")
            or not valid_session
            or first < 1
            or last - first + 1 < MIN_CLEAN_LAPS
            or compound in overrides
        ):
            parser.error(
                "--window needs a unique slick compound, VER or PER, and at least three laps. "
                "Race overrides are allowed for PER hard only."
            )
        overrides[compound] = (driver, session, first, last)

    raw_path = args.data_dir / "spanish_gp_2023_raw.csv"
    if not raw_path.is_file():
        parser.error(f"Missing {raw_path}. Run collect_data.py first with the same --data-dir.")
    laps = read_laps(raw_path)
    race = prepare_verstappen_race(laps)
    selected = choose_prior_laps(laps, overrides)
    priors = summarize_priors(selected)

    race.to_csv(args.data_dir / "verstappen_race_model.csv", index=False)
    selected.drop(columns="CleanTiming").to_csv(args.data_dir / "prior_laps.csv", index=False)
    priors.to_csv(args.data_dir / "pace_priors.csv", index=False)
    print(f"Race: {int(race['UseForFit'].sum())} observed lap times across {len(race)} race laps")
    print(race.loc[race["StintStart"], ["LapNumber", "Compound", "PriorTyreLaps"]].to_string(index=False))
    print(priors.to_string(index=False))
    if priors["Source"].eq("perez_race_proxy").any():
        print("The hard median is a Pérez race-lap proxy. It is in raw lap-time seconds.")


if __name__ == "__main__":
    main()
