"""Download lap timing data for Verstappen and Pérez at Spain 2023."""

import argparse
from pathlib import Path

import fastf1
import pandas as pd


DRIVERS = ("VER", "PER")
SESSIONS = ("FP1", "FP2", "FP3", "R")
LAP_COLUMNS = [
    "Driver",
    "LapNumber",
    "LapTime",
    "Stint",
    "Compound",
    "TyreLife",
    "FreshTyre",
    "PitInTime",
    "PitOutTime",
    "TrackStatus",
    "IsAccurate",
    "Deleted",
    "FastF1Generated",
]


def collect_session(session_code):
    session = fastf1.get_session(2023, "Spanish Grand Prix", session_code)
    session.load(laps=True, telemetry=False, weather=False, messages=True)

    session_laps = session.laps
    missing_drivers = set(DRIVERS) - set(session_laps["Driver"].dropna())
    if missing_drivers:
        names = ", ".join(sorted(missing_drivers))
        raise RuntimeError(f"{session_code}: no timing data for {names}.")

    laps = session_laps.loc[session_laps["Driver"].isin(DRIVERS), LAP_COLUMNS].copy()
    laps.insert(0, "Session", session_code)
    laps["LapTimeSeconds"] = laps.pop("LapTime").dt.total_seconds()
    return laps.sort_values(["Driver", "LapNumber"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    args = parser.parse_args()

    args.data_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = args.data_dir / "fastf1_cache"
    cache_dir.mkdir(exist_ok=True)
    fastf1.Cache.configure(cache_dir=str(cache_dir))

    sessions = []
    for session_code in SESSIONS:
        laps = collect_session(session_code)
        print(f"{session_code}: {len(laps)} laps across VER and PER")
        sessions.append(laps)

    output = args.data_dir / "spanish_gp_2023_raw.csv"
    pd.concat(sessions, ignore_index=True).to_csv(output, index=False)
    print(f"Saved {output}")


if __name__ == "__main__":
    main()
