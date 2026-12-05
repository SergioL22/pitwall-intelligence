"""DuckDB data-quality queries over the split-guarded Parquet snapshots."""

import argparse
from pathlib import Path

import duckdb
import pandas as pd

from pitwall.data.splits import Evaluation, Purpose, allowed_seasons

# Timing fields whose missing counts are reported per driver and race.
CHECKED_FIELDS: tuple[str, ...] = (
    "LapTime",
    "Time",
    "Compound",
    "TyreLife",
    "Stint",
    "TrackStatus",
)


def _snapshot_files(root: Path, seasons: tuple[int, ...]) -> list[str]:
    files: list[str] = []
    for season in seasons:
        files.extend(
            p.as_posix() for p in sorted(root.glob(f"season={season}/round=*/laps.parquet"))
        )
    return files


def lap_quality(
    root: Path, evaluation: Evaluation, purpose: Purpose
) -> pd.DataFrame:
    """Lap counts, pit flags and missing timing fields per season, round and driver.

    Only files inside the allowed seasons are passed to DuckDB, so a sealed
    season is never opened even when its files exist under ``root``.
    """
    files = _snapshot_files(root, allowed_seasons(evaluation, purpose))
    if not files:
        raise FileNotFoundError(f"No laps.parquet snapshots under {root} for this split")

    with duckdb.connect() as con:
        laps = con.read_parquet(files, hive_partitioning=True, union_by_name=True)
        return _summarize_laps(laps)


def _summarize_laps(laps: duckdb.DuckDBPyRelation) -> pd.DataFrame:
    present = set(laps.columns)
    missing_exprs = [
        (
            f'count(*) - count("{field}") AS missing_{field.lower()}'
            if field in present
            else f"count(*) AS missing_{field.lower()}"
        )
        for field in CHECKED_FIELDS
    ]
    pit_in = 'count("PitInTime")' if "PitInTime" in present else "0"
    pit_out = 'count("PitOutTime")' if "PitOutTime" in present else "0"
    sql = f"""
        SELECT
            CAST(season AS INTEGER) AS season,
            CAST("round" AS INTEGER) AS round,
            "DriverNumber" AS driver_number,
            count(*) AS laps,
            CAST(max("LapNumber") AS INTEGER) AS max_lap,
            {pit_in} AS pit_in_laps,
            {pit_out} AS pit_out_laps,
            {", ".join(missing_exprs)}
        FROM laps
        GROUP BY ALL
        ORDER BY season, round, driver_number
    """
    return laps.query("laps", sql).df()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("data/raw"))
    parser.add_argument(
        "--evaluation", type=Evaluation, default=Evaluation.DEVELOPMENT
    )
    parser.add_argument("--purpose", type=Purpose, default=Purpose.FIT)
    args = parser.parse_args()
    report = lap_quality(args.root, args.evaluation, args.purpose)
    with pd.option_context("display.max_rows", None, "display.width", 200):
        print(report.to_string(index=False))


if __name__ == "__main__":
    main()
