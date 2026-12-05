"""Add cleaning flags to raw race laps. Rows are flagged, never deleted.

Models filter on the flags, so every decision about what counts as a
representative lap stays visible and reversible.
"""

import argparse
from pathlib import Path
from uuid import uuid4

import pandas as pd

from pitwall.data.splits import Evaluation, Purpose, require_partition

# FastF1 TrackStatus is a string of status digits seen during the lap,
# for example "1" (green) or "14" (green, then safety car). VERIFY codes.
SC_CODE = "4"
RED_CODE = "5"
VSC_CODES = ("6", "7")
YELLOW_CODE = "2"
WET_COMPOUNDS = ("INTERMEDIATE", "WET")

TRAFFIC_GAP_S = 1.0  # ASSUMPTION: within 1.0 s of the car ahead counts as traffic
OUTLIER_RATIO = 1.07  # ASSUMPTION: slower than 107% of the race's green median

FLAGS: tuple[str, ...] = (
    "is_lap1",
    "is_pit_in",
    "is_pit_out",
    "is_sc",
    "is_vsc",
    "is_red",
    "is_yellow",
    "is_wet",
    "is_traffic",
    "is_outlier",
)


def _status_has(status: pd.Series, codes: tuple[str, ...]) -> pd.Series:
    text = status.fillna("").astype(str)
    hit = pd.Series(False, index=status.index)
    for code in codes:
        hit |= text.str.contains(code, regex=False)
    return hit


def _optional(laps: pd.DataFrame, column: str) -> pd.Series:
    if column in laps.columns:
        return laps[column]
    return pd.Series(pd.NA, index=laps.index, dtype="object")


def gap_ahead_seconds(laps: pd.DataFrame) -> pd.Series:
    """Gap to the car ahead when crossing the line at the end of each lap.

    Uses the session time at the end of the lap (``Time``) among cars that
    completed the same lap number. Leaders and laps with no ``Time`` get NaN.
    """
    seconds = pd.to_timedelta(laps["Time"]).dt.total_seconds()
    frame = pd.DataFrame({"lap": laps["LapNumber"], "t": seconds}, index=laps.index)
    ordered = frame.dropna(subset=["t"]).sort_values(["lap", "t"])
    gaps = ordered.groupby("lap")["t"].diff()
    return gaps.reindex(laps.index)


def clean_laps(laps: pd.DataFrame) -> pd.DataFrame:
    """Return a copy of ``laps`` with boolean flags, gap and tyre-age columns."""
    out = laps.copy()
    status = _optional(out, "TrackStatus")
    compound = _optional(out, "Compound").fillna("").astype(str).str.upper()

    out["is_lap1"] = out["LapNumber"] == 1
    out["is_pit_in"] = _optional(out, "PitInTime").notna()
    out["is_pit_out"] = _optional(out, "PitOutTime").notna()
    out["is_sc"] = _status_has(status, (SC_CODE,))
    out["is_vsc"] = _status_has(status, VSC_CODES)
    out["is_red"] = _status_has(status, (RED_CODE,))
    out["is_yellow"] = _status_has(status, (YELLOW_CODE,))
    out["is_wet"] = compound.isin(WET_COMPOUNDS)

    out["gap_ahead_s"] = gap_ahead_seconds(out)
    out["is_traffic"] = out["gap_ahead_s"] < TRAFFIC_GAP_S

    lap_s = pd.to_timedelta(out["LapTime"]).dt.total_seconds()
    out["lap_time_s"] = lap_s
    disturbed = out[
        ["is_lap1", "is_pit_in", "is_pit_out", "is_sc", "is_vsc", "is_red", "is_wet"]
    ].any(axis=1)
    reference = lap_s[~disturbed].median()
    out["is_outlier"] = lap_s.isna() | (lap_s > OUTLIER_RATIO * reference)

    out["tyre_age"] = pd.to_numeric(_optional(out, "TyreLife"), errors="coerce")
    out["is_clean"] = ~out[list(FLAGS)].any(axis=1)
    return out


def clean_race(
    season: int,
    round_number: int,
    raw_root: Path,
    out_root: Path,
    evaluation: Evaluation = Evaluation.DEVELOPMENT,
    purpose: Purpose | None = None,
) -> Path:
    """Flag one ingested race and write ``laps_clean.parquet`` atomically.

    In the development evaluation the purpose defaults to the season's role
    (2022 fit, 2023 validate), matching ``pitwall-ingest``.
    """
    if purpose is None:
        if evaluation is not Evaluation.DEVELOPMENT:
            raise ValueError("Pass --purpose for non-development evaluations")
        purpose = Purpose.VALIDATE if season == 2023 else Purpose.FIT
    require_partition(evaluation, purpose, season)
    partition = f"season={season}/round={round_number:02d}"
    source = raw_root / partition / "laps.parquet"
    if not source.exists():
        raise FileNotFoundError(f"Run pitwall-ingest first: {source} is missing")

    cleaned = clean_laps(pd.read_parquet(source))
    target_dir = out_root / partition
    target_dir.mkdir(parents=True, exist_ok=True)
    output = target_dir / "laps_clean.parquet"
    staged = target_dir / f".{uuid4().hex}.parquet.tmp"
    try:
        cleaned.to_parquet(staged, index=False)
        staged.replace(output)
    finally:
        staged.unlink(missing_ok=True)
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("season", type=int)
    parser.add_argument("round", type=int)
    parser.add_argument("--raw-root", type=Path, default=Path("data/raw"))
    parser.add_argument("--out-root", type=Path, default=Path("data/processed"))
    parser.add_argument("--evaluation", type=Evaluation, default=Evaluation.DEVELOPMENT)
    parser.add_argument("--purpose", type=Purpose, default=None)
    args = parser.parse_args()
    try:
        output = clean_race(
            args.season, args.round, args.raw_root, args.out_root,
            args.evaluation, args.purpose,
        )
    except (ValueError, FileNotFoundError) as exc:
        parser.error(str(exc))
    frame = pd.read_parquet(output, columns=["is_clean"])
    print(f"{output}: {int(frame['is_clean'].sum())} clean of {len(frame)} laps")


if __name__ == "__main__":
    main()
