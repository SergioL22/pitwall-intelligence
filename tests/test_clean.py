"""SYNTHETIC fixture tests for lap cleaning flags."""

from pathlib import Path

import pandas as pd
import pytest

from pitwall.data.clean import clean_laps, clean_race
from pitwall.data.splits import Evaluation, Purpose


def _race() -> pd.DataFrame:
    """Two drivers, 5 laps. Driver 1 leads; driver 16 runs 0.5 s behind on lap 3."""
    rows = []
    for driver, offset in (("1", 0.0), ("16", 3.0)):
        for lap in range(1, 6):
            rows.append(
                {
                    "DriverNumber": driver,
                    "LapNumber": float(lap),
                    "LapTime": pd.Timedelta(seconds=90),
                    "Time": pd.Timedelta(seconds=90 * lap + offset),
                    "Compound": "MEDIUM",
                    "TyreLife": float(lap),
                    "TrackStatus": "1",
                    "PitInTime": pd.NaT,
                    "PitOutTime": pd.NaT,
                }
            )
    laps = pd.DataFrame(rows)
    for column in ("PitInTime", "PitOutTime"):
        laps[column] = pd.Series(pd.NaT, index=laps.index, dtype="timedelta64[ns]")
    d1 = laps["DriverNumber"] == "1"
    d16 = laps["DriverNumber"] == "16"
    laps.loc[d16 & (laps["LapNumber"] == 3), "Time"] = pd.Timedelta(seconds=270.5)
    laps.loc[d1 & (laps["LapNumber"] == 2), "PitInTime"] = pd.Timedelta(seconds=180)
    laps.loc[d1 & (laps["LapNumber"] == 3), "PitOutTime"] = pd.Timedelta(seconds=200)
    laps.loc[d1 & (laps["LapNumber"] == 4), "TrackStatus"] = "14"
    laps.loc[d16 & (laps["LapNumber"] == 5), "TrackStatus"] = "6"
    laps.loc[d16 & (laps["LapNumber"] == 4), "LapTime"] = pd.Timedelta(seconds=120)
    return laps


def _flag(cleaned: pd.DataFrame, driver: str, lap: int, column: str):
    row = cleaned[(cleaned["DriverNumber"] == driver) & (cleaned["LapNumber"] == lap)]
    return row[column].item()


def test_flags_mark_disturbed_laps_and_keep_every_row() -> None:
    laps = _race()
    cleaned = clean_laps(laps)

    assert len(cleaned) == len(laps)
    assert _flag(cleaned, "1", 1, "is_lap1")
    assert _flag(cleaned, "1", 2, "is_pit_in")
    assert _flag(cleaned, "1", 3, "is_pit_out")
    assert _flag(cleaned, "1", 4, "is_sc")
    assert _flag(cleaned, "16", 5, "is_vsc")
    assert _flag(cleaned, "16", 3, "is_traffic")
    assert _flag(cleaned, "16", 3, "gap_ahead_s") == pytest.approx(0.5)
    assert not _flag(cleaned, "16", 2, "is_traffic")  # 3.0 s behind
    assert _flag(cleaned, "16", 4, "is_outlier")  # 120 s vs 90 s median
    assert _flag(cleaned, "1", 5, "is_clean")
    assert _flag(cleaned, "1", 5, "tyre_age") == 5


def test_leader_has_no_gap_and_missing_columns_are_tolerated() -> None:
    laps = _race().drop(columns=["PitInTime", "PitOutTime", "TyreLife"])
    cleaned = clean_laps(laps)

    assert pd.isna(_flag(cleaned, "1", 2, "gap_ahead_s"))
    assert not cleaned["is_pit_in"].any()
    assert cleaned["tyre_age"].isna().all()


def test_clean_race_writes_processed_and_respects_seal(tmp_path: Path) -> None:
    raw = tmp_path / "raw"
    source = raw / "season=2022" / "round=01"
    source.mkdir(parents=True)
    _race().to_parquet(source / "laps.parquet", index=False)

    output = clean_race(2022, 1, raw, tmp_path / "processed")
    assert output.name == "laps_clean.parquet"
    assert "is_clean" in pd.read_parquet(output).columns

    with pytest.raises(ValueError):
        clean_race(2024, 1, raw, tmp_path / "processed")
    with pytest.raises(ValueError):
        clean_race(2024, 1, raw, tmp_path / "processed", Evaluation.FROZEN)
    with pytest.raises(FileNotFoundError):
        clean_race(2024, 1, raw, tmp_path / "processed", Evaluation.FROZEN, Purpose.SCORE)
