"""SYNTHETIC fixture tests for the DuckDB lap-quality query."""

from pathlib import Path

import pandas as pd
import pytest

from pitwall.data.query import lap_quality
from pitwall.data.splits import Evaluation, Purpose


def _write(root: Path, season: int, round_number: int, laps: pd.DataFrame) -> None:
    partition = root / f"season={season}" / f"round={round_number:02d}"
    partition.mkdir(parents=True)
    laps.to_parquet(partition / "laps.parquet", index=False)


def _laps(driver: str, n: int, *, pit_lap: int | None = None) -> pd.DataFrame:
    lap_times = [pd.Timedelta(seconds=90)] * n
    lap_times[0] = pd.NaT  # lap 1 often lacks a LapTime in FastF1
    return pd.DataFrame(
        {
            "DriverNumber": [driver] * n,
            "LapNumber": [float(i + 1) for i in range(n)],
            "LapTime": lap_times,
            "Time": [pd.Timedelta(seconds=90 * (i + 1)) for i in range(n)],
            "Compound": ["MEDIUM"] * n,
            "TrackStatus": ["1"] * n,
            "PitInTime": [
                pd.Timedelta(seconds=90 * (i + 1)) if i + 1 == pit_lap else pd.NaT
                for i in range(n)
            ],
        }
    )


def test_lap_quality_counts_and_respects_seal(tmp_path: Path) -> None:
    _write(tmp_path, 2022, 1, pd.concat([_laps("1", 5, pit_lap=3), _laps("16", 4)]))
    _write(tmp_path, 2024, 1, _laps("1", 5))  # sealed season, must not be read

    report = lap_quality(tmp_path, Evaluation.DEVELOPMENT, Purpose.FIT)

    assert set(report["season"]) == {2022}
    row = report.set_index("driver_number").loc["1"]
    assert row["laps"] == 5
    assert row["max_lap"] == 5
    assert row["pit_in_laps"] == 1
    assert row["pit_out_laps"] == 0
    assert row["missing_laptime"] == 1
    assert row["missing_time"] == 0
    # Columns absent from the snapshot are reported as fully missing.
    assert row["missing_tyrelife"] == 5
    assert report.set_index("driver_number").loc["16", "laps"] == 4


def test_lap_quality_errors_when_split_is_empty(tmp_path: Path) -> None:
    _write(tmp_path, 2024, 1, _laps("1", 3))
    with pytest.raises(FileNotFoundError):
        lap_quality(tmp_path, Evaluation.DEVELOPMENT, Purpose.FIT)
