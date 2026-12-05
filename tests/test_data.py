import json
from types import SimpleNamespace
from unittest.mock import Mock

import pandas as pd
import pyarrow.parquet
import pytest

from pitwall.data import ingest
from pitwall.data.splits import Evaluation, Purpose, require_partition


@pytest.mark.parametrize("season", [2024, 2025])
def test_frozen_fit_rejects_test_partitions(season):
    with pytest.raises(ValueError):
        require_partition(Evaluation.FROZEN, Purpose.FIT, season)
    require_partition(Evaluation.FROZEN, Purpose.SCORE, season)


def test_rolling_fit_can_add_2024_but_not_2025():
    require_partition(Evaluation.ROLLING_REFIT, Purpose.FIT, 2024)
    with pytest.raises(ValueError):
        require_partition(Evaluation.ROLLING_REFIT, Purpose.FIT, 2025)


def test_ingest_writes_snapshot_and_reuses_it(tmp_path, monkeypatch):
    session = SimpleNamespace(
        load=Mock(),
        laps=pd.DataFrame(
            {
                "DriverNumber": ["1"],
                "LapNumber": [2.0],
                "LapTime": pd.to_timedelta(["90s"]),
                "Time": pd.to_timedelta(["180s"]),
                "TrackStatus": ["1"],
            }
        ),
    )
    load_session = Mock(return_value=session)
    monkeypatch.setattr(ingest.fastf1, "get_session", load_session)
    monkeypatch.setattr(ingest.fastf1.Cache, "enable_cache", Mock())

    output = ingest.ingest_race(2022, 1, tmp_path)
    table = pyarrow.parquet.ParquetFile(output).read()
    assert table.num_rows == 1
    provenance = json.loads(table.schema.metadata[b"pitwall.provenance"])
    assert provenance["season"] == 2022
    assert ingest.ingest_race(2022, 1, tmp_path) == output
    load_session.assert_called_once_with(2022, 1, "R")
    with pytest.raises(ValueError):
        ingest.ingest_race(2024, 1, tmp_path)
    load_session.assert_called_once()
