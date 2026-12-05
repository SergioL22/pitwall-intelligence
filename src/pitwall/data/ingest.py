"""Store development race laps as local Parquet snapshots."""

import argparse
import hashlib
import json
from pathlib import Path
from uuid import uuid4

import fastf1
import pyarrow
import pyarrow.parquet

from pitwall.data.splits import Evaluation, Purpose, require_partition


def ingest_race(
    season: int, round_number: int, root: Path, *, refresh: bool = False
) -> Path:
    """Fetch a development race and publish its Parquet file atomically."""
    purpose = Purpose.VALIDATE if season == 2023 else Purpose.FIT
    require_partition(Evaluation.DEVELOPMENT, purpose, season)
    if round_number < 1:
        raise ValueError("Round must be a positive integer")

    partition = root / f"season={season}" / f"round={round_number:02d}"
    output = partition / "laps.parquet"
    if output.exists() and not refresh:
        return output

    cache = root / "fastf1_cache"
    cache.mkdir(parents=True, exist_ok=True)
    fastf1.Cache.enable_cache(str(cache))
    session = fastf1.get_session(season, round_number, "R")
    session.load(laps=True, telemetry=False, weather=False, messages=False)
    laps = session.laps
    required = {"DriverNumber", "LapNumber", "LapTime", "Time", "TrackStatus"}
    if laps.empty or not required.issubset(laps.columns):
        raise ValueError(f"Missing required lap data for {season} round {round_number}")
    laps = laps.reset_index(drop=True)
    table = pyarrow.Table.from_pandas(laps, preserve_index=False)
    provenance = {
        "source": "FastF1",
        "fastf1_version": fastf1.__version__,
        "season": season,
        "round": round_number,
        "session": "R",
        "synthetic": False,
    }
    metadata = dict(table.schema.metadata or {})
    metadata[b"pitwall.provenance"] = json.dumps(provenance).encode()
    table = table.replace_schema_metadata(metadata)

    partition.mkdir(parents=True, exist_ok=True)
    staged = partition / f".{uuid4().hex}.parquet.tmp"
    try:
        pyarrow.parquet.write_table(table, staged)
        staged.replace(output)
    finally:
        staged.unlink(missing_ok=True)
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("season", type=int, choices=(2022, 2023))
    parser.add_argument("round", type=int)
    parser.add_argument("--root", type=Path, default=Path("data/raw"))
    parser.add_argument("--refresh", action="store_true")
    args = parser.parse_args()
    try:
        output = ingest_race(args.season, args.round, args.root, refresh=args.refresh)
    except ValueError as exc:
        parser.error(str(exc))
    with output.open("rb") as snapshot:
        digest = hashlib.file_digest(snapshot, "sha256").hexdigest()
    print(json.dumps({"path": str(output), "sha256": digest}))


if __name__ == "__main__":
    main()
