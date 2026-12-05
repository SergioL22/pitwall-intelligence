# PitWall Intelligence

A GPU-accelerated Formula 1 race strategy simulator with calibrated uncertainty, backtested on real races.

![CI](https://github.com/SergioL22/pitwall-intelligence/actions/workflows/ci.yml/badge.svg)

PitWall answers the question a race strategist faces under pressure: "Safety car on lap 32. Pit now or stay out?" It models the full field, not just one car, because strategy is about finishing position relative to rivals, not raw race time.

## Status

This project is in early development. Only the data layer is built so far.

**Built**
- Race lap ingestion from FastF1 into versioned Parquet snapshots, with provenance metadata and atomic writes.
- Chronological train, validation and test splits enforced in code, so test seasons cannot be read by accident.
- DuckDB data-quality report: lap counts, pit flags and missing timing fields per driver and race.
- Lap cleaning that flags lap 1, pit in and out laps, safety car, VSC, red flag, yellow, wet, traffic and outlier laps, and computes the gap to the car ahead. Rows are flagged, never deleted.
- Tests and CI on every push.

**Planned**
- Lap-time and tire degradation model with calibrated uncertainty.
- Pit loss, safety car hazard and overtaking models per circuit.
- Full-field Monte Carlo race simulator in JAX, vectorized for GPU.
- Strategy optimizer with live re-optimization under safety car and VSC.
- FastAPI service and a single Streamlit decision screen.
- Optional stretch goal: a reinforcement learning strategist trained in the same simulator.

## Quickstart

Developed on Linux (WSL2 Ubuntu). Requires Python 3.12 or newer.

```bash
git clone https://github.com/SergioL22/pitwall-intelligence.git
cd pitwall-intelligence
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
python -m pytest
```

Ingest a race (development seasons only: 2022 for fitting, 2023 for validation):

```bash
pitwall-ingest 2022 1
```

Flag the race laps (writes `data/processed/.../laps_clean.parquet`):

```bash
pitwall-clean 2022 1
```

Print the data-quality report for the fitting split:

```bash
pitwall-quality --evaluation development --purpose fit
```

## Evaluation design

Seasons are split chronologically and the split is enforced before any file is opened.

| Evaluation | Fit on | Validate or score on |
| --- | --- | --- |
| Development | 2022 | 2023 (validate) |
| Frozen | 2022, 2023 | 2024, 2025 (score) |
| Rolling refit | 2022 to 2024 | 2025 (score) |

The 2024 and 2025 test seasons stay sealed until the model and decision policy are frozen. This prevents tuning against the test set.

## Project structure

```
src/pitwall/
  data/
    ingest.py    FastF1 race laps to Parquet, with provenance and atomic writes
    clean.py     Cleaning flags, gap to the car ahead and tyre age per lap
    query.py     DuckDB data-quality report over split-guarded snapshots
    splits.py    Chronological season partitions and the guard that enforces them
tests/
  test_data.py   Ingestion and split guard tests
  test_clean.py  Cleaning flag tests on synthetic laps
  test_query.py  Data-quality query tests
PLAN.md          Full build plan, modeling decisions and evaluation design
```

## Data sources and usage

- [FastF1](https://github.com/theOehrly/Fast-F1): unofficial Python access to F1 timing data. Timing and lap data are available from 2018 onward.
- This is a non-commercial portfolio project. It is not affiliated with Formula 1 or any team.
- Raw data and the FastF1 cache are not committed to the repo. Run the ingest command to rebuild them locally.

## Roadmap

- [x] Repo scaffold, CI and tests
- [x] Race ingestion with provenance and split guards
- [x] Cleaning flags (pit laps, safety car and VSC laps, traffic, outliers, tire age)
- [ ] Features (compound C-number, fuel and race progress, track evolution)
- [ ] Lap-time model with uncertainty, plus a LightGBM quantile benchmark
- [ ] Pit loss and safety car hazard models
- [ ] NumPy reference simulator and JAX simulator with parity tests
- [ ] Strategy optimizer and lap-32 safety car scenario
- [ ] Sensitivity sweeps, Monte Carlo convergence and GPU benchmark
- [ ] Frozen evaluation on 2024 and 2025
- [ ] FastAPI service, Streamlit screen and Docker image
- [ ] Technical write-up and demo video

## Results

Results will be filled in only after the frozen evaluation runs.

| Metric | Value | Notes |
| --- | --- | --- |
| Lap-time MAE (s) | TBD | Held-out seasons |
| CRPS | TBD | Probabilistic accuracy |
| 90% interval coverage | TBD | Target is about 90% |
| Strategy backtest hit rate | TBD | Defined in PLAN.md |
| Simulations per second (GPU vs CPU) | TBD | JAX on GPU vs NumPy and JAX on CPU |

## Limitations

Lap times observed in races reflect how drivers chose to manage their tires, not pure tire physics, so the degradation model describes race behavior rather than the tire itself. Fuel effect and track evolution cannot be fully separated from public timing data. Wet races are excluded from the first version. The simulator is a research tool built on public data and is not a substitute for a team's internal models.

## Author

Sergio Lozano ([SergioL22](https://github.com/SergioL22))
