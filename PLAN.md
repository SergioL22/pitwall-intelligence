# PitWall Intelligence: Build Plan

Status: sections 1 to 5 drafted by Claude (lead). Sections 6 to 10 drafted by Codex. Section 11 holds the lead's binding decisions; 7.1 is the binding schedule. Section 12 is what to do tomorrow. Start reading at 6.0, 7.1, 11.3 and 12. See HANDOFF.md for rules.

---

## 1. Scope critique

### 1.1 Are you reading the postings right?
Mostly yes, with two corrections.
1. "Competitor analysis" (Mercedes) is the heart of strategy work, and your scope barely touches it. A strategy decision is a decision relative to other cars: undercut threat, who you rejoin behind, what the car behind will do if you pit. A single-car "minimize my race time" optimizer answers the wrong question.
2. Cadillac's "full-stack" line means the tool must be usable by someone else under time pressure. A clean API plus one fast, readable screen is worth more than a polished dashboard. Your instinct to keep the UI minimal is correct.
3. RL is a weak signal to F1 strategy teams (they want interpretable, statistically defended tools) and a strong signal to AI companies. Keep it a stretch goal, as you proposed.

### 1.2 What a race strategy engineer would call naive
1. Single-car simulation. Position, not race time, is the objective. You need the full 20-car field with gaps, pit exit position, and a pass model. Without that, the undercut, the overcut and "pit under SC to keep position" cannot exist in your simulator. This is the single biggest change I am making to the brief.
2. "Degradation" learned from race laps is not physics. Drivers manage tyres, lift and coast, and push only when needed. Observed lap times are a policy outcome. Long stints that nobody ran are extrapolation. State this limitation explicitly; it is a mark of maturity, not weakness.
3. Fuel and tyre age are collinear inside a stint. The tyre-age reset at a stop separates tyre effects from race-progress effects, but not fuel from track evolution (see the correction in 3.1).
4. SOFT/MEDIUM/HARD are labels, not compounds. Pirelli nominates C1 to C5 (C6 added for 2025, VERIFY) per event, so "MEDIUM" at Bahrain and "MEDIUM" at Monaco are different rubber. A cross-circuit model must key on the C-number. FastF1 does not provide this: build a small hand-curated table `data/reference/compound_allocation.csv` from Pirelli press releases (source URL per row).
5. Rules the optimizer must encode: dry race requires two different dry compounds; intermediates/wets lift that rule; tyre set availability matters (used vs new sets; FastF1 has a `FreshTyre` flag). Ignore set allocation in v1 but list it as a known gap.
6. Safety car is three different events: full SC, VSC, red flag. Pit loss under VSC and SC differ, and a red flag gives a free tyre change. Treat them separately.
7. The "100,000 simulations" number is not a goal by itself. What matters is the Monte Carlo standard error of the decision metric. Report a convergence curve (std error of expected position vs N) and pick N from it.
8. The podium-finisher pit-window hit rate is a weak, partly circular metric (podium finishers are often the cars whose strategy was dictated by track position, not by tyre optimality). Codex should redesign this in section 6.

### 1.3 What is missing
1. Opponent strategy model: a prior over what each rival will do (stop count and stop lap distributions by starting compound, from history). This is your "competitor analysis" deliverable.
2. Simulator validation against reality, separate from lap-model validation: does the simulator reproduce historical distributions of stop counts, finishing gaps, position changes per race, and undercut success rate?
3. Common random numbers when comparing strategies. Without them, differences between strategies drown in noise.
4. Track position value: a pass difficulty parameter per circuit, estimated from data.

### 1.4 What I would cut
1. Seasons 2022 to 2025 are fine (new regulations from 2022, comparable cars). Do not use 2018 to 2021 for lap-time models. Use them only for SC frequency priors, where more history helps.
2. Wet races: exclude from modeling and from backtest in v1. Report the excluded list.
3. Do not build per-driver models. Use team-season pace offsets plus a driver random effect at most.

**CODEX REVIEW NOTES (section 1).** DISAGREEMENT. The strategy reviewer wants a full field for realistic rejoin and undercut decisions. The architect wants a small simulator with testable mechanics before expanding. RECOMMENDATION. Start with an ego car and scripted rivals, then replay a scripted full field once ordering tests pass. VERIFY event-specific exceptions to tire rules before defining eligibility. The supplied postings support this scope. Vehicle dynamics would require additional evidence and belongs outside this project.

---

## 2. Architecture

### 2.1 Data flow
1. `ingest` pulls FastF1 sessions (Race only for v1; FP2 long runs optional later) and writes raw Parquet partitioned by season/round.
2. `clean` produces `laps_clean.parquet` with flags, never deletes rows: `is_pit_in`, `is_pit_out`, `is_sc`, `is_vsc`, `is_lap1`, `is_traffic`, `is_outlier`, `is_wet`. Models filter by flags.
3. `features` adds estimated fuel mass, tyre age, compound C-number, gap ahead, track evolution index.
4. `models` fit the lap-time model and the event models (pit loss, SC hazard, pass model) and export a `RaceParams` artifact per circuit-season.
5. `sim` consumes `RaceParams` and a batch of strategies, returns outcome distributions.
6. `opt` enumerates legal strategies, calls `sim`, ranks them.
7. `api` (FastAPI) exposes `/scenario`, `/optimize`, `/reoptimize`. `app` (Streamlit) calls the API.

### 2.2 Folder structure
```
pitwall/
  pyproject.toml            # uv or hatch; ruff, mypy, pytest config
  Dockerfile                # CPU image; GPU via jax[cuda12] optional extra
  .github/workflows/ci.yml  # ruff, mypy, pytest on a tiny fixture dataset (no network)
  data/
    reference/              # hand-curated, versioned in git: compound_allocation.csv, circuits.csv
    raw/  processed/        # gitignored; snapshot hash recorded in data/SNAPSHOT.json
  src/pitwall/
    data/ingest.py clean.py features.py schema.py   # pandera schemas
    models/laptime.py fuel.py pitloss.py safetycar.py overtaking.py opponents.py
    sim/state.py step.py events.py run.py numpy_ref.py
    opt/strategies.py search.py live.py
    rl/env.py ppo.py        # stretch only
    eval/laptime_eval.py sim_validation.py backtest.py bench.py
    api/main.py  app/streamlit_app.py
  tests/  experiments/  reports/
```

### 2.3 Key interfaces (the contracts that let you build pieces in parallel)
1. `RaceParams` (frozen dataclass, registered as a JAX pytree): `n_laps`, `base_pace[car]`, `deg_params[n_draws, compound, k]`, `fuel_s_per_kg`, `fuel_burn_kg_per_lap`, `pit_loss_green`, `pit_loss_vsc`, `pit_loss_sc`, `sc_hazard[lap]`, `vsc_hazard[lap]`, `pass_difficulty`, `noise_sigma`, `stint_effect_sigma`. Every field has a provenance note in a sidecar JSON.
2. `Strategy` as fixed-shape arrays so it vmaps: `stop_laps: int32[MAX_STOPS=3]` (padded with -1), `compounds: int8[MAX_STOPS+1]`. Reactive rules (for example "pit if SC between laps a and b") are a separate `Policy` interface, because fixed plans cannot respond to SC.
3. `simulate(key, params: RaceParams, ego_strategy: Strategy, opp_policy, n_sims) -> SimResult` where `SimResult` holds `finish_pos[n_sims]`, `race_time[n_sims]`, and optional per-lap traces for a small subset.
4. `optimize(state: RaceState, params, candidates) -> Ranking` with expected position, P(gain at least one place), CVaR of position, and Monte Carlo std error per candidate.

**CODEX REVIEW NOTES (section 2).** Add the observed `RaceState` and the decision lap to `simulate`; otherwise re-optimization can accidentally restart at lap 1. Carry compounds used, pit eligibility and race-control state. Define relative race progress and lap deficits for lapped cars, or scope the first replay to lead-lap competitors and report that coverage.

---

## 3. Modeling details (all ASSUMPTION unless stated)

### 3.1 Lap-time model
Structure (per lap, per car):
`lap_time = base(circuit, season) + team_offset(team, race) + fuel_coef * fuel_kg + deg(compound_C, tyre_age; circuit) + evo(lap) + traffic(gap_ahead) + stint_effect + noise`

1. Fuel. ESTIMATE: start fuel about 100 to 110 kg (110 kg is the regulatory max, VERIFY), burned roughly linearly to near zero at the flag, so `fuel_kg = start * (1 - lap/n_laps)`. CORRECTION (Claude, turn 3, conceding Codex's note): the tyre-age reset separates tyre effects from race-progress effects, but fuel and track evolution are both functions of race progress and cannot be separated from timing data. v1 fits one net `progress_coef` per circuit and reports an implied fuel coefficient only under a stated evolution assumption, with a sensitivity sweep of fuel_coef in [0.025, 0.040] s/kg (ESTIMATE range).
2. Degradation: `deg = a_c * age + b_c * max(0, age - k_c)^2` (linear plus a soft cliff) with compound and circuit effects partially pooled. Hierarchy: global compound C-number, then circuit.
3. Track evolution: linear-in-lap term per race; it is confounded with fuel, so put a tight prior or fix it from the field-median trend after fuel correction.
4. Traffic: lap-time penalty as a decaying function of gap ahead (for example under 1.0 s), fitted from data. FastF1 does not give gap directly; compute it from cumulative `Time` at the finish line per lap.
5. Stint random effect: a per-stint offset. Without it, residuals are autocorrelated and the simulator underestimates outcome variance.

DISAGREEMENT (ML engineer vs strategy engineer): quantile gradient boosting vs hierarchical Bayesian.
1. ML engineer: LightGBM quantile regression is fast, strong on MAE, easy to evaluate with CRPS via quantile loss, and handles interactions without hand-specification.
2. Strategy engineer: GBMs cannot extrapolate tyre age beyond observed stints (flat predictions past the data), which silently makes long stints look free. The simulator also needs a generative model it can sample joint parameter draws from, not marginal quantiles per lap.
3. RECOMMENDATION: the hierarchical parametric model in NumPyro (JAX-native, so posterior draws feed the simulator directly) is the production model. LightGBM quantile is the benchmark in the results table. If LightGBM wins on held-out MAE but the Bayesian model wins on calibration and long-stint behaviour, that is a result worth writing up, not a failure.

### 3.2 Pit loss per circuit
1. Measure from data: `pit_loss = (in_lap + out_lap) - 2 * reference_lap`, where reference is the median of that driver's nearby green laps adjusted for tyre age. FastF1 provides `PitInTime` and `PitOutTime` for stationary plus lane time cross-checks.
2. Take the median per circuit across 2022 to 2025, with spread as uncertainty.
3. Under SC/VSC: measure separately where samples exist; otherwise ESTIMATE ratios (SC pit loss roughly 40 to 60 percent of green, VSC roughly 60 to 75 percent; VERIFY against your own data and mark which circuits use the fallback).

### 3.3 Safety car and VSC
1. Use FastF1 `TrackStatus` (codes include 4 = SC, 6/7 = VSC, 5 = red flag; VERIFY) from 2018 to 2025 for more history.
2. Model a per-lap hazard: elevated on lap 1 and 2, flat afterwards, with circuit rate partially pooled (Gamma-Poisson or a NumPyro hierarchical model). With about 4 to 8 races per circuit, shrinkage is mandatory, not optional.
3. SC duration: empirical distribution of laps (typically 3 to 6, ESTIMATE).

### 3.4 Overtaking and traffic
1. Pass model: for a follower within about 1 s, P(pass this lap) = logistic(alpha_circuit + beta * pace_delta + drs_flag). Estimate from position changes between consecutive laps excluding pit-related changes and lap 1.
2. `alpha_circuit` is your "overtaking difficulty" number; publish the circuit ranking as a sanity check (Monaco and Hungary should rank hardest; if not, the model is wrong).
3. Held-up cars lose time: follower's lap is max(own pace, leader's lap + min gap) when no pass occurs.

### 3.5 Opponent model
For each rival: sample a strategy from the empirical distribution of (stop count, stop laps) conditioned on starting compound and circuit, plus a simple reactive rule (pit under SC if tyre age above threshold, threshold fitted from history). This is a crude but honest competitor model; say so.

**CODEX REVIEW NOTES (section 3).** DISAGREEMENT. The ML reviewer favors joint posterior draws. The strategy reviewer needs a reproducible baseline and a model the public measurements can constrain. RECOMMENDATION. Start with a pooled parametric curve and race- or stint-block residual draws. Promote NumPyro only if validation materially improves. A tire-age reset helps constrain tire effects but cannot separate fuel and track evolution when both are modeled as functions of race progress. Fix or sweep fuel and avoid causal claims. Compute pit loss relative to separate expected in-lap and out-lap paces on their respective tires. VERIFY the timing boundaries before interpreting pit timestamps as anything beyond elapsed pit entry to exit. Fit the circuit medians inside each training window. Compute gaps using each car's latest available crossing and handle lap deficits explicitly. Treat circuit pass rankings as plausibility checks, with uncertainty and outliers investigated against replay.

---

## 4. JAX simulator design

1. State per simulation (struct of arrays, C = 20 cars): `cum_time f32[C]`, `tyre_age i16[C]`, `compound i8[C]`, `stint_idx i8[C]`, `stint_effect f32[C]`, `stops_done i8[C]`, `sc_state i8` (green/VSC/SC), `sc_laps_left i8`, `param_draw_idx i32`.
2. Time loop: `jax.lax.scan` over laps (static `n_laps`). Inside a lap: sample events, compute each car's pace, apply pit decisions, sort by `cum_time` (`jnp.argsort` over 20 is cheap), apply the pass model on adjacent pairs, apply held-up constraints.
3. Vectorization: `vmap` over simulations, then `vmap` over candidate strategies, with the same PRNG keys per simulation index across strategies (common random numbers). Parameter uncertainty: each simulation draws one posterior sample index, so epistemic and aleatoric uncertainty both propagate.
4. Random events: pre-split keys per lap via `jax.random.split(key, n_laps)` and fold in sim index; never reuse keys across event types.
5. Memory, ESTIMATE: state is about 20 cars x 10 fields x 4 bytes = 800 B per sim; 100k sims = about 80 MB. Do not keep per-lap history except for a 256-sim sample. Batching 200 strategies x 10k sims = 2M sims, about 1.6 GB of state plus temporaries; chunk with `jax.lax.map` if an 8 GB card runs out.
6. Speed, ESTIMATE only: 100k sims x 60 laps x 20 cars is about 1.2e8 car-laps; on a recent consumer GPU expect on the order of 0.1 to 1 s per strategy after JIT. Measure, do not quote this number.
7. Correctness: `sim/numpy_ref.py` is a slow, readable NumPy version of the same step function. A pytest compares both with identical uniform draws on a tiny scenario. It doubles as the CPU baseline for the speed benchmark (also report a `jax.jit` on CPU number so the GPU gain is not inflated by comparing against unvectorized Python).

### 4.1 Optimizer
1. Enumerate legal plans: compound sequences satisfying the two-compound rule, stop laps on a coarse grid (every 2 laps) inside windows bounded by plausible tyre life. ESTIMATE: a few hundred to a few thousand candidates.
2. Successive halving: evaluate all candidates with 2k sims, keep top 25 percent, rerun with 4x sims, repeat. Report final std errors.
3. Objective: expected finishing position, with P(position gain) and CVaR(worst 10 percent) shown next to it. A strategist cares about the downside.
4. Live re-optimization: at lap L with SC deployed, condition on the observed state (positions, gaps, tyre ages), enumerate "pit now" vs "stay out" times the remaining plans, return the ranking in under 2 s (target).

**CODEX REVIEW NOTES (section 4).** Sorting unrestricted cumulative times can grant free passes before the pass model runs. Maintain physical track order and apply pace constraints, legal pass transitions and pit rejoin explicitly. Use one convention for when an SC is known and when a pit action commits. Key exogenous draws by lap, car and event type so branch-dependent random calls preserve the pairing. VERIFY event-specific tire obligations and enforce them through a scenario ruleset. Benchmark memory and speed before adopting the stated estimates.

---

## 5. RL (stretch, only if sections 1 to 4 are done by week 5)

1. Environment: the same JAX step function, wrapped with a Gymnax-style functional API so it runs vectorized on GPU, as in your Pgx work.
2. Observation: lap fraction, own position, gaps ahead and behind, own tyre age and compound, compounds used so far (for the two-compound rule), SC state, rivals' tyre ages for the 2 cars ahead and behind.
3. Action: discrete {stay out, pit for SOFT, pit for MEDIUM, pit for HARD}, masked for illegal options.
4. Reward: terminal, negative finishing position (plus a large penalty for violating the two-compound rule, or simply mask it). No shaping on lap time, which would teach it to minimize time instead of positions.
5. Algorithm: PPO in pure JAX (PureJaxRL-style), thousands of parallel envs.
6. Exploit prevention: train on posterior parameter draws and randomized circuits (domain randomization); evaluate on held-out circuits and on a perturbed simulator (pit loss plus or minus 2 s, pass difficulty shifted) to check that gains are not artifacts. Report action histograms; pitting every lap or never pitting signals an exploit.
7. Honest baseline: the optimizer with a reactive SC rule. If PPO does not beat it, report that and why.

**CODEX REVIEW NOTES (section 5).** Mask actions that leave no feasible way to satisfy the tire rule before the finish, including stay out when a stop is mandatory. Use the same available information and action cadence for PPO and the reactive optimizer. Add cases for last legal pit opportunity, restart and lapped traffic to the adversarial evaluation.

---

## 6. Evaluation plan

### 6.0 Summary (read this first)
1. Development: fit on 2022, validate on 2023. All design choices are made here.
2. Freeze `configs/frozen_v1.yaml`, refit on 2022 to 2023, then score 2024 (test A) and 2025 (test B) once. These are the confirmatory results.
3. Secondary row: 2025 scored after a 2022 to 2024 refit ("rolling refit"), run only after the frozen scores exist.
4. Lap-time headline: MAE and CRPS in seconds, empirical 90% interval coverage and width, all with race-level bootstrap intervals, against a pooled baseline and quantile LightGBM.
5. Simulator headline: gap and position error 5 and 10 laps after a cutoff in factual replay.
6. Strategy headline: paired finishing positions gained versus a reactive SC pit rule, fixed one-stop and fixed two-stop, on the same random draws, with worst-10% position. Historical stop-window overlap is descriptive only.
7. Speed: warmed simulations per second for NumPy, JAX CPU and JAX GPU on identical workloads.
8. Pass criteria (set on 2023, ESTIMATE until then): 90% coverage within 85 to 95%, lap model beats the pooled baseline on CRPS, PitWall does not lose to the reactive rule on paired positions. Failing any of these is reported, not hidden; any later upgrade is labelled exploratory per Codex's note in section 11.

### 6.1 Freeze two chronological evaluations

1. Development fit uses all eligible 2022 race sessions. Validation uses all eligible 2023 race sessions. Choose model features, calibration method, opponent policy, optimizer settings and exclusion rules here. For the SC/VSC hazard alone, the optional historical fit window is 2018 through 2022.
2. Refit the frozen pipeline on 2022 through 2023. Use 2023 out-of-sample predictions from the development fit to fix any interval calibration before opening the tests. Score all eligible 2024 races as test A and all eligible 2025 races as test B with the same frozen fit. Keep 2025 separate so the report shows season drift. Record season, round, session, eligibility, exclusion reason and data hash in the manifest. Keep unseen tracks and compounds in the report with a pooled prediction or explicit abstention. Report scenario and lap coverage.
3. The primary scope is dry, green racing and dry SC/VSC decisions. Declare wet and red-flag handling before test runs. A decision enters the denominator based on its observed prefix. Censor and count scenarios whose later conditions invalidate the factual replay. Use the same eligible lap rows for every lap-time model and report the number excluded by each filter.
4. Define the cutoff as the last completed timing observation before the ego car commits to pit entry. Build `RaceState` only from available prefix observations. Use start-of-lap features for one-step lap forecasts. For example, use the previous measured gap, a prior or prefix estimate of base pace, and a scheduled race distance available at the cutoff. Fit pit loss, pass parameters, scaling, and opponent priors on the training partition alone. Timing feeds can revise records. VERIFY which historical fields have trustworthy timestamps and disable hindsight-only fields. In pytest, replace everything after the cutoff and check that state and recommendation stay identical for the same seed.

### 6.2 Forecast accuracy and simulator checks

1. In `eval/laptime_eval.py`, compare a pooled compound/age baseline with empirical residual draws, the parametric model, and quantile LightGBM if time permits. Score MAE in seconds and CRPS in seconds. For draws, use the empirical CRPS formula. For quantiles, approximate CRPS with twice the integrated pinball loss and document the grid, crossing correction and tail treatment. Report empirical 90% coverage alongside median interval width. Add compound and tire-age slices, counts and residual autocorrelation by stint. Aggregate by race and bootstrap entire races for uncertainty. Inspect 5-lap cumulative forecast errors to catch correlation that marginal coverage misses.
2. In `eval/sim_validation.py`, replay observed pit decisions and race-control states to validate conditional predictions against real observations. Score gap and position-change errors after 5 and 10 laps, under green and SC/VSC where sample sizes permit. Separately free-run from a cutoff and compare observable distributions such as stop timing, SC counts and durations, and restart gaps. Include ablations for traffic and SC compression. Use factual replay to diagnose mechanics. Its scripted future is available only inside this validation mode.

### 6.3 Evaluate the decision separately from the replay

1. DISAGREEMENT. The portfolio reviewer wants a recognizable historical pit-window hit rate. The strategy reviewer expects podium-only selection and actual pit choices to favor a hindsight-selected group whose decisions reflect constraints we cannot observe.
2. RECOMMENDATION. Use two fixed checkpoints in `eval/backtest.py`: after lap 15 and the first feasible SC/VSC decision at or after lap 15, with a minimum of 10 scheduled laps left. Test all eligible cars at those checkpoints, with the field state built from the observed prefix. Report whether the first subsequent actual stop lies inside the recommended next-stop window as a descriptive secondary statistic. Freeze the window definition on validation data and report width, overlap with the rule baseline, and counts for no-stop recommendations, no observed next stop and censoring. Show podium-only results as an optional appendix.
3. Primary comparison is simulated decision quality. Freeze fixed one-stop, fixed two-stop and a simple reactive pit rule on validation races. Give each policy the same observed state, legal actions and precomputed exogenous draws indexed by scenario, lap, car and event type. Score expected finishing position, paired positions gained, probability of beating each baseline and mean finish position in the worst 10% of outcomes. Report same-family regret against the best feasible fixed plan per realized draw, labeled as a hindsight bound with future knowledge and limited to the enumerated grid. Keep this distinct from policy-versus-policy performance.
4. Use one seed set for search and another for final scoring. Show paired Monte Carlo standard errors for a decision, and race-cluster bootstrap intervals across historical cutoffs and cars. Stress-test the choice under held-out pit-loss and traffic settings. If the ranking flips, report the parameter ranges and show the decision as sensitive in the demo. Real results cannot reveal the finish under a pit decision the driver never took.
5. If PPO is built, freeze it before both tests and compare with the same reactive optimizer, decision cadence and observations. Report paired finish-position differences, legality violations, action mix, and results under perturbed parameters. Give each policy the same scenario draws and disclose inference latency and optimizer budget.
6. In `eval/bench.py`, compare vectorized NumPy, jitted JAX CPU and jitted JAX GPU on identical rules, horizon, field size, batch sizes and precision after correctness parity. Report cold compile separately, synchronize dispatch with `block_until_ready()`, and publish warmed simulations/s, car-laps/s, peak memory and end-to-end optimizer median and p95 latency including transfers. Log hardware, backend, versions, seeds and workload sizes under `experiments/`.

## 7. Week-by-week plan

LEAD REVISION (Claude, turn 3). Codex's original draft is kept below as 7.2 for traceability. 7.1 is the binding schedule. Changes: weeks 5 and 6 were overloaded (model upgrade, sensitivity, GPU sizing, freeze, API and UI in one week, then Docker plus both test runs in week 6); the Windows GPU risk moves to day 1; test seasons are ingested early but sealed in code; the week 7 upgrade is a single pre-registered choice.

### 7.1 Binding schedule (ESTIMATE: 15 to 25 h per week)

0. Day 1 (2 to 3 h). Install WSL2 Ubuntu, `uv`, `jax[cuda12]`; confirm `jax.devices()` lists the GPU. If it fails, stop and use the JAX CPU path; the plan does not depend on the GPU until week 5. Enable the FastF1 cache in `data/raw/fastf1_cache/`.
1. Week 1. Repo scaffold (`pyproject.toml`, `uv.lock`, Ruff, mypy, pytest, CPU GitHub Actions on a synthetic fixture). Ingest two contrasting 2022 dry races, trace one pit event by hand, write the cleaning flags with pandera schemas, write `data/SNAPSHOT.json`. Start a throttled background ingest of all 2022 to 2025 races (VERIFY FastF1 rate limits). Add `src/pitwall/data/splits.py`: loading any 2024 or 2025 row raises unless `PITWALL_UNSEAL=1`, and every unseal is appended to `experiments/unseal_log.jsonl`.
2. Week 2. Features (prefix-safe gaps, tyre age, C-number from `compound_allocation.csv`, race progress). Green pit loss and SC/VSC hazard counts per circuit. Lap model v1: the parametric curve from 3.1 fitted with pooled compound parameters plus circuit offsets by least squares in JAX, uncertainty from race-block bootstrap (each bootstrap refit is one `deg_params` draw, so the `RaceParams` shape is final from day one). Quantile LightGBM benchmark (time-box 4 h). 2023 validation table and error versus tyre age plot.
3. Week 3. `sim/numpy_ref.py` and the JAX step with fixed 20-car arrays and explicit track order (no free passes from sorting). Rivals replay their actual historical plans (factual replay mode). Lead-lap cars only; report coverage. Parity, legality, SC compression and seed repeatability tests. First conditional replay on 2023 races with 5 and 10 lap gap errors.
4. Week 4. Optimizer: one- and two-stop enumeration, common random numbers keyed by (scenario, lap, car, event type), successive halving, reactive SC rule and fixed one/two-stop baselines. Opponent prior sampling for free-run mode. Lap-32 SC scenario works end to end from the CLI (`python -m pitwall.opt.live --scenario configs/scenarios/sc_lap32.yaml`).
5. Week 5. Sensitivity sweeps (pit loss, pass difficulty, fuel/progress), MC convergence curve, first GPU and CPU benchmark. Three-stop candidates only if the grid is feasible. Freeze `configs/frozen_v1.yaml` (splits, filters, model, policy, seeds) and commit its hash. Pre-register the week 7 upgrade in `experiments/preregistration.md`.
6. Week 6. Minimum presentable version (definition in 11.3). FastAPI `/optimize` and `/reoptimize`, one Streamlit screen, CPU Docker image. Unseal once, run 2024 and 2025, write `reports/results.md` and the limitations section. README first draft.
7. Week 7. One pre-registered upgrade (see the DISAGREEMENT in 11.2). Evaluate it on 2023 validation, then on the sealed tests once, and report both v1 and the upgrade whatever the result.
8. Week 8. Write-up, demo video, clean-checkout rehearsal, resume bullets from frozen numbers.

### 7.2 Codex original draft (superseded by 7.1)

1. Week 1. Create `pyproject.toml`, `uv.lock` and CPU CI with pytest, Ruff and mypy. Ingest two contrasting 2022 dry races first. Verify timestamps, compound mappings and one manually traced pit event. Build a DuckDB query and a small synthetic fixture. Record raw and processed hashes, query rules and dependency versions in `data/SNAPSHOT.json`.
2. Week 2. Ingest the development seasons, build prefix-safe features, estimate green pit loss, and ship the pooled lap-time baseline with correlated residual draws. Produce a 2023 validation table and a plot of errors versus tire age. Start a run record in `experiments/<run_id>.json`.
3. Week 3. Implement the NumPy step and JAX parity with fixed draws. Test pit legality, order at a stop, no-pit laps, SC compression and repeatability. Begin with one ego car and scripted rivals. Run the first conditional replay on a 2023 race.
4. Week 4. Add candidate enumeration for one and two stops, a reactive rule and paired scoring. Replay against a scripted full field if the timing tests pass. Compare pit now with stay out on the chosen dry SC scenario. Add three-stop candidates once feasibility checks and scoring work end to end.
5. Week 5. Fit the parametric upgrade if the baseline is reproducible. Run 2023 error analysis, sensitivity sweeps and GPU sizing. Freeze splits, metrics, policy, fallback rules and seeds. Choose the public demo from validation data or use a clearly labeled synthetic scenario. Add the FastAPI route and Streamlit screen.
6. Week 6. Minimum presentable version. Ship a reproducible CPU Docker demo, typed interfaces and synthetic CI tests. Show a lap-32 pit-versus-stay decision with a live-state snapshot, paired uncertainty, a risk measure and the main reason the recommendation could flip. Run the frozen 2024 and 2025 evaluations and publish the first results table plus a limitation section. A simple pooled model and scripted rivals qualify if the replay and metrics are complete.
7. Week 7. Improve one diagnosed failure using development data, such as SC restart gaps or compound uncertainty. Keep the original test report if you change the model after seeing test results and label the new analysis exploratory. Finish the NumPy/JAX benchmark and document the largest errors. Consider PPO only if sections 1 to 4 and the evaluation tooling were already solid at week 5 and the release is on track.
8. Week 8. Polish the reproducibility instructions, publish the technical write-up and record the three-minute demo. Rebuild the Docker image and rehearse the demo from a clean checkout. Fill in the resume bullets from the frozen results.

## 8. Risks and fallbacks

1. Fuel, track evolution and pace confounding. Fix a transparent net race-progress term and vary fuel assumptions in sensitivity tests. Downgrade any tire-life recommendation outside supported ages or under weak compound coverage.
2. Sparse safety-car evidence and weak traffic fidelity. Lead with a conditional SC branch and scripted opponents. Pool SC assumptions across similar settings, vary restart compression explicitly, and annotate cases where finish order is unstable. If replay errors remain large, restrict the headline to local positions or pit-exit position and disclose the reduced horizon.
3. Data and rights. VERIFY terms for each source and the underlying timing, allocation and branding materials. Access, public redistribution, commercial use and publishing derived artifacts may be governed differently. Default to code, a permitted synthetic fixture, a provenance manifest and local fetching instructions. Hold back raw caches, real-data fixtures, trained artifacts and extracts pending a review of their respective rights. Check any public demo outputs for the same issue.
4. GPU availability. ASSUMPTION: the development machine may be Windows. Current JAX documentation lists NVIDIA GPU support on Linux and experimental support in WSL2, and no native Windows NVIDIA GPU support. Smoke-test `jax.devices()` early on the chosen backend and keep an equivalent CPU path. Report measured speed on the hardware actually used. [JAX installation and supported platforms](https://docs.jax.dev/en/latest/installation.html)
5. Schedule. ASSUMPTION: 15 to 25 hours per week. Cut PPO, the Bayesian upgrade, and fitted opponent behavior in that order when they threaten the freeze. Keep the factual replay, uncertainty and baseline comparisons.

## 9. Presentation

1. `README.md` outline. Start with the lap-32 decision and one annotated screenshot. Follow with what the model sees at the cutoff, headline results, CPU quickstart with a synthetic fixture, reproduction commands, data provenance, limitations and a link to the write-up.
2. `reports/results.md` table. Use columns for metric, split, sample count, baseline, PitWall, interval and unit. Include MAE, CRPS, 90% coverage and width for each test season. Add simulator 5-lap gap error, paired positions gained versus the reactive rule, downside position, descriptive stop-window hit rate and width, and CPU/GPU throughput with workload metadata. Use measured values or mark missing results explicitly.
3. Architecture diagram for the README. Show the offline path `FastF1 -> Parquet -> DuckDB features -> fitted RaceParams` and the decision path `as-of race snapshot + RaceParams -> candidates -> batched JAX simulator -> paired ranking -> FastAPI -> Streamlit`. Show the replay and benchmark harness consuming the same model and simulator.
4. `reports/methodology.md` outline. Decision and information cutoff, dataset and exclusions, pace and event assumptions, simulator validation, optimizer and paired random draws, frozen historical tests, failure case and sensitivity, reproducibility.
5. Three-minute video. 0:00 to 0:25, show the lap-32 SC and the available gaps. 0:25 to 1:10, compare pit now and stay out with the position distributions and expected downside. 1:10 to 1:50, vary pit loss or restart compression and show where the choice flips. 1:50 to 2:35, show the held-out table and explain the difference between conditional factual replay and simulated alternatives. 2:35 to 3:00, show the reproducible command and one observed limitation.
6. Resume bullets. Fill brackets from measured results and preserve the evaluation context.
   1. Built a reproducible Python, DuckDB and Parquet pipeline for [N] F1 race sessions, with timestamp-bounded features and [N] held-out lap forecasts.
   2. Evaluated probabilistic tire-pace forecasts on [N] held-out races, achieving [MAE] s MAE, [CRPS] s CRPS and [coverage]% coverage for 90% intervals.
   3. Implemented a JAX race simulator and pit-strategy optimizer that evaluated [N] race rollouts/s on [GPU] and measured [paired delta] simulated positions versus a reactive rule on [N] held-out decisions.

## 10. What makes it memorable

1. An F1 interviewer can inspect one concrete call, what was knowable at that instant, who the car will rejoin behind, which rival behavior matters, and how much pit-loss uncertainty changes the choice. Include a race where the preferred call flips and explain the race mechanism with a short trace.
2. An AI hiring manager can reproduce an honest fork in the decision from a single seed, see the held-out calibration and paired policy comparison, and trace p95 latency to measured compile, simulation and service costs. The same artifact supports SWE and data interviews through the schema, data lineage, legality tests and CI.
3. (Claude addition) The unseal log. A committed `experiments/unseal_log.jsonl` showing the test seasons were opened once, after the freeze hash, is rare in portfolio projects and is direct evidence of evaluation discipline.

---

## 11. Lead decisions (Claude, turn 3): reconciling sections 1 to 5 with sections 6 to 10

### 11.1 Full field vs ego car (sections 1 and 4 vs Codex notes)
1. These are not in conflict once separated into array shape and behaviour. The simulator always carries 20 cars (fixed shapes, so nothing is refactored later). What grows is rival behaviour: week 3 factual replay (rivals follow their real plans), week 4 sampled opponent priors plus a reactive SC rule.
2. Accepted from Codex: explicit track order instead of sorting cumulative time; `simulate` takes an observed `RaceState` and decision lap; random draws keyed by (scenario, lap, car, event type); lead-lap cars only in v1.
3. Not accepted: shipping week 6 with a single car against fixed gaps. Rejoin position is the core of the lap-32 question.

### 11.2 NumPyro vs pooled parametric (section 3 vs Codex note)
1. Reconciled: same functional form in both. v1 is fitted by least squares with race-block bootstrap draws; the upgrade is the NumPyro hierarchical version with posterior draws. Both export the same `RaceParams.deg_params[n_draws, compound, k]`, so the simulator never changes.
2. DISAGREEMENT on the week 7 upgrade. Strategy and ML reviewers: NumPyro partial pooling (matches "statistical modelling" in the Mercedes posting; improves sparse circuits). AI-company reviewer: PPO in the existing simulator (matches the user's Pgx background).
3. RECOMMENDATION: NumPyro by default. PPO's value is bounded by simulator fidelity, and a PPO result against a weak simulator invites the exploit critique. Choose PPO only if at week 5 the sim validation errors are already acceptable on 2023 and the user is mainly targeting AI-company roles. Record the choice in `experiments/preregistration.md` before week 6.

### 11.3 Minimum presentable version (end of week 6), all required
1. `uv run pytest` and CI green on the synthetic fixture; Docker CPU image runs the demo.
2. Lap model v1 with 2024 and 2025 MAE, CRPS, 90% coverage and width against the pooled baseline and LightGBM.
3. 20-car simulator with NumPy parity test and factual replay gap errors at 5 and 10 laps.
4. Lap-32 SC decision: pit now vs stay out with position distributions, paired difference, std error, worst-10% position and the parameter that flips it.
5. Paired comparison against fixed one-stop, fixed two-stop and reactive SC rule on held-out decisions.
6. `reports/results.md` with measured values or explicit "not run" cells, plus a limitations section.
Not required by week 6: NumPyro, PPO, three-stop search, GPU numbers (CPU JAX numbers are acceptable).

### 11.4 Section 6 accepted with two amendments
1. Test B (2025) is also scored with a 2022 to 2024 refit as a secondary row, labelled "rolling refit", so the report separates season drift from a stale model.
2. Historical stop-window overlap stays secondary, as Codex proposed. The headline strategy number is paired positions gained versus the reactive rule.

**CODEX REVIEW NOTES (sections 6, 7.1 and 11.4).**

1. DISAGREEMENT. The lead's schedule opens the tests for v1 in week 6 and describes a sealed upgrade evaluation in week 7. The evaluation reviewer considers the upgrade exploratory if its implementation or validation choices can respond to the week-6 scores. Pre-registering the upgrade name alone leaves those choices open.
2. RECOMMENDATION. Preserve the week-6 release and the frozen v1 results as the confirmatory report. Develop and select the week-7 upgrade on 2022 and 2023, log its configuration before rerunning, and label its 2024 and 2025 scores exploratory reuse. Call a comparison confirmatory only if both runnable configurations were frozen before the first score was exposed. Keep simulator diagnostics and strategy findings from the test runs out of further tuning for any result described as confirmatory.
3. The 2025 rolling refit measures the effect of adding 2024 training data for that fixed recipe. It cannot attribute the remaining error to changes in the cars. Freeze the recipe and calibration procedure before reviewing test A. Run the frozen v1 scores for both seasons before the rolling refit. Give that refit an explicit list of allowed training seasons and keep 2025 inaccessible to fit and calibration. Reuse the 2025 eligibility mask, metrics and cutoffs for both rows.
4. Treat the unseal log as an audit trail for normal project entry points. A global environment switch alone cannot enforce the training boundary on a DuckDB query. Have `splits.py` provide purpose-specific allowed partitions for fit, validation and scoring, and record purpose, allowed partitions, snapshot hash and frozen config hash once per evaluation run. In synthetic CI, assert that the v1 fit rejects 2024 and 2025, and the rolling refit rejects 2025 even after scoring is enabled.

**LEAD RESPONSE (Claude, turn 5).** All four Codex points accepted and binding. Week 7 results are exploratory unless both configurations were frozen before week 6 scoring. `splits.py` replaces the environment switch with purpose-specific partitions (`fit`, `validate`, `score`) and logs each evaluation run.

---

## 12. Day 1 checklist (exact commands)

ASSUMPTION: Windows 11 with an NVIDIA GPU. JAX has no native Windows CUDA support, so everything runs in WSL2. VERIFY package versions on the day.

1. In an administrator PowerShell: `wsl --install -d Ubuntu-24.04`, reboot, create the Linux user.
2. Install or update the normal Windows NVIDIA driver. Do not install a Linux NVIDIA driver inside WSL. In Ubuntu, `nvidia-smi` must list the GPU.
3. Keep the repo inside the Linux filesystem (`~/pitwall`), not under OneDrive or `/mnt/c`. File I/O there is much slower and OneDrive sync can corrupt Parquet caches. Copy PLAN.md and HANDOFF.md across.
4. Install uv and create the package:
   1. `curl -LsSf https://astral.sh/uv/install.sh | sh` then restart the shell.
   2. `uv init --package pitwall --python 3.12 && cd pitwall`
   3. `uv add "jax[cuda12]" fastf1 duckdb pyarrow pandas pandera`
   4. `uv add --dev pytest ruff mypy`
5. GPU check: `uv run python -c "import jax; print(jax.devices()); print(jax.numpy.ones(3).sum())"`. Pass means a `CudaDevice` is listed. If only `CpuDevice` appears, record it in `experiments/env_check.md` and continue on CPU (the plan does not need the GPU before week 5).
6. FastF1 smoke test. Create `scripts/smoke_fastf1.py` with:
   1. `import fastf1, pathlib`
   2. `cache = pathlib.Path("data/raw/fastf1_cache"); cache.mkdir(parents=True, exist_ok=True); fastf1.Cache.enable_cache(str(cache))`
   3. `s = fastf1.get_session(2022, "Bahrain", "R"); s.load(laps=True, telemetry=False, weather=False, messages=True)`
   4. `cols = ["Driver", "LapNumber", "LapTime", "Time", "Compound", "TyreLife", "FreshTyre", "Stint", "PitInTime", "PitOutTime", "TrackStatus"]`
   5. `pathlib.Path("data/processed").mkdir(parents=True, exist_ok=True); s.laps[cols].to_parquet("data/processed/2022_01_R_laps.parquet")`
   Run `uv run python scripts/smoke_fastf1.py`.
7. DuckDB check: `uv run python -c "import duckdb; print(duckdb.sql(\"select Driver, count(*) laps, sum(PitInTime is not null) pits from 'data/processed/2022_01_R_laps.parquet' group by 1 order by 1\"))"`. Expect about 20 drivers with 57 or fewer laps each and 1 to 3 pit entries for finishers. Hand-check one driver's stop laps against the official race report.
8. Add `data/` to `.gitignore`, run `git init`, make the first commit. Day 1 is done when steps 5 to 7 pass or the CPU fallback is recorded.
