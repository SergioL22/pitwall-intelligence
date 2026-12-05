HANDOFF RULES (PitWall Intelligence planning room)

1. Deliverable is PLAN.md: a plan the user can start building tomorrow. No code yet.
2. Format: plain text style markdown, headings and numbered lists. No em-dashes. Label assumptions as "ASSUMPTION" and numeric guesses as "ESTIMATE".
3. Where reviewers disagree, write "DISAGREEMENT", both sides, then "RECOMMENDATION".
4. Owners: Claude drafted sections 1 to 5. Codex drafts sections 6 to 10 and challenges sections 1 to 5 in a "CODEX REVIEW NOTES" block at the end of each section it disputes. Do not silently rewrite the other party's text; add a note or a DISAGREEMENT block.
5. Keep facts checkable. If unsure of a regulation or data field, mark it "VERIFY".

---

## NEXT TASK: Write README.md

Status as of this handoff:
- Repo: https://github.com/SergioL22/pitwall-intelligence
- Environment: WSL Ubuntu, Python 3.14, virtual env in .venv
- Install: pip install -e ".[dev]"
- Tests: python -m pytest (6 passing)
- CI: GitHub Actions (.github/workflows/ci.yml) is green
- Built so far: data pipeline in src/pitwall/data (ingest.py, query.py, splits.py) with tests

Write a README.md for the repo root. Requirements:

1. Title and a one-sentence pitch: a GPU-accelerated F1 race strategy simulator with calibrated uncertainty, backtested on real races.
2. CI badge: ![CI](https://github.com/SergioL22/pitwall-intelligence/actions/workflows/ci.yml/badge.svg)
3. Status section: clearly separate what is BUILT now (data pipeline only) from what is PLANNED (tire degradation model, JAX Monte Carlo simulator, strategy optimizer, optional RL strategist). Do not describe planned features as finished.
4. Quickstart: clone, create venv, pip install -e ".[dev]", run python -m pytest. Note it is developed on Linux/WSL.
5. Project structure: short tree of src/pitwall and tests, one line per module, based on the actual files.
6. Data sources and usage: FastF1 (unofficial, uses F1 live timing data, 2018 onward). Portfolio and non-commercial use only. Cached and raw data are not committed to the repo.
7. Roadmap: the milestones from PLAN.md as a checklist, with the data pipeline checked.
8. Results section: placeholder table with columns Metric, Value, Notes (lap-time MAE, CRPS, 90% interval coverage, pit-window hit rate, sims per second GPU vs CPU). Values say TBD. Never invent numbers.
9. Limitations: one short honest paragraph.
10. Author: Sergio Lozano, with a GitHub link to SergioL22.

Style: plain Markdown, concise, no em-dashes, no emojis, no marketing hype. Read PLAN.md and the code in src/ before writing so everything matches the real project.
