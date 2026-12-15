# Agentic Observer — Hybrid Telescope Survey Scheduler

Online survey-telescope scheduling agent built for the [GOSIM Shenzhen 2026 Agentic Observer Hackathon](https://create.gosim.org/survey26/platform/), finishing **Rank 25 / 102** (Top 25%) on hidden finals evaluation cards.

## Problem Scope

At each 15-minute cadence slot during a simulated multi-night astronomical survey, the agent receives only currently available public state—visible sky tiles, geometry, weather estimates, timed follow-up requests, progress counters, and weekly weather forecasts—and chooses which tile to observe (or wait) while balancing:

- Base science value, observing program bonuses (`DARK` / `BRIGHT` / `BACKUP`), and window/altitude feasibility.
- Hard `REQUIRED` tile deadlines and multi-visit timed requests.
- Regional coverage evenness scored by Jain's fairness index.
- Real-time anomaly detection (`nova` brightening, `reddening` extinction, and instrument fault events) under wall-clock and LLM API budgets.

## Architecture

The codebase lives in `formal-agent/` and uses only the Python 3.12 standard library (`python:3.12-slim`), communicating over line-delimited JSON on `stdin`/`stdout`.

| Module | Responsibility |
|---|---|
| `formal-agent/src/main.py` | Entry point wiring the protocol loop, deterministic hot path, anomaly watcher, and LLM planner |
| `formal-agent/src/protocol.py` | Line-delimited JSON transport (`initialize` / `decision` / `teardown`) |
| `formal-agent/src/scenario.py` | Scenario metadata, region/required catalogs, and global configuration parsing |
| `formal-agent/src/hotpath.py` | Slot-level scheduler: expiry-ordered requests, closing-window `REQUIRED` rescue, scarcity-adaptive quality patience, exact marginal Jain coverage pricing, and value-per-second selection |
| `formal-agent/src/anomaly.py` | Realized-vs-preview FIFO pairing, cached cold-wave filtering, night-wide suppression latch and closed-night retraction, fault detection, and capped suspect follow-up visits |
| `formal-agent/src/llm_planner.py` | Night-start region prioritization and weekly forecast-revision tile pruning with schema validation and single retry |
| `formal-agent/src/llm.py` | OpenAI-compatible HTTP client guarded by a 400-call cap, `< 600 s` remaining wall-clock cutoff, and 4-failure circuit breaker |
| `formal-agent/src/planner.py` | Deterministic fallback planning utilities |

### Safeguards & Determinism

- Every slot runs in `O(candidates)` time in the deterministic hot path; LLM triggers run only on night open and weekly forecast revisions and act through soft tie-breaking (`keep_regions`) or droppable low-density tiles (`REQUIRED` tiles are never dropped).
- On schema mismatch, budget cutoff, or API errors, control returns cleanly to the deterministic scheduler with zero interruption to the survey.

## Running

```bash
python3 -u formal-agent/src/main.py
```

- **LLM mode**: reads `OPENAI_BASE_URL`, `OPENAI_API_KEY`, and `OPENAI_MODEL` from the environment.
- **Deterministic mode**: runs cleanly without external APIs when `MODEL_PROVIDER=deterministic` or when `OPENAI_BASE_URL` is unset.

## Author

[Zhaorui Fan](https://fanzhaorui744.github.io)
