# RL Decision Analysis Tool — Design Document

## Core Concept

"Stockfish for Rocket League" — but adjusted for individual player mechanical skill.

A player's optimal decision != a bot's optimal decision. If a player makes a shot 60%
of the time but a bot makes it 95%, the advice should differ. The system evaluates
decisions using the player's actual success probabilities, not theoretical perfect play.

## Architecture Overview

```
Replays (ballchasing.com)
    │
    ▼
[1. API Downloader] ──► .replay files (data/replays/)
    │
    ▼
[2. Replay Parser] ──► per-frame data + tagged events (data/processed/)
    │
    ▼
[3. Rank Baseline Model] ──► P(goal | shot_features, rank)
    │
    ▼
[4. Player Skill Profiler] ──► personal multipliers vs rank baseline
    │
    ▼
[5. Decision EV Calculator] ──► EV(action) for each game state
    │
    ▼
[6. Replay Review Output] ──► top 5-10 impactful moments + feedback
```

## Components

### 1. Ballchasing API Integration (`src/api/`)
- Connect to ballchasing.com/api
- Download replays filtered by rank tier (Bronze → Champion)
- Store replay metadata + .replay files locally
- Target: 1000+ replays across rank tiers

### 2. Replay Parsing Pipeline (`src/parsing/`)
- Uses `boxcars-py` (Rust-based parser) to decompile .replay files
- Extracts per-frame: ball pos/vel, car pos/vel, boost, orientations
- Tags decision moments: shot attempts, saves, clears, aerials, challenges
- Per event: outcome, shot angle, distance to goal, ball speed, defender distance,
  boost remaining, aerial vs ground
- Output: structured CSV/parquet

### 3. Rank Baseline Model (`src/models/`)
- Predicts P(goal | shot_features, rank)
- XGBoost or LightGBM
- Validated with holdout set, calibration reported

### 4. Player Skill Profiler (`src/models/`)
- Input: 10-20 replays from a single player
- Output: player_shot_accuracy_multiplier, player_aerial_multiplier,
  player_clear_success_rate
- Delta model: P(success | player) = P(success | rank) × player_multiplier

### 5. Decision EV Calculator (`src/analysis/`)
- Actions: shoot, pass/center, clear, hold possession
- EV(action) = P(success|player) × value(success) + P(failure|player) × value(failure)
- Value function: goal=+1, concede=-1, retain_possession=+0.2, lose_possession=-0.2

### 6. Replay Review Output (`src/analysis/`)
- Identifies 5-10 most impactful decision moments per replay
- Per moment: what they did, EV of action, best action, EV delta, plain English
- Output: structured JSON + human-readable report

## Tech Stack
- Python 3.10+
- boxcars-py — replay parsing (Rust bindings)
- pandas, numpy — data manipulation
- XGBoost or LightGBM — baseline model
- scikit-learn — evaluation
- requests — Ballchasing API
- FastAPI — endpoint layer (later)

## Build Order (Phase 1)
1. Project structure + dependencies ✅
2. Ballchasing API downloader with rank filtering ✅
3. boxcars-py parsing pipeline with event tagging ✅ (carball incompatible w/ Python 3.11)
4. Structured parquet output of tagged decision moments ✅

## Research Notes

### Ballchasing API
- **Base URL:** `https://ballchasing.com/api`
- **Auth:** `Authorization: <token>` header. Get a key at ballchasing.com → Upload → Create API key.
- **List replays:** `GET /api/replays` with query params:
  - `min-rank`, `max-rank` — e.g. `bronze-1`, `diamond-3`, `champion-3`, `supersonic-legend`
  - `playlist` — e.g. `ranked-doubles`, `ranked-standard`, `ranked-duels`
  - `count` — max 200 per request
  - `season`, `player-name`, `player-id`, date filters (RFC3339)
- **Pagination:** cursor-based. Response has `list` (array) and `next` (URL or null).
  Follow `next` until null to get all pages.
- **Download replay:** `GET /api/replays/{id}/file` → binary `.replay` file.
  Lower rate limits: 2 calls/sec for patrons, 2000/hour for Champion patrons.
- **Rate limits:** 429 status with `Retry-After` header when exceeded.
- **Python wrapper:** `python-ballchasing` (pip: `python-ballchasing`) handles pagination
  automatically, but we use raw `requests` for simplicity and control.

### carball Library
- **Status:** Incompatible with Python 3.11+ (pins `numpy==1.18.2` which won't build).
  Latest version 0.7.5 requires Python 3.6-3.8. Won't install on modern stacks.
- **What it provides:** Full replay analysis via boxcars-py (Rust parser) + Python analysis layer.
  Outputs protobuf, JSON, and pandas DataFrames. Detects hits with rich tagging:
  `shot`, `goal`, `save`, `clear`, `aerial`, `pass`, `dribble`, `dunk`, `assist`.
  Each Hit has `frame_number`, `player_id`, `distance_to_goal`, `ball_data` (pos).
  Also: boost stats, positional tendencies, per-possession stats, kickoff stats, demos.
- **Our approach:** Use `boxcars-py` directly (installs fine on Python 3.11) for replay
  decompilation, then implement our own event detection via ball acceleration heuristics.
  This gives us more control over decision-moment tagging for EV analysis anyway.
- **Proto reference:** `api/stats/events.proto` defines Hit, Bump, FiftyFifty, BallCarry, Kickoff.
  `api/stats/player_stats.proto` defines Boost, Distance, PlayerStats, CarryDribbles.

## Open Questions
- ~~Does carball detect all event types we need?~~ → Yes, but it's unusable on Python 3.11+.
  Using boxcars-py + custom heuristics instead.
- ~~What's the rate limit on Ballchasing API?~~ → 429 with Retry-After header;
  file downloads: 2/sec (GC patrons), 2000/hr (Champion patrons).
- How accurate are our ball-acceleration heuristics vs carball's event detection?
  Need to validate against replays with known events.
- Should we add support for reading replay stats from the Ballchasing API response
  (which includes pre-computed shots/saves/goals per player) as ground truth?
