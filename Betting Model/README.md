# Rugby Match Betting Model

Match outcome prediction and betting-value backtesting, built on top of the ELOR rating
system. Backtests against real bookmaker odds where available.

## Files

| File | Description |
|------|-------------|
| `fetch_match_meta.py` | Retrieves match metadata (competition weight, venue country) from the World Rugby API |
| `features.py` | Feature engineering — ELO differentials, form, momentum, H2H, joined with `../ELOR/data/output/ELO.csv` |
| `model.py` | Trains the live match-outcome model (XGBoost + LR, calibrated) on the full feature history and saves it for `predict.py` |
| `backtest.py` | Walk-forward backtest (XGBoost, Logistic Regression, and an ELO-only baseline), year by year — evaluation only, doesn't feed `predict.py` |
| `fetch_aussportsbetting_odds.py` | Parses a manually-downloaded historical odds spreadsheet from aussportsbetting.com |
| `merge_odds.py` | Joins real bookmaker odds onto the backtest results |
| `real_odds_backtest.py` | Re-computes backtest P&L using real bookmaker odds instead of ELO-implied odds |
| `predict.py` | CLI inference for a single upcoming match, using the model trained by `model.py`; optionally applies a lineup/injury adjustment (see below) |
| `lineup_strength.py` | Tests whether fielded-lineup strength (from Player Impact Model ratings) explains match outcomes beyond ELO; produces the coefficient `predict.py`'s lineup adjustment uses |
| `six_nations_live.py` | Fetches live Six Nations odds and surfaces value bets against ELO-implied probabilities |
| `requirements.txt` | Python dependencies |

`archive/` holds superseded work kept for reference only (not read by anything above):
- `archive/superseded_model/` — the original XGBoost/LR outcome model (`model.py` and its
  trained weights) that `predict.py` used to point at. That `model.py` was removed from git
  history before the 2026-07-13 reorg, so those weights were frozen and unretrainable;
  **replaced 2026-07-25** by the live `model.py` in this directory's root, which `predict.py`
  now uses instead (`data/output/model_xgb.json` / `calibrator_xgb.pkl`).
- `archive/spread_model_experiment/` — a point-spread prediction experiment, likewise removed
  from git history but left on disk.
- `archive/comparison_dashboard/` — a Streamlit comparison dashboard and its builder script;
  had two broken paths (a nonexistent `../New Work/` directory and a stale `ELOR/Datasets/`
  reference) even before this reorg, confirming it was already dead.
- `archive/fetch_odds.py` — an older odds fetcher superseded by `fetch_aussportsbetting_odds.py`
  (both wrote the same `odds_raw.csv`, only one was still current).

## data/

| Path | Description |
|------|-------------|
| `data/input/match_meta.csv` | Match metadata, fetched by `fetch_match_meta.py` |
| `data/input/rugby_union.xlsx` | Manually-downloaded historical odds spreadsheet (see `fetch_aussportsbetting_odds.py`'s docstring for the download step) |
| `data/input/odds_raw.csv` | Parsed odds, output of `fetch_aussportsbetting_odds.py` |
| `data/output/features.csv` | 19 engineered features per match (see `features.py`'s docstring for the full list) |
| `data/output/model_xgb.json` / `calibrator_xgb.pkl` | Trained + calibrated XGBoost model, output of `model.py` — what `predict.py` loads |
| `data/output/model_lr.pkl` | Trained Logistic Regression pipeline, output of `model.py` (not currently used by `predict.py`, kept for comparison) |
| `data/output/model_meta.json` | Training diagnostics: date range, row count, 5-fold CV accuracy/Brier/log-loss for both models vs. the ELO baseline |
| `data/output/backtest_results.csv` / `backtest_summary.csv` | Walk-forward backtest output |
| `data/output/backtest_with_odds.csv` | Backtest results joined with real odds |
| `data/output/real_odds_results.csv` / `real_odds_summary.csv` | Backtest P&L using real odds |
| `data/output/lineup_strength.csv` | Per-match fielded-lineup strength and deficit vs. each team's own baseline, output of `lineup_strength.py` |
| `data/output/six_nations_picks.csv` | Output of `six_nations_live.py` (generated on demand, not committed) |

## Features
- ELO differential and implied win probability
- Form: 5-game and 10-game win rates, plus 5-game average point-margin
- Venue-specific form: win rate in the team's last 5 games specifically at that venue (home/away)
- Momentum: ELO change over last 5 games
- Head-to-head win rate (last 10 meetings)
- Competition weight (World Rugby rankings weight)
- Games played (home and away)
- Rest days since each team's last game (capped at 60)

## Model (`model.py` → `predict.py`)

The live model is XGBoost, calibrated with 5-fold cross-validated isotonic
regression (`CalibratedClassifierCV(cv=5)` — not calibrated on its own
training data, which would understate real-world calibration error). Current
5-fold CV performance on the full history (see `data/output/model_meta.json`
for the exact numbers from the last training run): **~71.5% accuracy / 0.188
Brier**, vs. the ELO-only baseline's ~70.8% / 0.192 — a modest but real edge,
consistent with the walk-forward backtest (`backtest.py`), which shows the
edge concentrated in recent years (2025: XGB 75.4% vs. ELO 72.5%).

Re-run `model.py` any time `features.py` is refreshed with new results —
it always retrains on the full history, so there's no staleness beyond
whenever you last ran it.

## Lineup/injury adjustment (`lineup_strength.py` → `predict.py --missing-home/--missing-away`)

Tests whether *who actually plays* carries signal beyond what team-level ELO
already captures — the hypothesis being that a team missing key players
(injury, rest, suspension) is weaker than its ELO reflects, since ELO only
updates after results, not before a weakened lineup takes the field.

**Method**: for each of the 104 Six Nations / Rugby Championship / Rugby
World Cup matches that both this project and the Player Impact Model cover
(2019–2026, the 10 traditional Tier-1 nations), sum each fielded 23-player
squad's Player Impact **position-adjusted** rating (`total_rating_z` from
`../Player Impact Model/data/output/player_position_adjusted_rating.csv` —
position-adjusted specifically so a lock and a winger contribute on the same
scale). Compare that to the team's own expanding-mean lineup strength from
their *prior* matches (no lookahead) — the deviation ("deficit") is the
rotation/injury signal for that specific match: a team fielding a
weaker-than-usual XV has a negative deficit that day, independent of its
season-long ELO.

**Honest result (n=104, small sample)**: correlation between this signal and
the part of the outcome ELO doesn't already explain is weak (+0.05). Adding
it to a joint logistic regression alongside `elo_diff` doesn't move 5-fold CV
accuracy (73.1% either way) and only marginally improves Brier score (0.1909
→ 0.1901). The learned coefficient's sign matches the hypothesis (a
stronger-than-usual lineup → higher win probability), but at this sample
size that's a screening result, not a validated effect — **treat
`predict.py`'s lineup adjustment as a directional nudge, not a
production-grade correction.**

**Usage** — supply comma-separated names of unavailable players per side; the
tool looks up each player's `total_rating_z`, estimates the mean-lineup-
strength impact of swapping them for a replacement-level player, and shows
the resulting shift alongside the unadjusted model probability (never
silently applied):

```bash
python predict.py --home "France" --away "Ireland" \
    --missing-home "Antoine Dupont,Gregory Alldritt" --missing-away "Caelan Doris"
```

Re-run `lineup_strength.py` any time the Player Impact Model's ratings or
this project's `features.csv` are refreshed — its printed coefficient is
hardcoded into `predict.py` as `LINEUP_COEF` and should be updated by hand if
it moves meaningfully (more international matches accumulating over time is
the main way this estimate will firm up).

## Setup

```bash
pip install -r requirements.txt
```

## Execution Order

The pipeline has two tracks. Run the **Core Track** first — the **Odds Track** is optional
and enriches the backtest with real bookmaker odds.

### Core Track (required)

**Step 1 — Fetch match metadata:**
```bash
python fetch_match_meta.py
```

**Step 2 — Build feature matrix:**
```bash
python features.py
```
Requires `../ELOR/data/output/ELO.csv` (run `python update_data.py` in `ELOR/` first if it's stale).

**Step 3 — Train the live model:**
```bash
python model.py
```
Saves `model_xgb.json`, `calibrator_xgb.pkl`, `model_lr.pkl`, `model_meta.json` to `data/output/` — this is what `predict.py` loads.

**Step 4 — (optional) Walk-forward backtest** for accuracy/ROI evaluation (year by year, doesn't feed `predict.py`):
```bash
python backtest.py
```

### Odds Track (optional — enriches backtest with real bookmaker odds)

**Step 5a — Get real bookmaker odds:**
Manually download the historical odds spreadsheet (see docstring in
`fetch_aussportsbetting_odds.py`) to `data/input/rugby_union.xlsx`, then:
```bash
python fetch_aussportsbetting_odds.py
```

**Step 5b — Merge odds onto backtest results:**
```bash
python merge_odds.py
```

**Step 5c — Re-run backtest against real odds:**
```bash
python real_odds_backtest.py
```

### Live tools (standalone, not part of the pipeline above)

```bash
python six_nations_live.py --api-key YOUR_ODDS_API_KEY
python predict.py --home "New Zealand" --away "South Africa"
python predict.py --home "France" --away "Ireland" \
    --missing-home "Antoine Dupont" --missing-away "Caelan Doris"   # lineup-adjusted, see below
python lineup_strength.py   # re-calibrates the lineup adjustment; requires ../Player Impact Model to be built
```
