# Rugby Match Betting Model

Match outcome prediction and betting-value backtesting, built on top of the ELOR rating
system. Backtests against real bookmaker odds where available.

## Files

| File | Description |
|------|-------------|
| `fetch_match_meta.py` | Retrieves match metadata (competition weight, venue country) from the World Rugby API |
| `features.py` | Feature engineering — ELO differentials, form, momentum, H2H, joined with `../ELOR/data/output/ELO.csv` |
| `backtest.py` | Walk-forward backtest (XGBoost, Logistic Regression, and an ELO-only baseline), year by year |
| `fetch_aussportsbetting_odds.py` | Parses a manually-downloaded historical odds spreadsheet from aussportsbetting.com |
| `merge_odds.py` | Joins real bookmaker odds onto the backtest results |
| `real_odds_backtest.py` | Re-computes backtest P&L using real bookmaker odds instead of ELO-implied odds |
| `predict.py` | CLI inference for a single upcoming match — works today, but see the frozen-model note below |
| `six_nations_live.py` | Fetches live Six Nations odds and surfaces value bets against ELO-implied probabilities |
| `requirements.txt` | Python dependencies |

`archive/` holds superseded work kept for reference only (not read by anything above):
- `archive/superseded_model/` — an earlier XGBoost/LR outcome model (`model.py` and its
  trained weights) that was removed from git history before this reorg but left on disk.
  `predict.py` still points at this archived model's weights — see the note below.
- `archive/spread_model_experiment/` — a point-spread prediction experiment, likewise removed
  from git history but left on disk.
- `archive/comparison_dashboard/` — a Streamlit comparison dashboard and its builder script;
  had two broken paths (a nonexistent `../New Work/` directory and a stale `ELOR/Datasets/`
  reference) even before this reorg, confirming it was already dead.
- `archive/fetch_odds.py` — an older odds fetcher superseded by `fetch_aussportsbetting_odds.py`
  (both wrote the same `odds_raw.csv`, only one was still current).

> **`predict.py` runs against a frozen, unmaintained model.** It loads `model_xgb.json` and
> `calibrator.pkl` from `archive/superseded_model/` — outputs of the archived `model.py`, which
> was removed from git history before this reorg. It works (verified), but there is no live
> script in this repo that retrains it, so its predictions don't reflect anything learned since
> whatever data `model.py` was last run on. Retrain from scratch if you need current predictions.

## data/

| Path | Description |
|------|-------------|
| `data/input/match_meta.csv` | Match metadata, fetched by `fetch_match_meta.py` |
| `data/input/rugby_union.xlsx` | Manually-downloaded historical odds spreadsheet (see `fetch_aussportsbetting_odds.py`'s docstring for the download step) |
| `data/input/odds_raw.csv` | Parsed odds, output of `fetch_aussportsbetting_odds.py` |
| `data/output/features.csv` | 13 engineered features per match |
| `data/output/backtest_results.csv` / `backtest_summary.csv` | Walk-forward backtest output |
| `data/output/backtest_with_odds.csv` | Backtest results joined with real odds |
| `data/output/real_odds_results.csv` / `real_odds_summary.csv` | Backtest P&L using real odds |
| `data/output/six_nations_picks.csv` | Output of `six_nations_live.py` (generated on demand, not committed) |

## Features
- ELO differential and implied win probability
- Form: 5-game and 10-game win rates
- Momentum: ELO change over last 5 games
- Head-to-head win rate (last 10 meetings)
- Competition weight (World Rugby rankings weight)
- Games played (home and away)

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

**Step 3 — Run backtest** (walk-forward, year by year):
```bash
python backtest.py
```

### Odds Track (optional — enriches backtest with real bookmaker odds)

**Step 4a — Get real bookmaker odds:**
Manually download the historical odds spreadsheet (see docstring in
`fetch_aussportsbetting_odds.py`) to `data/input/rugby_union.xlsx`, then:
```bash
python fetch_aussportsbetting_odds.py
```

**Step 4b — Merge odds onto backtest results:**
```bash
python merge_odds.py
```

**Step 4c — Re-run backtest against real odds:**
```bash
python real_odds_backtest.py
```

### Live tools (standalone, not part of the pipeline above)

```bash
python six_nations_live.py --api-key YOUR_ODDS_API_KEY
python predict.py --home "New Zealand" --away "South Africa"   # currently non-functional, see note above
```
