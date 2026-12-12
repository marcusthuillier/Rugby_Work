# Player Impact Model v2

Statistical Plus-Minus on the World Rugby (Opta) match feed: 2,447 men's XV matches (mostly 2025-2026, tests
and the main club competitions), 3,441 players rated with at least 400 minutes.

Run: `python fit_spm_v2.py`, then `python opponent_adjust_v2.py` (needs `rugby_data/processed/wr_*` from `rugby_data/scripts/bulk_fetch_wr_stats.py`).

## Method

Same idea as v1: regress each match's margin on the two teams' net stat differences (ridge, alpha by 5-fold CV,
per-competition home advantage), then score each player's own stat line with the learned points-per-unit weights.

What's different from v1:

- 33 count stats from the Opta feed (carry quality, rucks won/lost, turnovers by cause, lineouts, kicking, cards)
- per-80-minute ratings from real minutes
- **rated against the position played in each match** (shirt number), so a prop who also plays hooker is
  compared with hookers when he throws in
- stable World Rugby player ids (v1 matched on names)

## Leakage and confounds removed (and why)

| Left out | Why |
|---|---|
| Tries, conversions, goals, points, try assists | restate the scoreboard (the v1 lesson) |
| Restarts won/lost | the team that restarts just conceded: net restarts lost vs margin r = -0.81 |
| Penalty kick-to-touch metres | the opponent's reward for a penalty; it soaked up the penalty's cost and flipped its sign |
| Kicking (in the player rating) | kept in the team model, but reported separately. Kick volume is mostly the team's game plan; folding it in made fly-half ratings 0.86 correlated with kicks per 80 |

## Results

- Team model: 5-fold CV R² = 0.81 on match margin, with no scoring stats.
- Split-half reliability (odd vs even matches, same player): r = 0.56.
- Agreement with v1 (1,794 players matched by name): r = 0.30. Low by design: v1 credits tries and goal-kicking.

## Outputs (`output/`)

- `player_ratings_v2.csv`: `over_per80` = points per 80 minutes above an average player in the same position
  (headline); `kicking_per80` = kicking value above position average (separate); `z_in_position`.
- `stat_weights.csv`: points per unit of each stat.
- `model_meta.json`, `compare_v1.csv`.

## Opponent, league and sample-size adjustment (`opponent_adjust_v2.py`)

Run after `fit_spm_v2.py` (which also writes the per-match table `output/player_match_v2.csv`).

One minute-weighted regression on 103,285 player-matches: `per80 = player + competition + b_opp * opponent Elo +
b_own * own Elo + home`. Opponent Elo is ELOR's pre-match rating, centred on the competition's average opponent
(ELOR starts every league at 1500, so absolute Elo is not comparable across leagues). Competition effects are
identified by the 1,854 players with 160+ minutes in two or more competitions; Tests (all internationals pooled)
are the reference. Player fixed effects are absorbed exactly (within-player demeaning); CIs from a 200-resample
player-cluster bootstrap. The adjusted rating removes the competition and opponent terms (not own team).
Then empirical-Bayes shrinkage toward the position mean, using match-level noise and per-position true-talent
variance.

| Result | Value |
|---|---|
| Opponent effect | -0.13 pts/80 per 100 Elo (95% CI -0.14 to -0.12) |
| Own-team effect | +0.002 pts/80 per 100 Elo |
| Easiest competitions vs Tests | Japan League One +0.50, Pro D2 +0.39, Currie Cup +0.32, NPC +0.31 pts/80 |
| Club -> Test prediction (757 players, leave-players-out) | bias +0.19 -> +0.04, MAE 0.71 -> 0.66, r 0.48 -> 0.52 |
| Split-half r, opponent term only | 0.562 -> 0.569 |
| Minutes for a rating to be half signal | Wing 233, Scrum half 301, Back row 453, Prop 3,247, Lock 4,189 |
| Shrinkage test (top 20 per position, odd -> even matches) | odd +2.11, shrunk +1.11, even actual +1.14; RMSE 0.84 -> 0.78 |

The URC comes out harder than the average Test because 104 of the 316 Tests have no Six Nations or Rugby
Championship side. Outputs: `player_ratings_v2_adjusted.csv` (`final_per80` = adjusted and shrunk, the
recommended rating; `rank_raw` / `rank_final` within position), `competition_effects.csv`,
`opponent_adjust_meta.json`.

## Known limits

- Competitions are pooled in the stat weights (one set of weights for all leagues). League and opponent strength
  are corrected afterwards by `opponent_adjust_v2.py`; league effects rest on players who move between
  competitions, so a league with few movers (Currie Cup, 69) has a wide interval.
- Correlated stats split credit between them (e.g. clean breaks vs defenders beaten), so single weights should
  not be read in isolation.
- Mostly 2025-2026: earlier seasons don't have the full feed.
