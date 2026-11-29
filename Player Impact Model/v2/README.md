# Player Impact Model v2

Statistical Plus-Minus on the World Rugby (Opta) match feed: 2,447 men's XV matches (mostly 2025-2026, tests
and the main club competitions), 3,441 players rated with at least 400 minutes.

Run: `python fit_spm_v2.py` (needs `rugby_data/processed/wr_*` from `rugby_data/scripts/bulk_fetch_wr_stats.py`).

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

## Known limits

- Competitions are pooled (one set of weights, position baselines across all leagues). Average ratings per
  competition come out close to zero, but a player in a weaker league can still look better than he would in a
  stronger one. Opponent-strength adjustment (e.g. with ELOR ratings) is the next step.
- Correlated stats split credit between them (e.g. clean breaks vs defenders beaten), so single weights should
  not be read in isolation.
- Mostly 2025-2026: earlier seasons don't have the full feed.
