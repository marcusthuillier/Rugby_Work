# Player Impact Model

Two complementary player-rating models built on the RugbyPass per-player match
stats collected in `rugby_data/` (8 competitions, ~1,300 matches with full
player box scores, 2016-2026): **Statistical Plus-Minus (SPM)** and
**Regularized Adjusted Plus-Minus (RAPM)**. They answer different questions
and neither alone is the full picture — see "SPM vs RAPM" below.

## Files

| File | Description |
|------|-------------|
| `build_dataset.py` | Consolidates match metadata (home/away/scores) and player box scores into the two tables everything else reads |
| `fit_spm.py` | Fits Statistical Plus-Minus — learns a points value per box-score stat (carries, tackles, tries, etc.) |
| `build_player_ratings.py` | Applies SPM's stat weights to each player's own box score to get per-match and aggregate impact scores |
| `fit_rapm.py` | Fits RAPM — regresses match margin on which players were on each side, ridge-regularized |
| `compare_models.py` | Compares SPM and RAPM ratings; surfaces where they agree/disagree and why |
| `fit_reconciled.py` | Reconciles SPM and RAPM into one non-redundant rating (see "Reconciling the two" below) |
| `build_positions.py` | Assigns a position to every player (real labels where available, classifier-predicted otherwise) |
| `build_position_adjusted_rating.py` | Ranks players within their own position instead of on one universal scale (see "Position adjustment" below) |
| `requirements.txt` | Python dependencies |

## data/output/

| File | Description |
|------|-------------|
| `matches.csv` | One row per match: teams, scores, margin, competition, date |
| `player_match_wide.csv` | One row per (match, player): all 13 stat categories as columns, plus which side they played for |
| `spm_stat_weights.csv` | Learned points value per stat category |
| `spm_competition_effects.csv` | Per-competition home-advantage intercept |
| `spm_model_meta.json` | SPM fit diagnostics (matches used, chosen ridge alpha, CV R²) |
| `player_match_impact.csv` | Per-match SPM impact score for every player |
| `player_leaderboard.csv` | Per-player aggregate SPM rating (total and per-match average) |
| `player_rapm.csv` | Per-player RAPM rating (points swing per match) |
| `rapm_model_meta.json` | RAPM fit diagnostics |
| `spm_vs_rapm_comparison.csv` | Both models' ratings and ranks side by side |
| `player_reconciled_rating.csv` | Combined rating: SPM stat-value + non-redundant residual (see below) |
| `reconciled_model_meta.json` | Joint model fit diagnostics |
| `player_positions.csv` | Position per player (real label or classifier-predicted, with confidence) |
| `player_position_adjusted_rating.csv` | Final recommended leaderboard: reconciled rating as a z-score within position |

## Methodology

### Statistical Plus-Minus (SPM)

Regresses match margin on each team's **net** stat differential (their own
aggregated box-score totals minus the opponent's), ridge-regularized since
the 13 stat categories are correlated with each other:

```
margin_home = home_advantage[competition] + Σ(weight_s × net_stat_s) + error
```

Once fit, a player's per-match impact is their own stat line dotted with the
same learned weights — no re-fitting needed. This directly answers "how much
did this player's production contribute to their team winning," but it's
capped by what the 13 tracked stats can see: **no kicking metrics are
tracked**, so this model is structurally blind to fly-half/scrum-half
game-management value (see comparison below).

Fit quality: 1,338 matches, 5-fold CV R² = 0.91. Sanity check: the model
independently learned a try is worth **5.73 points**, essentially exact
(5 points + conversion chance) without being told the scoring rules.

### Regularized Adjusted Plus-Minus (RAPM)

Ignores box-score stats entirely. Regresses match margin on player-identity
indicators (+1 if a player played for the home side, -1 for away, 0 if they
didn't play), ridge-regularized because the design matrix is wider than it
is tall (~2,550 eligible players — 3+ appearances — across 1,338 matches):

```
margin_home = home_advantage[competition] + Σ(coef_p × indicator_p) + error
```

`coef_p` is a player's estimated point swing per match, controlling for
whoever else was on the pitch. This can capture value invisible to any
tracked stat (positioning, decision-making, kicking) — at the cost of a much
noisier estimation problem, since teammates always appear together
(collinearity) and most players have relatively few appearances.

Fit quality: 1,338 matches, 5-fold CV R² = 0.27. **This is expected, not a
bug** — RAPM-style models consistently show lower R² than box-score models in
every sport they're used in, because identifying individual contribution
from lineup co-occurrence alone is a much harder statistical problem.

### SPM vs RAPM — they disagree in an informative way, not a random way

Correlation between the two models' ratings (players with 10+ matches):
**0.18** — positive but modest, as expected for models built on disjoint
information.

The biggest disagreements aren't noise: **nearly every player RAPM rates far
higher than SPM is a fly-half or scrum-half** (George Ford, Ross Byrne, Conor
Murray, Luke McGrath, Alex Mitchell, Maxime Lucu, James O'Connor, AJ
MacGinty). This makes sense once you notice the tracked stat list has no
kicking metrics — SPM has no way to see a fly-half's territorial kicking or
game management, while RAPM picks it up because the scoreline improves when
they play, regardless of what shows up in the 13 stats. Take this as the
practical lesson: **use SPM for ball-carriers/forwards where the tracked
stats capture their game well, and lean on RAPM (or both, weighted) for
playmakers.**

### Reconciling the two (`fit_reconciled.py`)

Standalone SPM and standalone RAPM each independently try to explain the same
margin variance, so simply adding their ratings together would double-count
whatever both models already agree on. `fit_reconciled.py` fits **one joint
ridge regression** with the net box-score stats and the player-identity
indicators together, so the player coefficients become a genuine **residual**
— the part of a player's on-pitch effect the box-score stats *didn't already
explain* — rather than a second, overlapping full estimate.

```
total_rating_p = spm_avg_impact_p (own stat production) + residual_p (unexplained value)
```

Fit quality: CV R² = 0.90 — essentially matches standalone SPM's 0.91, which
is the right sanity check: it confirms the 2,550 added player parameters are
capturing genuine leftover signal, not overfitting (a cross-validated score
that held up despite ~2x the regressors going in is the tell). The residual
leaderboard surfaces exactly the players SPM structurally can't see:
fly-halves/scrum-halves (e.g. Luke McGrath: below-average `avg_impact` but
one of the largest residuals) *and*, less obviously, **front-row forwards**
(hookers, props) whose scrummaging/lineout value isn't in the 13 tracked
stats either — a blind spot the naive SPM-vs-RAPM rank comparison alone
didn't make as clear.

### Position adjustment (`build_positions.py`, `build_position_adjusted_rating.py`)

Even the reconciled rating is dominated by tries (worth ~5 points each in
SPM's weights), which structurally favors wingers/back-three players over
forwards regardless of how good each player is *for their position*. Fix:
rank players within their own position instead of on one universal scale.

Real position labels only exist for one source: SCORE Network's URC player
profiles (2024-25 season, 9 categories, `rugby_data/MANIFEST.md` section 7)
— 602 of our ~3,231 players matched by name. For the other ~2,600, a Random
Forest classifier trained on the 602 labeled players' own average per-match
stat profiles (props tackle a lot and rarely carry far; scrum-halves pass a
lot and rarely tackle; etc.) predicts a position. **5-fold CV accuracy:
65.8%** vs. an 18.3% majority-class baseline — solid for a genuinely hard
9-way problem, but not perfect: expect occasional real misclassifications
(e.g. Malcolm Marx, an actual hooker, landed in "Back row" in one run —
spot-check `player_positions.csv`'s `source`/`confidence` columns before
trusting an individual player's label, especially in the classifier-predicted
group).

`build_position_adjusted_rating.py` then converts each player's reconciled
rating into a **z-score relative to others at their own position**:
`(rating - position_mean) / position_std`. A prop at +2 and a winger at +2
are now equally exceptional *for their position*, rather than the winger
automatically outranking every forward in the league. This is the
recommended final leaderboard (`player_position_adjusted_rating.csv`) —
positions with fewer than 15 qualified players are flagged in the script's
output since their mean/std is noisier.

## Known limitations

- **No stable player ID.** Players are matched by name string only (RugbyPass's
  stats widget doesn't expose one — see `rugby_data/MANIFEST.md` section 8).
  A player appearing under two name spellings/variants would silently split
  into two rows rather than being merged — not checked for in this pass.
- **No kicking stats at all** in the 13 tracked categories — see SPM's
  blind spot above.
- **Match count varies a lot by player** — some players have 3 appearances,
  others 80+. `build_player_ratings.py` reports both a rate stat (`avg_impact`)
  and a volume stat (`total_impact`) for this reason; RAPM's ridge penalty
  handles it automatically by shrinking low-appearance players' coefficients
  toward zero, but always check the `appearances`/`matches_played` column
  before trusting an extreme rating.
- **Pooled across competitions** — one set of stat weights (SPM) and one
  ridge fit (RAPM) is used across international Tests and club rugby alike,
  with only a per-competition home-advantage intercept to adjust for scale
  differences. A cleaner future version might allow per-competition stat
  weights.
- **Top 14 was still being backfilled** when this was first built — re-run
  the full pipeline below once `rugby_data/processed/rugbypass_player_match_stats.csv`
  has its final row count to pick up the remaining matches.
- **Position labels are ~66% accurate for the ~2,600 classifier-predicted
  players** (602 of ~3,231 have a real label from SCORE Network; see
  "Position adjustment" above). Good enough to separate forwards from backs
  reliably, not good enough to trust every individual fine-grained label
  (prop vs. lock vs. back row confusions are the likely failure mode) —
  check `player_positions.csv`'s `confidence` column for a given player
  before treating their exact position as fact.

## Setup

```bash
pip install -r requirements.txt
```

## Execution order

Run these in sequence from this directory:

```bash
python build_dataset.py           # matches.csv, player_match_wide.csv
python fit_spm.py                 # spm_stat_weights.csv, spm_competition_effects.csv
python build_player_ratings.py    # player_match_impact.csv, player_leaderboard.csv
python fit_rapm.py                # player_rapm.csv
python compare_models.py          # spm_vs_rapm_comparison.csv
python fit_reconciled.py          # player_reconciled_rating.csv
python build_positions.py         # player_positions.csv
python build_position_adjusted_rating.py  # player_position_adjusted_rating.csv -- the recommended final leaderboard
```

Re-run the whole chain any time `rugby_data/processed/rugbypass_player_match_stats.csv`
is refreshed with more matches (e.g. once a new competition is backfilled, or once
`rugby_data/scripts/normalize_rugbypass_stats.py` picks up more raw pulls).
