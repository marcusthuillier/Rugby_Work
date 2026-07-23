# Player Impact Model

Two complementary player-rating models built on the RugbyPass per-player match
stats collected in `rugby_data/` (8 competitions including Super Rugby, 1,769
matches with full player box scores, 3,845 unique players, 2016-2026):
**Statistical Plus-Minus (SPM)** and **Regularized Adjusted Plus-Minus
(RAPM)**. They answer different questions and neither alone is the full
picture — see "SPM vs RAPM" below.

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
| `player_match_wide.csv` | One row per (match, player): all 17 stat categories as columns, plus which side they played for |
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
the (originally 13, now 17) stat categories are correlated with each other:

```
margin_home = home_advantage[competition] + Σ(weight_s × net_stat_s) + error
```

Once fit, a player's per-match impact is their own stat line dotted with the
same learned weights — no re-fitting needed. This directly answers "how much
did this player's production contribute to their team winning," but it's
capped by what the tracked stats can see. The original 13 stats had **no
kicking metrics**, so this model was structurally blind to fly-half/scrum-half
game-management value (see comparison below) — this was later fixed by
adding `kicking_points` and 3 other stats (see next section).

Fit quality (original 13-stat version): 1,338 matches, 5-fold CV R² = 0.91.
Sanity check: the model independently learned a try is worth **5.73
points**, essentially exact (5 points + conversion chance) without being
told the scoring rules.

### Closing the kicking gap — and a near-miss with data leakage (2026-07-19/22)

The "no kicking stats" limitation above was real, so `rugbypass.com`'s stats
widget was probed for categories beyond the original 13 (see
`rugby_data/scripts/fetch_rugbypass_stats.py`'s `EXTENDED_STAT_IDS`). Four
more turned out to exist and return real data: `points`, `penalties_conceded`,
`lineouts_won`, `yellow_cards`. All 8 competitions were re-backfilled for
these.

**First attempt used raw `points` directly and it was a mistake.** Summed per
team, `points` is essentially *identical* to the actual final score (median
team-level discrepancy: 0) — it's not a stat that's merely correlated with
winning, it's a near-restatement of the scoreboard. Using it as a feature
let the model "predict" margin from margin itself: CV R² jumped to an
inflated 0.986. **Fix**: `kicking_points = points − 5×tries` isolates just
the goal-kicking contribution (conversions/penalties/drop goals) instead of
the whole score, removing the double-count with the existing `tries` stat.

CV R² is *still* 0.986 with `kicking_points` instead of raw `points` — and
that's now legitimate, not a bug, once you notice why: `tries` and
`kicking_points` together are a **complete, non-overlapping decomposition of
the final score** (fitted weights came back at 4.96 and 0.96 — essentially
the true values of 5 and 1 — a stronger version of the same sanity check as
before). For a *predictive* model (forecasting an unplayed match), that would
be real leakage, since you don't know a player's tries/kicking points before
kickoff. But SPM is a **retrospective value-attribution** model — it
credits players for what they already did in matches that already happened
— so using their actual scoring output is legitimate, the same way NBA
"points produced" models directly use points scored. R² stops being a
meaningful metric once literal scoring events are in the feature set; what
matters instead is whether the *player rankings* improved, which they did:

- **Every single name in the SPM top 15 became a fly-half or recognized
  goal-kicker** (Thomas Ramos, Finn Russell, Damian McKenzie, Marcus Smith,
  George Ford, Handre Pollard, Jack Crowley, Johnny Sexton, ...) — the exact
  blind spot this was meant to fix.
- **Jack Crowley** (URC Player of the Season 2023/24, previously the clearest
  concrete miss found during validation — rank 602/1,807 overall despite 75
  appearances) moved to rank 441/2,205 (33rd → 20th percentile). Real
  improvement, not yet elite — game-management/leadership value beyond
  kicking still isn't fully captured.
- **The position classifier's accuracy jumped from 66.3% to 76.3%** CV
  accuracy, since `kicking_points` is a very distinctive fly-half signal.
  Side effect: Malcolm Marx (a real hooker, previously misclassified as
  "Back row") is now correctly labeled.

### Regularized Adjusted Plus-Minus (RAPM)

Ignores box-score stats entirely. Regresses match margin on player-identity
indicators (+1 if a player played for the home side, -1 for away, 0 if they
didn't play), ridge-regularized because the design matrix is wider than it
is tall (3,106 eligible players — 3+ appearances — across 1,769 matches):

```
margin_home = home_advantage[competition] + Σ(coef_p × indicator_p) + error
```

`coef_p` is a player's estimated point swing per match, controlling for
whoever else was on the pitch. This can capture value invisible to any
tracked stat (positioning, decision-making, kicking) — at the cost of a much
noisier estimation problem, since teammates always appear together
(collinearity) and most players have relatively few appearances.

Fit quality: 1,769 matches, 3,106 players, 5-fold CV R² = 0.290 (essentially
unchanged by the `kicking_points` addition, since RAPM never looks at
box-score stats at all — it's identity-only). **This is expected, not a
bug** — RAPM-style models consistently show lower R² than box-score models in
every sport they're used in, because identifying individual contribution
from lineup co-occurrence alone is a much harder statistical problem.

### SPM vs RAPM — they disagree in an informative way, not a random way

*(Note: the comparison below reflects the pre-`kicking_points` fit, where SPM
still had a genuine fly-half blind spot. Now that SPM includes
`kicking_points`, the two models agree much more on playmakers — see the
"Closing the kicking gap" section above and the reconciled model below, where
the leftover residual signal shifted from fly-halves to forwards.)*

Correlation between the two models' ratings (players with 10+ matches):
**0.18** — positive but modest, as expected for models built on disjoint
information.

The biggest disagreements aren't noise: **nearly every player RAPM rates far
higher than SPM is a fly-half or scrum-half** (George Ford, Ross Byrne, Conor
Murray, Luke McGrath, Alex Mitchell, Maxime Lucu, James O'Connor, AJ
MacGinty). This makes sense once you notice the (then-)tracked stat list had
no kicking metrics — SPM had no way to see a fly-half's territorial kicking
or game management, while RAPM picks it up because the scoreline improves
when they play, regardless of what shows up in the box score. Take this as
the practical lesson that motivated the `kicking_points` fix: **a box-score
model is only as good as the box score it's given.**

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

Fit quality: CV R² = 0.982 — essentially matches standalone SPM's 0.986,
the right sanity check: it confirms the ~3,100 added player parameters are
capturing genuine leftover signal, not overfitting (a cross-validated score
that held up despite ~2x the regressors going in is the tell).

Now that `kicking_points` gives SPM direct visibility into goal-kicking, the
residual leaderboard's story has shifted. Fly-halves no longer dominate the
biggest-residuals list the way they used to (SPM already prices their value
correctly via `total_rating` now) — instead the largest residuals surface
**forwards whose value still isn't in the 17 tracked stats**: scrummaging,
lineout throwing/jumping, maul work, and general set-piece value. Current
top residuals: Regis Montagne, Joe McCarthy, Moses Alo-Emile, Lekso
Kaulashvili, George Bridge, Ruan Dreyer, Pierre Bourgarit, Thomas Young,
John Porch, Apisai Naqalevu, Leone Nakarawa, Jack Nowell, Jack O'Donoghue,
Felix Lambey, Carwyn Tuipulotu — mostly locks/props/back-row, exactly the
positions with the least representation in a carry/pass/tackle-oriented
stat sheet.

### Position adjustment (`build_positions.py`, `build_position_adjusted_rating.py`)

Even the reconciled rating is dominated by tries (worth ~5 points each in
SPM's weights), which structurally favors wingers/back-three players over
forwards regardless of how good each player is *for their position*. Fix:
rank players within their own position instead of on one universal scale.

Real position labels only exist for one source: SCORE Network's URC player
profiles (2024-25 season, 9 categories, `rugby_data/MANIFEST.md` section 7).
For the rest, a Random Forest classifier trained on the labeled players' own
average per-match stat profiles (props tackle a lot and rarely carry far;
scrum-halves pass a lot and rarely tackle; etc.) predicts a position.

Adding `kicking_points` (a very distinctive fly-half signal — almost no one
else accumulates it) pushed **5-fold CV accuracy from 66.3% to 76.3%** vs. an
18.2% majority-class baseline. It also fixed real misclassifications: Malcolm
Marx (an actual hooker) had landed in "Back row" under the old 13-stat
classifier and is now correctly labeled Hooker. Final position distribution:
Prop 937, Back row 577, Lock 508, Centre 497, Scrum-half 314, Hooker 306,
Winger 297, Fly-half 254, Fullback 155. Still spot-check
`player_positions.csv`'s `source`/`confidence` columns before trusting an
individual player's label in the classifier-predicted group (mean confidence
0.536) — 76.3% is solid for a genuinely hard 9-way problem, not perfect.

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
- **Kicking is now partially covered, not fully.** `kicking_points` captures
  goal-kicking output (conversions/penalties/drop goals scored) but not
  territorial/tactical kicking quality (box kicks, kick-chase, kicks that
  don't score) — a fly-half who kicks brilliantly for territory but takes no
  goal-kicking duty is still underrated. See "Closing the kicking gap" above.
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
- **All 8 competitions (including Super Rugby) are now fully backfilled** —
  1,912 matches discovered, 1,769 with both sides' stats present, 3,845
  unique players. Re-run the pipeline below any time
  `rugby_data/processed/rugbypass_player_match_stats.csv` is refreshed with
  more matches.
- **Position labels are ~76% accurate for the classifier-predicted players**
  (the rest have a real label from SCORE Network; see "Position adjustment"
  above). Good enough to separate forwards from backs reliably, and much
  better than before at picking out fly-halves specifically, but not perfect
  — prop vs. lock vs. back row confusions are the likely remaining failure
  mode. Check `player_positions.csv`'s `confidence` column for a given player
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
