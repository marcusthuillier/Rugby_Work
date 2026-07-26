"""
lineup_strength.py
Tests whether "who actually started/was named" carries injury/rotation signal
beyond what ELO already captures, using Player Impact Model's position-
adjusted player ratings (../Player Impact Model/data/output/
player_position_adjusted_rating.csv) joined onto the national-team box
scores it already has for Six Nations, Rugby Championship, and Rugby World
Cup (109 matches, 2019-2026, 10 traditional Tier-1 nations -- see that
project's build_dataset.py for the underlying RugbyPass source).

Approach:
  1. For each (match, team), sum the fielded 23 players' total_rating_z
     (position-adjusted z-score -- a prop rated +2 and a winger rated +2 are
     equally good FOR THEIR POSITION, so summing across positions in a
     lineup is meaningful).
  2. Compare that to the team's own EXPANDING-MEAN lineup strength from
     their prior matches in this dataset (no lookahead) -- the deviation
     ("deficit") is the injury/rotation signal: a team fielding a
     weaker-than-usual lineup (missing/injured/rested stars) has a negative
     deficit even if their season-long ELO hasn't moved yet.
  3. Check whether deficit_home - deficit_away explains variance in match
     outcome THAT ELO DOESN'T ALREADY EXPLAIN (i.e. the residual of
     home_win - home_prob_elo), via correlation and a joint logistic
     regression vs. elo_diff alone.

Honesty note: n=109 is small. Treat results as a screening test for whether
this is worth building into predict.py, not as a validated production
feature. Report the numbers as they come out, don't round up small-sample
noise into a confident claim.

Run from this directory: python lineup_strength.py (requires
../Player Impact Model/data/output/{player_match_wide,
player_position_adjusted_rating}.csv and data/output/features.csv from
features.py)
"""
import os
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_predict, StratifiedKFold
from sklearn.metrics import brier_score_loss, accuracy_score, log_loss

HERE = os.path.dirname(os.path.abspath(__file__))
PIM_DIR = os.path.join(HERE, "..", "Player Impact Model", "data", "output")
WIDE_PATH = os.path.join(PIM_DIR, "player_match_wide.csv")
RATINGS_PATH = os.path.join(PIM_DIR, "player_position_adjusted_rating.csv")
FEATURES_PATH = os.path.join(HERE, "data", "output", "features.csv")
OUT_PATH = os.path.join(HERE, "data", "output", "lineup_strength.csv")

INTL_COMPETITIONS = ["Six Nations", "Rugby Championship", "Rugby World Cup"]


def build_lineup_table():
    wide = pd.read_csv(WIDE_PATH)
    ratings = pd.read_csv(RATINGS_PATH)

    intl = wide[wide["competition"].isin(INTL_COMPETITIONS) & wide["side"].isin(["home", "away"])].copy()
    print(f"{len(intl)} intl player-match rows across {intl['game_id'].nunique()} matches")

    merged = intl.merge(ratings[["player_name", "total_rating_z"]], on="player_name", how="left")
    match_rate = merged["total_rating_z"].notna().mean()
    print(f"Player match rate to position-adjusted rating table: {match_rate:.1%}")
    # Unmatched players (low-appearance / name mismatch) treated as
    # replacement-level (z=0) rather than dropped, so a full 23-man squad is
    # always represented -- matches the position-adjusted scale, which is
    # centered at 0 per position.
    merged["total_rating_z"] = merged["total_rating_z"].fillna(0.0)

    team_match = merged.groupby(["game_id", "team", "side", "date", "home_team", "away_team"]).agg(
        lineup_strength=("total_rating_z", "mean"),
        n_players=("total_rating_z", "size"),
    ).reset_index()

    home = team_match[team_match["side"] == "home"].set_index("game_id")
    away = team_match[team_match["side"] == "away"].set_index("game_id")
    common = home.index.intersection(away.index)
    home, away = home.loc[common], away.loc[common]

    matches = pd.DataFrame({
        "game_id": common,
        "date": home["date"].values,
        "home_team": home["home_team"].values,
        "away_team": home["away_team"].values,
        "home_lineup_strength": home["lineup_strength"].values,
        "away_lineup_strength": away["lineup_strength"].values,
        "home_n_players": home["n_players"].values,
        "away_n_players": away["n_players"].values,
    }).sort_values("date").reset_index(drop=True)

    # Expanding-mean baseline per team from THEIR prior matches only (no
    # lookahead) -- this is what "normal strength" means for that team.
    team_history: dict[str, list] = {}

    def baseline_and_update(team: str, strength: float) -> float:
        history = team_history.setdefault(team, [])
        baseline = float(np.mean(history)) if history else 0.0
        history.append(strength)
        return baseline

    home_baselines, away_baselines = [], []
    for _, row in matches.iterrows():
        home_baselines.append(baseline_and_update(row["home_team"], row["home_lineup_strength"]))
        away_baselines.append(baseline_and_update(row["away_team"], row["away_lineup_strength"]))
    matches["home_baseline"] = home_baselines
    matches["away_baseline"] = away_baselines
    matches["home_deficit"] = matches["home_lineup_strength"] - matches["home_baseline"]
    matches["away_deficit"] = matches["away_lineup_strength"] - matches["away_baseline"]
    matches["lineup_edge"] = matches["home_deficit"] - matches["away_deficit"]

    return matches


def main():
    matches = build_lineup_table()
    matches.to_csv(OUT_PATH, index=False)
    print(f"Saved {len(matches)} matches -> {OUT_PATH}")

    print("\nLoading features.csv for ELO context and outcomes...")
    feat = pd.read_csv(FEATURES_PATH, parse_dates=["Date"])
    feat["_key"] = (feat["Date"].dt.strftime("%Y-%m-%d") + "|" + feat["Home_Team"] + "|" + feat["Away_Team"])
    matches["_key"] = matches["date"] + "|" + matches["home_team"] + "|" + matches["away_team"]

    merged = matches.merge(
        feat[["_key", "elo_diff", "home_prob_elo", "home_win"]], on="_key", how="inner"
    )
    print(f"{len(merged)} of {len(matches)} matches matched onto features.csv "
          f"(some drop if the exact date/team-name join misses)")

    if len(merged) < 20:
        print("Too few matched games to test signal meaningfully. Stopping.")
        return

    # Does lineup_edge explain the part of the outcome ELO doesn't already
    # explain? Correlate it against the ELO residual (home_win - home_prob_elo).
    residual = merged["home_win"] - merged["home_prob_elo"]
    corr = np.corrcoef(merged["lineup_edge"], residual)[0, 1]
    print(f"\nCorrelation(lineup_edge, ELO residual): {corr:+.3f}  (n={len(merged)})")
    print("  Positive = a stronger-than-usual home lineup coincides with ELO "
          "underestimating the home team that day, as the injury hypothesis predicts.")

    X_elo_only = merged[["elo_diff"]].values
    X_with_lineup = merged[["elo_diff", "lineup_edge"]].values
    y = merged["home_win"].astype(int).values

    cv = StratifiedKFold(5, shuffle=True, random_state=42)

    def cv_eval(X):
        clf = LogisticRegression(max_iter=1000)
        proba = cross_val_predict(clf, X, y, cv=cv, method="predict_proba")[:, 1]
        return {
            "accuracy": accuracy_score(y, (proba >= 0.5).astype(int)),
            "brier": brier_score_loss(y, proba),
            "logloss": log_loss(y, proba),
        }

    elo_only = cv_eval(X_elo_only)
    with_lineup = cv_eval(X_with_lineup)

    print(f"\n5-fold CV, ELO-diff only         : acc {elo_only['accuracy']*100:.1f}%  "
          f"Brier {elo_only['brier']:.4f}  LogLoss {elo_only['logloss']:.4f}")
    print(f"5-fold CV, ELO-diff + lineup_edge : acc {with_lineup['accuracy']*100:.1f}%  "
          f"Brier {with_lineup['brier']:.4f}  LogLoss {with_lineup['logloss']:.4f}")

    # Fit on ALL matched data (not CV) to inspect the learned coefficient's
    # sign/magnitude -- this is what predict.py would use for a live
    # log-odds shift, if the CV numbers above justify shipping it.
    full_clf = LogisticRegression(max_iter=1000).fit(X_with_lineup, y)
    print(f"\nFull-sample fitted coefficients: elo_diff={full_clf.coef_[0][0]:.5f}, "
          f"lineup_edge={full_clf.coef_[0][1]:.4f}")
    print(f"(n={len(merged)} -- small sample, treat the coefficient as a rough "
          f"screening estimate, not a precise calibration)")


if __name__ == "__main__":
    main()
