"""
fit_reconciled.py
Reconciles SPM and RAPM into one non-redundant rating, instead of leaving
them as two independently-estimated (and therefore partially-overlapping)
numbers. Standalone SPM and standalone RAPM (fit_spm.py, fit_rapm.py) each
try to explain the SAME margin variance from different information, so a
player who's good at tracked box-score things looks good in both, and simply
adding the two ratings together would double-count that overlap.

The fix (same idea behind ESPN's Real Plus-Minus in the NBA): fit ONE ridge
regression with BOTH the net box-score stats AND the player-identity
indicators as regressors, together.

  margin_home = home_advantage[competition]
              + sum_s(weight_s * net_stat_s)          <- same as SPM
              + sum_p(residual_p * player_indicator_p)  <- NEW: RAPM term,
                                                            but now only
                                                            capturing value
                                                            the stats above
                                                            didn't already
                                                            explain
              + error

Because both blocks are fit simultaneously, `residual_p` is the portion of
player p's on-pitch effect on margin that ISN'T explained by their own
tracked stats -- exactly the "kicking/game-management/things we don't
track" signal that showed up as SPM-vs-RAPM disagreement in compare_models.py,
now isolated into its own number instead of being confounded with a second
full estimate of the same box-score-visible value.

  total_rating_p = spm_avg_impact_p (own stat production, from fit_spm.py)
                    + residual_p     (value beyond what those stats explain)

Run from this directory: python fit_reconciled.py (requires build_dataset.py,
fit_spm.py and build_player_ratings.py to have been run first, for the stat
weights and per-player SPM ratings this builds on).
"""
import os
import json
import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import KFold, cross_val_score

HERE = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(HERE, "data", "output")

STAT_COLS = [
    "carries", "carries_metres", "clean_breaks", "offloads",
    "defenders_beaten", "tries", "try_assists",
    "completed_tackles", "missed_tackles", "dominant_tackles",
    "turnovers_won", "turnovers_conceded", "passes",
    "kicking_points", "penalties_conceded", "lineouts_won", "yellow_cards",
]
MIN_APPEARANCES = 3


def build_net_stats(wide, matches):
    team_match = wide.groupby(["game_id", "side", "competition"])[STAT_COLS].sum().reset_index()
    home = team_match[team_match["side"] == "home"].set_index("game_id")
    away = team_match[team_match["side"] == "away"].set_index("game_id")
    common = home.index.intersection(away.index)
    home, away = home.loc[common], away.loc[common]
    net = (home[STAT_COLS] - away[STAT_COLS]).reset_index(drop=True)
    net.columns = [f"net_{c}" for c in STAT_COLS]
    net["game_id"] = common.values
    return net


def main():
    matches = pd.read_csv(os.path.join(OUT_DIR, "matches.csv"))
    wide = pd.read_csv(os.path.join(OUT_DIR, "player_match_wide.csv"))
    wide = wide[wide["side"].isin(["home", "away"])]

    print("Building net box-score stats per match...")
    net = build_net_stats(wide, matches)
    matches = matches.merge(net, on="game_id", how="inner")
    print(f"{len(matches)} matches with both sides' stats present")

    appearance_counts = wide["player_name"].value_counts()
    eligible_players = appearance_counts[appearance_counts >= MIN_APPEARANCES].index
    wide = wide[wide["player_name"].isin(eligible_players)]

    match_ids = matches["game_id"].tolist()
    match_index = {gid: i for i, gid in enumerate(match_ids)}
    player_index = {p: i for i, p in enumerate(eligible_players)}

    rows, cols, vals = [], [], []
    for _, r in wide.iterrows():
        gid = r["game_id"]
        if gid not in match_index:
            continue
        rows.append(match_index[gid])
        cols.append(player_index[r["player_name"]])
        vals.append(1.0 if r["side"] == "home" else -1.0)

    n_matches, n_players = len(match_ids), len(eligible_players)
    player_matrix = sp.csr_matrix((vals, (rows, cols)), shape=(n_matches, n_players))
    nnz_per_row = np.diff(player_matrix.tocsr().indptr)
    has_data = nnz_per_row > 0
    print(f"{has_data.sum()} of {n_matches} matches have player-identity data")

    net_cols = [f"net_{c}" for c in STAT_COLS]
    X_net = matches[net_cols].astype(float)
    means, stds = X_net.mean(), X_net.std().replace(0, 1)
    X_net_std = (X_net - means) / stds

    comp_dummies = pd.get_dummies(matches["competition"], prefix="comp", drop_first=False)

    X_dense = pd.concat([X_net_std, comp_dummies], axis=1).astype(float)
    X_combined = sp.hstack([sp.csr_matrix(X_dense.values), player_matrix]).tocsr()
    y = matches["margin"].astype(float).values

    X_combined, y = X_combined[has_data], y[has_data]
    print(f"\nFitting joint RidgeCV (5-fold, sparse): {X_combined.shape[1]} regressors "
          f"({len(net_cols)} stats + {comp_dummies.shape[1]} competitions + {n_players} players)...")
    alphas = np.logspace(0, 5, 40)
    model = RidgeCV(alphas=alphas, cv=5)
    model.fit(X_combined, y)
    print(f"Chosen alpha: {model.alpha_:.3g}")

    cv_r2 = cross_val_score(model, X_combined, y, cv=KFold(5, shuffle=True, random_state=42), scoring="r2")
    print(f"5-fold CV R^2: {cv_r2.mean():.3f} (+/- {cv_r2.std():.3f})")

    n_stat = len(net_cols)
    n_comp = comp_dummies.shape[1]
    stat_coef_std = model.coef_[:n_stat]
    stat_weights = pd.Series(stat_coef_std / stds.values, index=STAT_COLS)
    residual_coef = model.coef_[n_stat + n_comp:]

    residual_df = pd.DataFrame({
        "player_name": eligible_players,
        "residual_impact": residual_coef,
        "appearances": appearance_counts.loc[eligible_players].values,
    })

    spm_leaderboard = pd.read_csv(os.path.join(OUT_DIR, "player_leaderboard.csv"))
    combined = residual_df.merge(
        spm_leaderboard[["player_name", "matches_played", "avg_impact", "total_impact"]],
        on="player_name", how="left",
    )
    combined["total_rating"] = combined["avg_impact"].fillna(0) + combined["residual_impact"]

    out_path = os.path.join(OUT_DIR, "player_reconciled_rating.csv")
    combined.sort_values("total_rating", ascending=False).to_csv(out_path, index=False)
    print(f"\nSaved reconciled ratings -> {out_path}")

    print("\nJoint-model stat weights (should closely match standalone SPM):")
    print(stat_weights.sort_values(ascending=False).to_string())

    qualified = combined[combined["appearances"] >= 10]
    print(f"\nTop 15 by TOTAL RATING (SPM stat-value + residual, min 10 appearances, "
          f"{len(qualified)} of {len(combined)} qualify):")
    print(qualified.sort_values("total_rating", ascending=False).head(15)
          [["player_name", "appearances", "avg_impact", "residual_impact", "total_rating"]]
          .to_string(index=False))

    print("\nBiggest RESIDUALS (value the box-score stats above didn't already explain -- "
          "expect playmakers/kickers here):")
    print(qualified.sort_values("residual_impact", ascending=False).head(15)
          [["player_name", "appearances", "avg_impact", "residual_impact"]]
          .to_string(index=False))

    meta = {
        "n_matches_used": int(has_data.sum()),
        "n_players": int(n_players),
        "min_appearances": MIN_APPEARANCES,
        "alpha": float(model.alpha_),
        "cv_r2_mean": float(cv_r2.mean()),
        "cv_r2_std": float(cv_r2.std()),
    }
    with open(os.path.join(OUT_DIR, "reconciled_model_meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    print(f"\nModel meta: {meta}")


if __name__ == "__main__":
    main()
