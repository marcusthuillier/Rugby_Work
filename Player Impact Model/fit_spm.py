"""
fit_spm.py
Statistical Plus-Minus (SPM): learns a "points value" per box-score stat
category by regressing match margin on each team's net stat differential
(team's own aggregated stats minus the opponent's), ridge-regularized since
the 13 stat categories are correlated (carries vs carries_metres, completed
vs missed tackles, etc.).

Model: margin_home = home_advantage[competition] + sum_s(weight_s * net_stat_s) + error
  net_stat_s = home_team_total_s - away_team_total_s

Once weight_s is learned, a player's per-match impact is their OWN stat line
dotted with the same weights (no re-fitting needed) -- this is what makes it
a "statistical" plus-minus: value is attributed to what a player actually did,
not to lineup identity (see fit_rapm.py for the complementary lineup-based
model).

Regularization strength (ridge alpha) is chosen via 5-fold cross-validation
(RidgeCV), not picked by hand.

Run from this directory: python fit_spm.py (requires data/output/matches.csv
and data/output/player_match_wide.csv from build_dataset.py)
"""
import os
import numpy as np
import pandas as pd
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


def build_team_match_table(wide):
    """One row per (game_id, side): summed stats across that side's players."""
    grouped = wide.groupby(["game_id", "side", "competition"])[STAT_COLS].sum().reset_index()
    return grouped


def build_regression_table(team_match, matches):
    home = team_match[team_match["side"] == "home"].set_index("game_id")
    away = team_match[team_match["side"] == "away"].set_index("game_id")
    common = home.index.intersection(away.index)
    home, away = home.loc[common], away.loc[common]

    net = (home[STAT_COLS] - away[STAT_COLS]).reset_index(drop=True)
    net.columns = [f"net_{c}" for c in STAT_COLS]
    net["game_id"] = common.values
    net["competition"] = home["competition"].values

    df = net.merge(matches[["game_id", "margin"]], on="game_id")
    return df


def main():
    matches = pd.read_csv(os.path.join(OUT_DIR, "matches.csv"))
    wide = pd.read_csv(os.path.join(OUT_DIR, "player_match_wide.csv"))
    wide = wide[wide["side"].isin(["home", "away"])]

    print("Aggregating team-level stats per match...")
    team_match = build_team_match_table(wide)
    reg_df = build_regression_table(team_match, matches)
    print(f"{len(reg_df)} matches with both sides' stats present (of {len(matches)} total discovered)")

    net_cols = [f"net_{c}" for c in STAT_COLS]
    comp_dummies = pd.get_dummies(reg_df["competition"], prefix="comp", drop_first=False)
    X = pd.concat([reg_df[net_cols], comp_dummies], axis=1).astype(float)
    y = reg_df["margin"].astype(float)

    # Standardize net-stat columns only (competition dummies stay 0/1 so their
    # coefficients are directly interpretable as a home-advantage-by-competition
    # intercept shift); ridge penalizes standardized scale fairly across stats.
    means = X[net_cols].mean()
    stds = X[net_cols].std().replace(0, 1)
    X_std = X.copy()
    X_std[net_cols] = (X[net_cols] - means) / stds

    print("\nFitting RidgeCV (5-fold) to pick regularization strength...")
    alphas = np.logspace(-2, 4, 50)
    model = RidgeCV(alphas=alphas, cv=5)
    model.fit(X_std, y)
    print(f"Chosen alpha: {model.alpha_:.3g}")

    cv_r2 = cross_val_score(model, X_std, y, cv=KFold(5, shuffle=True, random_state=42), scoring="r2")
    print(f"5-fold CV R^2: {cv_r2.mean():.3f} (+/- {cv_r2.std():.3f})")

    # Un-standardize the net-stat weights so they're directly usable on raw
    # per-player stat values (weight_raw = weight_std / std).
    coef = pd.Series(model.coef_, index=X.columns)
    weights_raw = coef[net_cols] / stds
    weights_raw.index = [c.replace("net_", "") for c in weights_raw.index]

    weights_path = os.path.join(OUT_DIR, "spm_stat_weights.csv")
    weights_df = weights_raw.rename("points_value").reset_index().rename(columns={"index": "stat_name"})
    weights_df = weights_df.sort_values("points_value", ascending=False)
    weights_df.to_csv(weights_path, index=False)
    print(f"\nSaved per-stat point values -> {weights_path}")
    print(weights_df.to_string(index=False))

    comp_effects = coef[[c for c in X.columns if c.startswith("comp_")]]
    comp_effects.index = [c.replace("comp_", "") for c in comp_effects.index]
    comp_path = os.path.join(OUT_DIR, "spm_competition_effects.csv")
    comp_effects.rename("home_advantage_pts").reset_index().rename(
        columns={"index": "competition"}
    ).to_csv(comp_path, index=False)
    print(f"\nSaved per-competition home-advantage effects -> {comp_path}")

    meta = {
        "n_matches": int(len(reg_df)),
        "alpha": float(model.alpha_),
        "cv_r2_mean": float(cv_r2.mean()),
        "cv_r2_std": float(cv_r2.std()),
        "intercept": float(model.intercept_),
    }
    import json
    with open(os.path.join(OUT_DIR, "spm_model_meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    print(f"\nModel meta: {meta}")


if __name__ == "__main__":
    main()
