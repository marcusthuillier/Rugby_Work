"""
fit_rapm.py
Regularized Adjusted Plus-Minus (RAPM): the complementary model to fit_spm.py.
Ignores box-score stats entirely -- uses only *which players were on each
side* -- and regresses match margin on player-identity indicators, ridge
regularized (essential here: ~3,200 players across ~1,300 matches, so the
design matrix is wider than it is tall).

Model: margin_home = home_advantage[competition]
                    + sum_p(coef_p * indicator_p)  where indicator_p is
                      +1 if player p played for the home side, -1 if for the
                      away side, 0 if they didn't play in this match
                    + error

coef_p is interpreted as player p's estimated point swing per match,
controlling for whoever else was on the pitch alongside/against them --
this is what a pure lineup-based model can tell you that a box-score model
(fit_spm.py) can't: it captures value that isn't visible in the 13 tracked
stat categories (positioning, decision-making that enables teammates'
tries, defensive organization, etc.), at the cost of not explaining *why*
a player is valuable.

Uses a sparse design matrix (scipy.sparse) since it's ~3,200 columns wide.

Run from this directory: python fit_rapm.py (requires data/output/matches.csv
and data/output/player_match_wide.csv from build_dataset.py)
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

MIN_APPEARANCES = 3  # players with fewer appearances than this are dropped
                       # from the design matrix (their coefficient would be
                       # almost pure noise / fully absorbed by regularization
                       # anyway) but kept in the raw data for reference.


def main():
    matches = pd.read_csv(os.path.join(OUT_DIR, "matches.csv"))
    wide = pd.read_csv(os.path.join(OUT_DIR, "player_match_wide.csv"))
    wide = wide[wide["side"].isin(["home", "away"])]

    appearance_counts = wide["player_name"].value_counts()
    eligible_players = appearance_counts[appearance_counts >= MIN_APPEARANCES].index
    print(f"{len(appearance_counts)} unique players total, {len(eligible_players)} with "
          f">= {MIN_APPEARANCES} appearances (used as design-matrix columns)")

    wide = wide[wide["player_name"].isin(eligible_players)]
    match_ids = matches["game_id"].tolist()
    match_index = {gid: i for i, gid in enumerate(match_ids)}
    player_index = {p: i for i, p in enumerate(eligible_players)}

    rows, cols, vals = [], [], []
    for _, r in wide.iterrows():
        gid = r["game_id"]
        if gid not in match_index:
            continue
        row_i = match_index[gid]
        col_i = player_index[r["player_name"]]
        val = 1.0 if r["side"] == "home" else -1.0
        rows.append(row_i)
        cols.append(col_i)
        vals.append(val)

    n_matches, n_players = len(match_ids), len(eligible_players)
    player_matrix = sp.csr_matrix((vals, (rows, cols)), shape=(n_matches, n_players))

    comp_dummies = pd.get_dummies(matches["competition"], prefix="comp", drop_first=False)
    comp_matrix = sp.csr_matrix(comp_dummies.values.astype(float))
    X = sp.hstack([player_matrix, comp_matrix]).tocsr()
    y = matches["margin"].astype(float).values

    # Only keep matches where at least one player indicator is present (i.e.
    # we actually have stats for that match) -- matches with zero player data
    # would contribute pure noise (margin explained only by the competition
    # intercept). NOTE: must check nnz per row, not the row *sum* -- a full
    # match with ~20 home (+1) and ~20 away (-1) players sums to ~0 even
    # though it has plenty of data, which would wrongly flag it as empty.
    nnz_per_row = np.diff(player_matrix.tocsr().indptr)
    has_data = nnz_per_row > 0
    print(f"{has_data.sum()} of {n_matches} matches have at least some player data")
    X, y = X[has_data], y[has_data]

    print("\nFitting RidgeCV (5-fold, sparse) to pick regularization strength...")
    alphas = np.logspace(0, 5, 40)
    model = RidgeCV(alphas=alphas, cv=5)
    model.fit(X, y)
    print(f"Chosen alpha: {model.alpha_:.3g}")

    cv_r2 = cross_val_score(model, X, y, cv=KFold(5, shuffle=True, random_state=42), scoring="r2")
    print(f"5-fold CV R^2: {cv_r2.mean():.3f} (+/- {cv_r2.std():.3f})")

    player_coefs = model.coef_[:n_players]
    ratings = pd.DataFrame({
        "player_name": eligible_players,
        "rapm": player_coefs,
        "appearances": appearance_counts.loc[eligible_players].values,
    }).sort_values("rapm", ascending=False)

    ratings_path = os.path.join(OUT_DIR, "player_rapm.csv")
    ratings.to_csv(ratings_path, index=False)
    print(f"\nSaved RAPM ratings ({len(ratings)} players) -> {ratings_path}")

    print(f"\nTop 15 by RAPM (points swing per match, min {MIN_APPEARANCES} appearances):")
    print(ratings.head(15).to_string(index=False))

    meta = {
        "n_matches_used": int(has_data.sum()),
        "n_players": int(n_players),
        "min_appearances": MIN_APPEARANCES,
        "alpha": float(model.alpha_),
        "cv_r2_mean": float(cv_r2.mean()),
        "cv_r2_std": float(cv_r2.std()),
    }
    with open(os.path.join(OUT_DIR, "rapm_model_meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    print(f"\nModel meta: {meta}")


if __name__ == "__main__":
    main()
