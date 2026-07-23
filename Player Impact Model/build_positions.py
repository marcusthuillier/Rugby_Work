"""
build_positions.py
Assigns a position to every player in the dataset, so ratings can be
compared within position instead of on one universal scale that structurally
favors try-scoring backs (see fit_spm.py's stat weights -- tries dominate).

Real position labels only exist for one source: SCORE Network's URC player
profiles (rugby_data/raw/score_network/, 2024-25 season, 9 position
categories, ~723 players) -- see rugby_data/MANIFEST.md section 7. That's
~25% of our ~2,550 eligible players and only for URC, so the rest need to be
inferred.

Approach: train a classifier on the ~650 players we DO have a real label for
(features = their own average per-match box-score rates -- tackles vs
carries vs passes profiles genuinely differ by position, e.g. props tackle a
lot and rarely carry/pass far, scrum-halves pass a lot and rarely tackle),
then predict a position for everyone else from the same features. This is
semi-supervised label propagation, not blind clustering -- it's anchored to
real labels, and cross-validated accuracy is reported honestly rather than
assumed.

Run from this directory: python build_positions.py (requires
build_dataset.py to have been run first)
"""
import os
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import cross_val_score, StratifiedKFold

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
OUT_DIR = os.path.join(HERE, "data", "output")
SCORE_PATH = os.path.join(ROOT, "rugby_data", "raw", "score_network", "rugby_player_profiles_2024-25.csv")

STAT_COLS = [
    "carries", "carries_metres", "clean_breaks", "offloads",
    "defenders_beaten", "tries", "try_assists",
    "completed_tackles", "missed_tackles", "dominant_tackles",
    "turnovers_won", "turnovers_conceded", "passes",
    "kicking_points", "penalties_conceded", "lineouts_won", "yellow_cards",
]


def norm_name(n):
    return " ".join(str(n).strip().split()).title()


def main():
    wide = pd.read_csv(os.path.join(OUT_DIR, "player_match_wide.csv"))
    wide = wide[wide["side"].isin(["home", "away"])]

    print("Building per-player average per-match stat profile...")
    profile = wide.groupby("player_name")[STAT_COLS].mean().reset_index()
    profile["matches_played"] = wide.groupby("player_name")["game_id"].nunique().values

    score = pd.read_csv(SCORE_PATH)
    score["norm_name"] = score["Name"].apply(norm_name)
    score = score.drop_duplicates(subset="norm_name")  # a handful of same-name collisions, keep first

    labeled = profile.merge(
        score[["norm_name", "Position"]], left_on="player_name", right_on="norm_name", how="inner"
    )
    print(f"{len(labeled)} players matched to a real SCORE Network position label")
    print(labeled["Position"].value_counts().to_string())

    X_labeled = labeled[STAT_COLS].values
    y_labeled = labeled["Position"].values

    print("\nCross-validating classifier accuracy (5-fold, honest, not assumed)...")
    clf = RandomForestClassifier(n_estimators=300, max_depth=8, min_samples_leaf=3, random_state=42)
    cv_acc = cross_val_score(clf, X_labeled, y_labeled, cv=StratifiedKFold(5, shuffle=True, random_state=42))
    print(f"5-fold CV accuracy: {cv_acc.mean():.3f} (+/- {cv_acc.std():.3f}) "
          f"vs. a naive majority-class baseline of {labeled['Position'].value_counts(normalize=True).max():.3f}")

    clf.fit(X_labeled, y_labeled)

    unlabeled_mask = ~profile["player_name"].isin(labeled["player_name"])
    unlabeled = profile[unlabeled_mask]
    print(f"\nPredicting positions for {len(unlabeled)} remaining players...")
    pred_proba = clf.predict_proba(unlabeled[STAT_COLS].values)
    pred = clf.classes_[pred_proba.argmax(axis=1)]
    pred_confidence = pred_proba.max(axis=1)

    result = pd.concat([
        labeled[["player_name", "matches_played"]].assign(
            position=labeled["Position"].values, source="score_network_matched", confidence=1.0,
        ),
        unlabeled[["player_name", "matches_played"]].assign(
            position=pred, source="classifier_predicted", confidence=pred_confidence,
        ),
    ], ignore_index=True)

    out_path = os.path.join(OUT_DIR, "player_positions.csv")
    result.to_csv(out_path, index=False)
    print(f"\nSaved {len(result)} player positions -> {out_path}")
    print("\nPosition distribution (matched + predicted combined):")
    print(result["position"].value_counts().to_string())
    print(f"\nMean prediction confidence for the classifier-predicted group: "
          f"{result[result['source']=='classifier_predicted']['confidence'].mean():.3f}")


if __name__ == "__main__":
    main()
