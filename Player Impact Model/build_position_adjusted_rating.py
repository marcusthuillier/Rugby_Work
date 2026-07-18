"""
build_position_adjusted_rating.py
Fixes the "tries dominate so wingers dominate every leaderboard" problem in
player_reconciled_rating.csv by comparing each player only to others at
their own position (build_positions.py), instead of on one universal scale.

For each of the three rating components (avg_impact, residual_impact,
total_rating), computes a within-position z-score:

    z_p = (rating_p - mean(rating | position_p)) / std(rating | position_p)

A z-score of +2 means "two standard deviations better than the typical
player at this position," directly comparable across positions -- a prop at
+2 and a winger at +2 are equally exceptional *for their position*, even
though their raw point totals look nothing alike.

Run from this directory: python build_position_adjusted_rating.py (requires
build_positions.py and fit_reconciled.py to have been run first)
"""
import os
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(HERE, "data", "output")

MIN_MATCHES = 10
MIN_POSITION_GROUP_SIZE = 15  # positions with fewer qualified players than
                               # this get an unreliable mean/std -- flagged,
                               # not silently trusted


def zscore_within_group(df, value_col, group_col):
    grp = df.groupby(group_col)[value_col]
    mean, std = grp.transform("mean"), grp.transform("std")
    return (df[value_col] - mean) / std.replace(0, pd.NA)


def main():
    reconciled = pd.read_csv(os.path.join(OUT_DIR, "player_reconciled_rating.csv"))
    positions = pd.read_csv(os.path.join(OUT_DIR, "player_positions.csv"))[["player_name", "position", "source", "confidence"]]

    df = reconciled.merge(positions, on="player_name", how="left")
    df = df[df["matches_played"].fillna(0) >= MIN_MATCHES].copy()
    print(f"{len(df)} players with >= {MIN_MATCHES} matches and a position assigned")

    group_sizes = df["position"].value_counts()
    small_groups = group_sizes[group_sizes < MIN_POSITION_GROUP_SIZE].index.tolist()
    if small_groups:
        print(f"NOTE: these positions have < {MIN_POSITION_GROUP_SIZE} qualified players, "
              f"so their z-scores are noisier than the rest: {small_groups}")

    for col in ["avg_impact", "residual_impact", "total_rating"]:
        df[f"{col}_z"] = zscore_within_group(df, col, "position")

    out_path = os.path.join(OUT_DIR, "player_position_adjusted_rating.csv")
    df.sort_values("total_rating_z", ascending=False).to_csv(out_path, index=False)
    print(f"Saved -> {out_path}")

    print(f"\nTop 20 by position-adjusted total rating (z-score within position, min {MIN_MATCHES} matches):")
    print(df.sort_values("total_rating_z", ascending=False).head(20)
          [["player_name", "position", "matches_played", "total_rating", "total_rating_z"]]
          .to_string(index=False))

    print("\nTop 3 within each position (so every position group is represented):")
    for pos, g in df.groupby("position"):
        top3 = g.sort_values("total_rating_z", ascending=False).head(3)
        print(f"\n{pos} ({len(g)} qualified players):")
        print(top3[["player_name", "matches_played", "total_rating", "total_rating_z"]].to_string(index=False))


if __name__ == "__main__":
    main()
