"""
elo_calibration_check.py
Checks whether the existing single-Elo system's hyperparameters (K=40,
home_advantage=75, hardcoded in functions.py) are actually well-tuned, or
just the values that happened to be picked when the system was built.
Diagnostic only -- does not modify functions.py or the live pipeline;
reuses its EloRating()/Probability() functions directly so this is testing
the *exact* existing formula, not a reimplementation of it.

Grid-searches K and home_advantage, scoring each combination by Brier score
over the complete match history (in time-sequence order, same convention
the system's own quality is already implicitly judged by -- not a held-out
backtest, since a rating system's probability at each match is already only
a function of past matches, so there's no look-ahead to guard against here
the way there was for attack_defense_elo.py's post-hoc calibration step).

One thing found while writing this worth flagging up front: EloRating()'s
`cor = 2.2 / ((P_home - P_away) * 0.001 + 2.2)` correction factor is
effectively a no-op. (P_home - P_away) ranges roughly [-1, 1], so that term
is at most +/-0.001 -- negligible next to 2.2 -- meaning `cor` sits at
~1.0000(+/-0.0005) regardless of the actual probability gap. It's clearly
*meant* to dampen updates when the model is already confident, but as
written it doesn't do anything measurable. This script doesn't change that
formula (out of scope for a hyperparameter check), just flags it.

Run from the ELOR/ directory: python elo_calibration_check.py
"""
import os
import json
import numpy as np
import pandas as pd
from functions import EloRating

HERE = os.path.dirname(os.path.abspath(__file__))
FIXTURES_PATH = os.path.join(HERE, "data", "input", "fixtures.csv")
OUT_DIR = os.path.join(HERE, "data", "output")


def run_elo(df: pd.DataFrame, K: float, home_adv: float):
    team_ratings: dict[str, float] = {}
    probs = []
    for _, row in df.iterrows():
        home, away = row["Home_Team"], row["Away_Team"]
        r_home = team_ratings.get(home, 1500.0)
        r_away = team_ratings.get(away, 1500.0)
        diff = int(row["Margin"])
        d = row["Home_Away_Draw"]

        r_home_new, r_away_new, p_home, _ = EloRating(r_home, r_away, diff, K, d, home_advantage=home_adv)
        probs.append(p_home)
        team_ratings[home] = r_home_new
        team_ratings[away] = r_away_new
    return probs


def brier(probs, df):
    outcomes = np.where(df["Margin"] > 0, 1.0, np.where(df["Margin"] < 0, 0.0, 0.5))
    return float(np.mean((np.array(probs) - outcomes) ** 2))


def main():
    df = pd.read_csv(FIXTURES_PATH)
    df[["Home_Score", "Away_Score"]] = df[["Home_Score", "Away_Score"]].astype(int)
    df["Margin"] = df["Home_Score"] - df["Away_Score"]
    df["Home_Away_Draw"] = np.where(df.Margin > 0, 1, np.where(df.Margin < 0, 0, 0.5))

    print(f"Grid-searching K and home_advantage against the EXISTING EloRating() formula "
          f"(functions.py, unmodified) over {len(df)} matches...")

    current_K, current_home_adv = 40, 75
    results = []
    for K in [10, 20, 30, 40, 50, 60, 80, 100]:
        for home_adv in [0, 25, 50, 75, 100, 125, 150]:
            probs = run_elo(df, K, home_adv)
            b = brier(probs, df)
            results.append((K, home_adv, b))
            marker = "  <-- CURRENT DEFAULT" if (K, home_adv) == (current_K, current_home_adv) else ""
            print(f"  K={K:>3} home_adv={home_adv:>3}  Brier={b:.4f}{marker}")

    results.sort(key=lambda x: x[2])
    best_K, best_home_adv, best_brier = results[0]
    current_brier = next(b for K, h, b in results if (K, h) == (current_K, current_home_adv))

    print(f"\nCurrent default (K={current_K}, home_adv={current_home_adv}): Brier = {current_brier:.4f}")
    print(f"Best found      (K={best_K}, home_adv={best_home_adv}): Brier = {best_brier:.4f}")
    improvement = current_brier - best_brier
    print(f"Improvement available: {improvement:.4f} Brier points "
          f"({'genuinely better' if improvement > 0.001 else 'negligible -- current default is already near-optimal'})")

    print("\nTop 10 configurations:")
    for K, h, b in results[:10]:
        print(f"  K={K:>3} home_adv={h:>3}  Brier={b:.4f}")

    meta = {
        "current_K": current_K, "current_home_advantage": current_home_adv, "current_brier": round(current_brier, 4),
        "best_K": best_K, "best_home_advantage": best_home_adv, "best_brier": round(best_brier, 4),
        "improvement": round(improvement, 4),
        "note": "cor correction factor in EloRating() is effectively a no-op (~1.0 always) due to a "
                "0.001 scaling factor applied to a value bounded [-1,1] -- flagged, not changed, in this pass.",
    }
    with open(os.path.join(OUT_DIR, "elo_calibration_check.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    print(f"\nSaved -> {os.path.join(OUT_DIR, 'elo_calibration_check.json')}")


if __name__ == "__main__":
    main()
