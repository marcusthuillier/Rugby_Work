"""
combined_rating_test.py
Empirically tests whether combining the single-Elo rating with the
Attack/Defense split actually beats either one alone (rather than assuming
it does), then demonstrates using all of it together on one concrete
example match: New Zealand (home) vs France.

Part 1 -- Brier score comparison, honestly measured:
  a) Single Elo alone (ELO.csv's own Prob_Home column)
  b) Attack/Defense alone (net attack-defense differential, run through the
     already-fitted calibration from attack_defense_elo.py)
  c) Simple 50/50 average of (a) and (b)
  d) A fitted logistic blend of (a) and (b) as two features -- the best a
     linear combination in logit-space can do -- scored via cross-validation
     so the "best" blend isn't just overfit to this same data

Part 2 -- concrete prediction example: New Zealand (home) vs France, using
current end-of-history ratings from get_rank.csv and
attack_defense_ratings.csv. Shows win probability from all three approaches,
plus the predicted score/margin that only the Attack/Defense model can give
you (the single Elo has no way to predict an actual scoreline).

Run from the ELOR/ directory: python combined_rating_test.py
"""
import os
import json
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import KFold, cross_val_score

from attack_defense_elo import run_attack_defense

HERE = os.path.dirname(os.path.abspath(__file__))
FIXTURES_PATH = os.path.join(HERE, "data", "input", "fixtures.csv")
OUT_DIR = os.path.join(HERE, "data", "output")


def brier(p, outcomes):
    return float(np.mean((np.array(p) - outcomes) ** 2))


def part1_brier_comparison():
    print("=" * 70)
    print("PART 1: Brier score comparison -- Elo alone vs Attack/Defense alone vs combined")
    print("=" * 70)

    fixtures = pd.read_csv(FIXTURES_PATH)
    fixtures[["Home_Score", "Away_Score"]] = fixtures[["Home_Score", "Away_Score"]].astype(int)
    fixtures["Margin"] = fixtures["Home_Score"] - fixtures["Away_Score"]
    outcomes = np.where(fixtures["Margin"] > 0, 1.0, np.where(fixtures["Margin"] < 0, 0.0, 0.5))

    elo = pd.read_csv(os.path.join(OUT_DIR, "ELO.csv"))
    p_elo = elo["Prob_Home"].astype(float).values

    with open(os.path.join(OUT_DIR, "attack_defense_meta.json"), encoding="utf-8") as f:
        ad_meta = json.load(f)
    baseline = ad_meta["baseline_score"]

    print("\nRe-running attack/defense with its fitted hyperparameters to get "
          "net-differential-at-time-of-match for every game...")
    _, _, net_diffs = run_attack_defense(
        fixtures, ad_meta["K_att"], ad_meta["K_def"], ad_meta["home_advantage_points"], baseline
    )
    calib_coef, calib_intercept = ad_meta["calibration_coef"], ad_meta["calibration_intercept"]
    logit = calib_intercept + calib_coef * np.array(net_diffs)
    p_ad = 1.0 / (1 + np.exp(-logit))

    b_elo = brier(p_elo, outcomes)
    b_ad = brier(p_ad, outcomes)
    b_avg = brier((p_elo + p_ad) / 2, outcomes)

    non_draw = fixtures["Margin"] != 0
    X = np.column_stack([p_elo, p_ad])[non_draw]
    y = (fixtures["Margin"][non_draw] > 0).astype(int).values
    blend_model = LogisticRegression()
    blend_model.fit(X, y)
    cv_blend = -cross_val_score(
        blend_model, X, y, cv=KFold(5, shuffle=True, random_state=42), scoring="neg_brier_score"
    ).mean()
    p_blend_full = blend_model.predict_proba(np.column_stack([p_elo, p_ad]))[:, 1]
    b_blend_full = brier(p_blend_full, outcomes)

    print(f"\n{'Method':<40} {'Brier score':>12}")
    print(f"{'-'*40} {'-'*12}")
    print(f"{'Single Elo alone':<40} {b_elo:>12.4f}")
    print(f"{'Attack/Defense alone':<40} {b_ad:>12.4f}")
    print(f"{'Simple 50/50 average':<40} {b_avg:>12.4f}")
    print(f"{'Fitted logistic blend (in-sample)':<40} {b_blend_full:>12.4f}")
    print(f"{'Fitted logistic blend (5-fold CV)':<40} {cv_blend:>12.4f}")
    print(f"\nBlend weights: Elo={blend_model.coef_[0][0]:.3f}, Attack/Defense={blend_model.coef_[0][1]:.3f}, "
          f"intercept={blend_model.intercept_[0]:.3f}")

    best = min([("Single Elo alone", b_elo), ("Attack/Defense alone", b_ad),
                ("Simple average", b_avg), ("Fitted blend (CV)", cv_blend)], key=lambda x: x[1])
    print(f"\nBest (lower is better): {best[0]} at {best[1]:.4f}")

    return blend_model


def part2_example_prediction(blend_model):
    print("\n" + "=" * 70)
    print("PART 2: Example prediction -- New Zealand (home) vs France")
    print("=" * 70)

    rank = pd.read_csv(os.path.join(OUT_DIR, "get_rank.csv"))
    ad = pd.read_csv(os.path.join(OUT_DIR, "attack_defense_ratings.csv"))
    with open(os.path.join(OUT_DIR, "attack_defense_meta.json"), encoding="utf-8") as f:
        ad_meta = json.load(f)

    home, away = "New Zealand", "France"
    home_elo = float(rank.loc[rank["Team"] == home, "ELO"].iloc[0])
    away_elo = float(rank.loc[rank["Team"] == away, "ELO"].iloc[0])
    home_att, home_def = ad.loc[ad["Team"] == home, ["Attack", "Defense"]].iloc[0]
    away_att, away_def = ad.loc[ad["Team"] == away, ["Attack", "Defense"]].iloc[0]

    print(f"\nCurrent ratings:")
    print(f"  {home:15s} Elo={home_elo:.0f}  Attack={home_att:.1f}  Defense={home_def:.1f}")
    print(f"  {away:15s} Elo={away_elo:.0f}  Attack={away_att:.1f}  Defense={away_def:.1f}")

    # -- 1. Single Elo win probability (same formula as functions.py's Probability(),
    #    with the recalibrated home_advantage baked in)
    HOME_ADV_ELO = 125
    p_elo = 1.0 / (1 + 10 ** ((away_elo - (home_elo + HOME_ADV_ELO)) / 400))

    # -- 2. Attack/Defense: predicted scores AND win probability
    baseline = ad_meta["baseline_score"]
    home_adv_ad = ad_meta["home_advantage_points"]
    exp_home_score = baseline * 10 ** ((home_att + home_adv_ad - away_def) / 400)
    exp_away_score = baseline * 10 ** ((away_att - home_def) / 400)
    net_diff = (home_att + home_adv_ad - away_def) - (away_att - home_def)
    logit = ad_meta["calibration_intercept"] + ad_meta["calibration_coef"] * net_diff
    p_ad = 1.0 / (1 + np.exp(-logit))

    # -- 3. Combined (fitted blend from Part 1)
    p_blend = blend_model.predict_proba([[p_elo, p_ad]])[0, 1]
    p_avg = (p_elo + p_ad) / 2

    print(f"\n{home} win probability:")
    print(f"  Single Elo alone:        {p_elo*100:5.1f}%")
    print(f"  Attack/Defense alone:    {p_ad*100:5.1f}%")
    print(f"  Simple average:          {p_avg*100:5.1f}%")
    print(f"  Fitted blend:            {p_blend*100:5.1f}%")

    print(f"\nPredicted score (Attack/Defense model -- Elo alone cannot do this):")
    print(f"  {home:15s} {exp_home_score:5.1f}")
    print(f"  {away:15s} {exp_away_score:5.1f}")
    print(f"  Predicted margin: {home} by {exp_home_score - exp_away_score:.1f}")


if __name__ == "__main__":
    model = part1_brier_comparison()
    part2_example_prediction(model)
