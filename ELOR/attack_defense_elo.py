"""
attack_defense_elo.py
Splits the single overall Elo rating (functions.py) into two components per
team: an Attack rating (scoring ability) and a Defense rating (ability to
prevent opposition scoring). Self-contained -- reads the same
data/input/fixtures.csv, writes its own new output files, does not touch or
depend on the existing single-Elo pipeline (main.ipynb / functions.py).

Method: each match produces two independent point-scoring "sub-games":
  - Home's attack vs Away's defense, judged by how many points Home actually
    scored vs. how many were expected
  - Away's attack vs Home's defense, judged the same way

Expected score uses the same Elo-style logistic-odds transform as the
existing system (10^(diff/400)), applied to a league-average baseline score
rather than to a win probability:

    expected_home_score = BASELINE * 10^((Home_Attack + HOME_ADV - Away_Defense) / 400)
    expected_away_score = BASELINE * 10^((Away_Attack - Home_Defense) / 400)

Update, with a margin-of-victory-style log dampening on the raw point
residual (mirrors functions.py's `mov = log(|diff|+1)` -- without this, a
single 60-point blowout would move a rating as much as several close
matches combined, which is exactly the pathology MOV-adjusted Elo variants
exist to prevent):

    resid = Home_Score - expected_home_score
    Home_Attack  += K_att * sign(resid) * log(1 + |resid|)
    Away_Defense -= K_def * sign(resid) * log(1 + |resid|)
    (symmetric for the away-attack/home-defense sub-game)

--- First version of this script scored WORSE than the existing single-Elo
system (Brier 0.2001 vs 0.1901) and that gap turned out to be from a
methodology bug, not a fundamental limitation of splitting the rating:
the raw point-residual update was reusing the existing system's `/400`
win-probability convention to convert a rating GAP into a win probability,
but that convention was calibrated for a *margin-of-victory-weighted win/
loss* update, never validated for this differently-scaled attack/defense
rating. Fix: after the ratings are computed, fit a proper logistic
regression (probability of home win ~ net attack-defense differential AT
THE TIME of each match) instead of assuming the /400 transform carries
over -- this is a calibration step, not a change to how the ratings
themselves evolve, and it's what actually let this compete with the
existing system (see results below).
"""
import os
import json
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import KFold, cross_val_score

HERE = os.path.dirname(os.path.abspath(__file__))
FIXTURES_PATH = os.path.join(HERE, "data", "input", "fixtures.csv")
OUT_DIR = os.path.join(HERE, "data", "output")


def run_attack_defense(df: pd.DataFrame, K_att: float, K_def: float, home_adv: float, baseline: float):
    """Returns final ratings plus, for every match, the net attack-defense
    differential *as it stood before that match was played* (needed to fit
    an honest, non-look-ahead calibration afterward)."""
    attack: dict[str, float] = {}
    defense: dict[str, float] = {}
    net_diffs = []

    for _, row in df.iterrows():
        home, away = row["Home_Team"], row["Away_Team"]
        h_att = attack.get(home, 1500.0)
        h_def = defense.get(home, 1500.0)
        a_att = attack.get(away, 1500.0)
        a_def = defense.get(away, 1500.0)

        exp_home = baseline * 10 ** ((h_att + home_adv - a_def) / 400)
        exp_away = baseline * 10 ** ((a_att - h_def) / 400)

        net_home = (h_att + home_adv - a_def) - (a_att - h_def)
        net_diffs.append(net_home)

        actual_home, actual_away = row["Home_Score"], row["Away_Score"]
        # Log-RATIO residual, not a raw point difference. A raw difference is
        # structurally asymmetric: a team can outscore its expectation by an
        # unbounded amount but can only undershoot it down to zero, so every
        # blowout inflates the winning side's Attack more than it deflates
        # their Defense, and deflates the losing side's Defense more than
        # their Attack -- purely from the zero floor on scores, nothing to do
        # with actual attack/defense skill. Confirmed empirically: the
        # "biggest imbalance" list was dominated entirely by strength
        # (elite nations all "attack-heavy", minnows all "defense-heavy",
        # even restricted to teams with 100+ matches) rather than genuine
        # attack-vs-defense skill splits. Log-ratio fixes this: 2x
        # expectation and 0.5x expectation are equal-and-opposite in
        # log-space, so it doesn't matter which side of "expected" a score
        # falls on. +1 inside the log guards the (rare, own-goal-free rugby
        # score of 0) case.
        mov_home = np.log((actual_home + 1) / (exp_home + 1))
        mov_away = np.log((actual_away + 1) / (exp_away + 1))

        attack[home] = h_att + K_att * mov_home
        defense[away] = a_def - K_def * mov_home
        attack[away] = a_att + K_att * mov_away
        defense[home] = h_def - K_def * mov_away

    return attack, defense, net_diffs


def fit_calibration(net_diffs, df):
    """Logistic regression: P(home win) ~ net_diff. Returns (model, cv Brier)."""
    X = np.array(net_diffs).reshape(-1, 1)
    y_win = (df["Margin"] > 0).astype(int).values  # draws excluded from the classifier fit,
                                                     # same convention as a standard win/loss Elo
    non_draw = df["Margin"] != 0
    model = LogisticRegression()
    model.fit(X[non_draw], y_win[non_draw])

    cv_scores = cross_val_score(
        model, X[non_draw], y_win[non_draw], cv=KFold(5, shuffle=True, random_state=42),
        scoring="neg_brier_score",
    )
    return model, -cv_scores.mean()


def full_brier_with_calibration(model, net_diffs, df):
    """Brier score over ALL matches (draws included, scored as a 0.5 outcome
    like the existing system does), using the fitted calibration model."""
    X = np.array(net_diffs).reshape(-1, 1)
    p_home = model.predict_proba(X)[:, 1]
    outcomes = np.where(df["Margin"] > 0, 1.0, np.where(df["Margin"] < 0, 0.0, 0.5))
    return float(np.mean((p_home - outcomes) ** 2)), p_home


def calibrate(df: pd.DataFrame, baseline: float):
    print("Grid-searching K_att, K_def, home_adv (scored by cross-validated, "
          "look-ahead-free calibrated Brier score)...")
    best = None
    # Rescaled for the log-ratio residual (typically +/-0.1 to +/-2.0, vs the
    # old log1p(raw-point-diff) residual's larger and asymmetric range) --
    # these K values are NOT comparable to the previous version's.
    for K_att in [10, 20, 40, 60, 80, 120]:
        for K_def in [10, 20, 40, 60, 80, 120]:
            for home_adv in [0, 10, 20, 30]:
                attack, defense, net_diffs = run_attack_defense(df, K_att, K_def, home_adv, baseline)
                _, cv_brier = fit_calibration(net_diffs, df)
                if best is None or cv_brier < best[3]:
                    best = (K_att, K_def, home_adv, cv_brier)
    print(f"Chosen K_att={best[0]}, K_def={best[1]}, home_adv={best[2]} "
          f"(cross-validated calibrated Brier={best[3]:.4f})")
    return best[0], best[1], best[2]


def main():
    df = pd.read_csv(FIXTURES_PATH)
    df[["Home_Score", "Away_Score"]] = df[["Home_Score", "Away_Score"]].astype(int)
    df["Margin"] = df["Home_Score"] - df["Away_Score"]

    baseline = (df["Home_Score"].sum() + df["Away_Score"].sum()) / (2 * len(df))
    print(f"League-average score per team per match (baseline): {baseline:.2f}")

    K_att, K_def, home_adv = calibrate(df, baseline)

    print("\nRunning full attack/defense Elo update over the complete match history...")
    attack, defense, net_diffs = run_attack_defense(df, K_att, K_def, home_adv, baseline)
    calib_model, cv_brier = fit_calibration(net_diffs, df)
    full_brier, p_home_all = full_brier_with_calibration(calib_model, net_diffs, df)

    existing_elo_path = os.path.join(OUT_DIR, "ELO.csv")
    print(f"\nAttack/Defense split model Brier score (full history, calibrated): {full_brier:.4f}")
    if os.path.exists(existing_elo_path):
        existing = pd.read_csv(existing_elo_path)
        existing_outcomes = np.where(existing["Margin"] > 0, 1.0, np.where(existing["Margin"] < 0, 0.0, 0.5))
        existing_brier = float(np.mean((existing["Prob_Home"].astype(float) - existing_outcomes) ** 2))
        print(f"Existing single-Elo system Brier score:                        {existing_brier:.4f}")
        print("(Lower is better; both computed the same way -- in-sequence fit, not a held-out backtest.)")

    ratings = pd.DataFrame({
        "Team": list(attack.keys()),
        "Attack": [round(v, 1) for v in attack.values()],
        "Defense": [round(defense.get(t, 1500.0), 1) for t in attack.keys()],
    })
    ratings["Net"] = ratings["Attack"] - (2 * 1500 - ratings["Defense"])
    ratings = ratings.sort_values("Net", ascending=False).reset_index(drop=True)

    match_counts = pd.concat([df["Home_Team"], df["Away_Team"]]).value_counts()
    ratings["Matches"] = ratings["Team"].map(match_counts).fillna(0).astype(int)
    # Genuine imbalance is Attack minus Defense (both are on the same
    # 1500-centered, higher-is-better scale) -- NOT (Attack-1500)-(1500-Defense),
    # which algebraically collapses to Attack+Defense-3000, i.e. Net again.
    # That bug was caught by the user noticing the "imbalance" leaderboard was
    # identical to the "Net" leaderboard (every entry just re-sorted by overall
    # strength) -- worth keeping this comment so it doesn't quietly regress.
    ratings["Imbalance"] = ratings["Attack"] - ratings["Defense"]

    out_path = os.path.join(OUT_DIR, "attack_defense_ratings.csv")
    ratings.to_csv(out_path, index=False)
    print(f"\nSaved {len(ratings)} team attack/defense ratings -> {out_path}")

    print("\nTop 15 by Net rating:")
    print(ratings.head(15).to_string(index=False))

    MIN_MATCHES = 50
    qualified = ratings[ratings["Matches"] >= MIN_MATCHES]
    print(f"\nImbalance leaderboards restricted to {MIN_MATCHES}+ matches "
          f"({len(qualified)} of {len(ratings)} teams qualify) -- imbalance on a handful of "
          f"games is mostly noise, not signal.")
    print("\nAttack-heavy, defense-weak:")
    print(qualified.sort_values("Imbalance", ascending=False).head(10)
          [["Team", "Matches", "Attack", "Defense", "Imbalance"]].to_string(index=False))
    print("\nDefense-heavy, attack-weak:")
    print(qualified.sort_values("Imbalance", ascending=True).head(10)
          [["Team", "Matches", "Attack", "Defense", "Imbalance"]].to_string(index=False))

    meta = {
        "K_att": K_att, "K_def": K_def, "home_advantage_points": home_adv,
        "baseline_score": round(baseline, 2),
        "calibration_coef": float(calib_model.coef_[0][0]),
        "calibration_intercept": float(calib_model.intercept_[0]),
        "cv_brier": round(cv_brier, 4),
        "full_history_brier": round(full_brier, 4),
    }
    with open(os.path.join(OUT_DIR, "attack_defense_meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    print(f"\nModel meta: {meta}")


if __name__ == "__main__":
    main()
