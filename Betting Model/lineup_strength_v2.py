"""Does lineup strength from Player Impact Model v2 improve match prediction beyond ELO? (no lookahead)

Design
  * Stat weights: SPM fit (same stats as v2) on matches BEFORE the cutoff only.
  * Player rating before each match: points-above-position-average per 80, accumulated over that player's
    matches on strictly earlier dates, shrunk toward 0 with K pseudo-minutes:  80 * sum(over) / (minutes + K).
  * Lineup strength: sum of the 15 starters' ratings + BENCH_W * sum of replacements' ratings.
  * Test: matches on/after the cutoff, joined to the betting model's pre-match ELO (features.csv).
    Elo-only vs Elo + lineup difference, logistic regression on home win, 5-fold CV within the test period,
    plus a paired bootstrap on the per-match log-loss difference. Also margin R^2 with/without lineup.

Run: python lineup_strength_v2.py      Outputs: data/output/lineup_strength_v2.csv, lineup_strength_v2_meta.json
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression, LogisticRegression, RidgeCV
from sklearn.model_selection import KFold, cross_val_predict

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
PROC = ROOT / "rugby_data" / "processed"
sys.path.insert(0, str(ROOT / "Player Impact Model" / "v2"))
from fit_spm_v2 import STATS, KICKING, POS  # noqa: E402

CUTOFF = "2026-01-01"
K = 400          # shrinkage, pseudo-minutes at position average
BENCH_W = 0.4
BENCH = {16: "Hooker", 17: "Prop", 18: "Prop", 19: "Lock", 20: "Back row", 21: "Scrum half", 22: "Fly half",
         23: "Wing"}


def pos_of(n):
    if n != n:
        return None
    n = int(n)
    return POS.get(n) if n <= 15 else BENCH.get(n)


def main():
    team = pd.read_csv(PROC / "wr_team_match_stats.csv", low_memory=False)
    play = pd.read_csv(PROC / "wr_player_match_stats.csv", low_memory=False)
    for df in (team, play):
        df["PenaltiesConceded"] = df.get("PenaltyConcededOwnHalf", 0).fillna(0) + df.get("PenaltyConcededOppHalf", 0).fillna(0)
    stats = [s for s in STATS if s in team.columns and s in play.columns]
    team[stats] = team[stats].fillna(0)
    play[stats] = play[stats].fillna(0)

    # ---- weights from pre-cutoff matches only
    home = team[team.is_home == 1].set_index("match_id")
    away = team[team.is_home == 0].set_index("match_id")
    ids = home.index.intersection(away.index)
    home, away = home.loc[ids], away.loc[ids]
    train = home.date < CUTOFF
    net = (home[stats] - away[stats]).astype(float)
    y = (home.points_for - home.points_against).astype(float)
    sd = net[train].std().replace(0, 1)
    comp = home.competition.str.replace(r"\s*\d{4}(-\d{2,4})?", "", regex=True).str.split(" \\| ").str[0]
    X = pd.concat([net / sd, pd.get_dummies(comp, prefix="c").astype(float)], axis=1)
    ok = train & y.notna()
    m = RidgeCV(alphas=np.logspace(-2, 4, 60), cv=5).fit(X[ok], y[ok])
    w = pd.Series(m.coef_[:len(stats)], index=stats) / sd
    core = [c for c in stats if c not in KICKING]
    print(f"weights fit on {int(ok.sum())} pre-{CUTOFF} matches")

    # ---- per player-match value above position average (baseline from training period)
    play["minutes"] = play["MinutesPlayedTotal"].fillna(0)
    play["pos"] = play.number.map(pos_of)
    play = play[play.pos.notna()].copy()
    play["impact"] = play[core].values @ w[core].values
    tr = play.date < CUTOFF
    base = (play[tr].groupby("pos").impact.sum() / play[tr].groupby("pos").minutes.sum() * 80)
    play["over"] = play.impact - play.pos.map(base) * play.minutes / 80
    # drop rows with no per-player detail (team-matches where player carries/tackles are missing)
    k = ["match_id", "team"]
    cov = play.groupby(k)[["Carries", "Tackles"]].sum().join(team.set_index(k)[["Carries", "Tackles"]], rsuffix="_t")
    good = set(cov[(cov.Carries >= 0.9 * cov.Carries_t) & (cov.Tackles >= 0.9 * cov.Tackles_t)].index)
    play["has_detail"] = [t in good for t in zip(play.match_id, play.team)]

    # ---- pre-match rating: cumulative over strictly earlier dates
    hist = play[play.has_detail].groupby(["player_id", "date"]).agg(o=("over", "sum"), mi=("minutes", "sum"))
    hist = hist.groupby(level=0).cumsum().groupby(level=0).shift(1).fillna(0).reset_index()
    hist["rating"] = 80 * hist.o / (hist.mi + K)
    play = play.merge(hist[["player_id", "date", "rating"]], on=["player_id", "date"], how="left")
    play["rating"] = play.rating.fillna(0)
    play["wgt"] = np.where(play.number <= 15, 1.0, BENCH_W)
    strength = (play.rating * play.wgt).groupby([play.match_id, play.team]).sum().rename("strength").reset_index()

    # ---- join to ELO features
    hs = home.reset_index()[["match_id", "date", "team", "competition"]].merge(strength, on=["match_id", "team"])
    as_ = away.reset_index()[["match_id", "team"]].merge(strength, on=["match_id", "team"])
    mt = hs.merge(as_, on="match_id", suffixes=("_h", "_a"))
    f = pd.read_csv(HERE / "data" / "output" / "features.csv")
    f["date"] = pd.to_datetime(f.Date).dt.strftime("%Y-%m-%d")
    mt = mt.merge(f, left_on=["date", "team_h", "team_a"], right_on=["date", "Home_Team", "Away_Team"])
    mt["lineup_diff"] = mt.strength_h - mt.strength_a
    mt["margin"] = mt.Home_Score - mt.Away_Score
    mt = mt[mt.result != "D"]
    test = mt[mt.date >= CUTOFF].reset_index(drop=True)
    test[["match_id", "date", "competition", "team_h", "team_a", "elo_diff", "home_prob_elo", "strength_h",
          "strength_a", "lineup_diff", "margin", "home_win"]].to_csv(HERE / "data" / "output" / "lineup_strength_v2.csv",
                                                                    index=False)

    # ---- evaluation on the test period
    yb = test.home_win.values
    cv = KFold(5, shuffle=True, random_state=7)

    def probs(cols):
        Xt = test[cols].values
        return cross_val_predict(LogisticRegression(C=1e6, max_iter=1000), Xt, yb, cv=cv, method="predict_proba")[:, 1]

    def ll(p):
        p = np.clip(p, 1e-6, 1 - 1e-6)
        return -(yb * np.log(p) + (1 - yb) * np.log(1 - p))

    res = {}
    for name, cols in (("elo", ["elo_diff"]), ("elo+lineup", ["elo_diff", "lineup_diff"]), ("lineup", ["lineup_diff"])):
        p = probs(cols)
        res[name] = dict(log_loss=float(ll(p).mean()), brier=float(((p - yb) ** 2).mean()),
                         accuracy=float(((p > 0.5) == yb).mean()), p=p)
    d = ll(res["elo"]["p"]) - ll(res["elo+lineup"]["p"])
    rng = np.random.default_rng(0)
    boots = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(2000)]
    lo, hi = np.percentile(boots, [2.5, 97.5])

    def r2(cols):
        pred = cross_val_predict(LinearRegression(), test[cols].values, test.margin.values, cv=cv)
        return float(1 - ((test.margin - pred) ** 2).sum() / ((test.margin - test.margin.mean()) ** 2).sum())

    lr = LogisticRegression(C=1e6, max_iter=1000).fit(test[["elo_diff", "lineup_diff"]].values, yb)
    meta = dict(cutoff=CUTOFF, n_test=int(len(test)), shrink_K=K, bench_weight=BENCH_W,
                corr_lineup_vs_elo=float(test.lineup_diff.corr(test.elo_diff)),
                margin_r2_elo=r2(["elo_diff"]), margin_r2_elo_lineup=r2(["elo_diff", "lineup_diff"]),
                logloss_gain_mean=float(d.mean()), logloss_gain_ci95=[float(lo), float(hi)],
                coef_elo=float(lr.coef_[0][0]), coef_lineup=float(lr.coef_[0][1]),
                **{f"{k}_{m_}": v[m_] for k, v in res.items() for m_ in ("log_loss", "brier", "accuracy")})
    json.dump(meta, open(HERE / "data" / "output" / "lineup_strength_v2_meta.json", "w"), indent=2)
    print(f"test matches (>= {CUTOFF}): {len(test)}; corr(lineup_diff, elo_diff) = {meta['corr_lineup_vs_elo']:.2f}")
    for name in res:
        r = res[name]
        print(f"  {name:11s} log loss {r['log_loss']:.4f}  Brier {r['brier']:.4f}  accuracy {r['accuracy']:.1%}")
    print(f"  log-loss gain from adding lineup: {d.mean():+.4f} (95% CI {lo:+.4f} to {hi:+.4f})")
    print(f"  margin R2: elo {meta['margin_r2_elo']:.3f} -> elo+lineup {meta['margin_r2_elo_lineup']:.3f}")


if __name__ == "__main__":
    main()
