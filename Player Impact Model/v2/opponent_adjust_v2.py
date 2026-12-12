"""Opponent- and competition-strength adjustment for Player Impact Model v2.

v2 rates what a player produced (points per 80 above position average) but not who he produced it against. Two
separate problems hide in that:

  1. Opponent within a competition: a carry against Leinster is not a carry against Zebre. ELOR (this repo's
     Elo system) has a pre-match rating for every team in the v2 feed, so each player-match gets the opponent's
     pre-match Elo, centred on the average opponent in that competition.
  2. The competition itself: ELOR starts every team at 1500 inside its own league, and Pro D2 never plays the NPC,
     so Elo cannot say Pro D2 is weaker than Test rugby. That gap is estimated from players who appear in more
     than one competition (club and Test, Pro D2 and Top 14, Super Rugby and NPC): the same player's production
     in each context, a two-way fixed-effects model.

Model, one row per player-match, weighted by minutes:

    per80 = player_p + comp_c + b_opp * opp_elo_rel/100 + b_own * own_elo_rel/100 + b_home * home + e

Tests (all international competitions pooled; Elo already ranks Spain against South Africa) are the reference
competition, so comp_c reads "points per 80 easier than Test rugby". The adjusted rating removes comp_c and the
opponent term (not the own-team term: a player's own team is partly the player) and re-centres on position
average, so 0 is an average player at his position facing an average Test opponent.

Validation (leave-players-out): predict each mover's per-80 in Tests from his club matches only, with
competition effects estimated without him. Raw club rating vs adjusted club rating, by MAE and bias.

Inputs:  v2/output/player_match_v2.csv (from fit_spm_v2.py), ELOR/data/output/ELO.csv
Outputs: v2/output/player_ratings_v2_adjusted.csv, competition_effects.csv, opponent_adjust_meta.json
Run: python opponent_adjust_v2.py
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd



HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OUT = HERE / "output"
ELO = ROOT / "ELOR" / "data" / "output" / "ELO.csv"
MIN_MINUTES = 400
N_BOOT = 200
SEED = 7
TEST_COMPS = {"Men's Rugby World Cup", "Men's Internationals", "Autumn Nations Series", "Nations Championship",
              "World Rugby Nations Cup", "Six Nations", "Pacific Nations Cup", "The Rugby Championship", "Tour",
              "Men's Rugby World Cup Qualifying", "Bledisloe Cup"}


def comp_group(c):
    c = pd.Series(c).str.replace(r"\s*\d{4}(-\d{2,4})?", "", regex=True).str.split(" \\| ").str[0].str.strip()
    return c.where(~(c.isin(TEST_COMPS) | c.str.contains("Greatest Rivalry")), "Tests").values


def pre_match_elo(df):
    """Each team's ELOR rating going into the match: last update at least 2 days before kickoff (feeds can
    disagree on the date by a day across time zones, and nobody plays twice in 48 hours)."""
    e = pd.read_csv(ELO)
    e["d"] = pd.to_datetime(e.Date, format="mixed")
    long = pd.concat([e[["d", "Home_Team", "Home_Rating_Updated"]].set_axis(["d", "team", "elo"], axis=1),
                      e[["d", "Away_Team", "Away_Rating_Updated"]].set_axis(["d", "team", "elo"], axis=1)])
    long["team"] = long.team.str.strip()
    long = long.sort_values("d")
    df = df.copy()
    df["d"] = pd.to_datetime(df.date).dt.tz_localize(None).dt.normalize() - pd.Timedelta(days=2)
    order = df.index
    out = {}
    for side in ("team", "opponent"):
        q = df[["d", side]].rename(columns={side: "team"}).assign(team=lambda x: x.team.str.strip()).reset_index()
        m = pd.merge_asof(q.sort_values("d"), long, on="d", by="team", direction="backward")
        out[side] = m.set_index("index").elo.reindex(order)
    return out["team"].values, out["opponent"].values


def fit(df, players, comps):
    """Weighted least squares with player fixed effects absorbed exactly (Frisch-Waugh: demean every regressor
    within player, minute-weighted), then a small dense solve for comp dummies (Tests dropped) + opp, own, home."""
    w = df.minutes.values.astype(float)
    Z = np.column_stack([(df.comp.values == c).astype(float) for c in comps]
                        + [df.opp_rel.values, df.own_rel.values, df.home.values])
    y = df.per80.values.astype(float)
    g = pd.Categorical(df.pid, categories=players).codes
    wsum = np.bincount(g, weights=w, minlength=len(players))
    wsum[wsum == 0] = 1
    def demean(v):
        return v - (np.bincount(g, weights=w * v, minlength=len(players)) / wsum)[g]
    Zd = np.column_stack([demean(Z[:, j]) for j in range(Z.shape[1])])
    yd = demean(y)
    A = Zd.T @ (Zd * w[:, None])
    beta = np.linalg.lstsq(A, Zd.T @ (w * yd), rcond=None)[0]
    pfe = np.bincount(g, weights=w * (y - Z @ beta), minlength=len(players)) / wsum
    k = len(comps)
    return (pd.Series(pfe, index=players), pd.Series(beta[:k], index=comps),
            dict(zip(["b_opp", "b_own", "b_home"], beta[k:])))


def main():
    pm = pd.read_csv(OUT / "player_match_v2.csv")
    pm["comp"] = comp_group(pm.competition)
    own, opp = pre_match_elo(pm)
    pm["own_elo"], pm["opp_elo"] = own, opp
    miss = pm.opp_elo.isna() | pm.own_elo.isna()
    print(f"{len(pm)} player-matches; pre-match Elo found for {1 - miss.mean():.1%}")
    pm = pm[~miss & (pm.minutes > 0)].copy()
    # centre on the average team-match in the competition (ELOR pools are separate, so only relative Elo means
    # anything inside a league)
    tm = pm.drop_duplicates(["match_id", "team"])
    pm["opp_rel"] = (pm.opp_elo - pm.comp.map(tm.groupby("comp").opp_elo.mean())) / 100
    pm["own_rel"] = (pm.own_elo - pm.comp.map(tm.groupby("comp").own_elo.mean())) / 100
    pm["home"] = pm.is_home.astype(float) - 0.5
    pm["per80"] = pm.over / pm.minutes * 80
    pm["pid"] = pm.player_id

    # movers: who connects the competitions
    pc = pm.groupby(["pid", "comp"]).minutes.sum().unstack(fill_value=0)
    movers = (pc >= 160).sum(axis=1) >= 2
    print(f"players with 160+ minutes in 2+ competitions: {movers.sum()}")
    link = {c: int(((pc[c] >= 160) & movers).sum()) for c in pc.columns}

    players = np.array(sorted(pm.pid.unique()))
    comps = np.array(sorted(c for c in pm.comp.unique() if c != "Tests"))
    pfe, cfe, b = fit(pm, players, comps)
    print(f"opponent: {b['b_opp']:+.3f} pts/80 per 100 Elo; own team: {b['b_own']:+.3f}; home: {b['b_home']:+.3f}")

    # cluster bootstrap by player for the competition effects and opponent slope
    rng = np.random.default_rng(SEED)
    groups = {p: g.index.values for p, g in pm.groupby("pid")}
    boot_c, boot_o = [], []
    for i in range(N_BOOT):
        pick = rng.choice(players, size=len(players), replace=True)
        idx = np.concatenate([groups[p] for p in pick])
        tag = np.concatenate([np.full(len(groups[p]), j) for j, p in enumerate(pick)])
        bd = pm.loc[idx].assign(pid=tag)
        _, c_, b_ = fit(bd, np.arange(len(pick)), comps)
        boot_c.append(c_.reindex(comps).values)
        boot_o.append(b_["b_opp"])
    boot_c, boot_o = np.array(boot_c), np.array(boot_o)
    ce = pd.DataFrame({"effect_per80": cfe, "ci_low": np.nanpercentile(boot_c, 2.5, axis=0),
                       "ci_high": np.nanpercentile(boot_c, 97.5, axis=0),
                       "player_matches": pm.groupby("comp").size().reindex(comps),
                       "linking_players": pd.Series(link).reindex(comps)})
    ce.loc["Tests"] = [0.0, 0.0, 0.0, int((pm.comp == "Tests").sum()), link.get("Tests", 0)]
    ce = ce.sort_values("effect_per80", ascending=False)
    ce.round(3).to_csv(OUT / "competition_effects.csv", index_label="competition")
    opp_ci = np.percentile(boot_o, [2.5, 97.5])
    print("\nCompetition effect, points per 80 easier than Tests (95% CI), linking players:")
    print(ce.round(2).to_string())
    print(f"opponent slope 95% CI {opp_ci.round(3)}")

    # ---- adjusted per-match production
    pm["adj_over"] = pm.over - (pm.comp.map(cfe).fillna(0) + b["b_opp"] * pm.opp_rel) * pm.minutes / 80
    pm["elo_only_over"] = pm.over - b["b_opp"] * pm.opp_rel * pm.minutes / 80
    base = pm.groupby("pos_match").adj_over.sum() / pm.groupby("pos_match").minutes.sum() * 80
    pm["adj_over"] -= pm.pos_match.map(base) * pm.minutes / 80

    ratings = pd.read_csv(OUT / "player_ratings_v2.csv", index_col="player_id")
    agg = pm.groupby("pid").agg(adj=("adj_over", "sum"), elo_only=("elo_only_over", "sum"), mins=("minutes", "sum"),
                                avg_opp_rel=("opp_rel", "mean"))
    agg["main_comp"] = pc.idxmax(axis=1)
    r = ratings.join(agg, how="inner")
    r["adj_per80"] = r.adj / r.mins * 80
    r["elo_only_per80"] = r.elo_only / r.mins * 80
    r["adj_z_in_position"] = r.adj_per80 / r.groupby("position").adj_per80.transform("std")

    # ---- empirical-Bayes shrinkage: 547 minutes and 2,825 minutes are not the same amount of evidence.
    # Match-level noise s2 (per-80 variance of one 80-minute match around the player's own mean), so a rating
    # built on M minutes has noise variance s2 * 80 / M. True-talent variance tau2 per position = observed
    # variance minus average noise. Shrunk = mean + (x - mean) * tau2 / (tau2 + noise).
    pm["adj_m80"] = pm.adj_over / pm.minutes * 80
    theta = (agg.adj / agg.mins * 80)
    dev = pm.minutes / 80 * (pm.adj_m80 - pm.pid.map(theta)) ** 2
    n_p = pm.groupby("pid").size()
    s2 = float(dev.sum() / (n_p - 1).clip(lower=0).sum())
    noise = s2 * 80 / r.minutes
    mu_pos = r.groupby("position").adj_per80.mean()
    tau2 = (r.groupby("position").adj_per80.var() - noise.groupby(r.position).mean()).clip(lower=1e-3)

    def shrink(x, mins, pos):
        nz = s2 * 80 / mins
        t = pos.map(tau2)
        return pos.map(mu_pos) + (x - pos.map(mu_pos)) * t / (t + nz)

    r["final_per80"] = shrink(r.adj_per80, r.minutes, r.position)
    r["shrink_weight"] = r.position.map(tau2) / (r.position.map(tau2) + noise)
    r["minutes_for_half_weight"] = (s2 * 80 / r.position.map(tau2)).round(0)
    r["rank_raw"] = r.groupby("position").over_per80.rank(ascending=False).astype(int)
    r["rank_adj"] = r.groupby("position").adj_per80.rank(ascending=False).astype(int)
    r["rank_final"] = r.groupby("position").final_per80.rank(ascending=False).astype(int)
    r = r.sort_values("final_per80", ascending=False)
    cols = ["player", "team", "position", "main_comp", "matches", "minutes", "over_per80", "elo_only_per80",
            "adj_per80", "final_per80", "shrink_weight", "adj_z_in_position", "rank_raw", "rank_adj", "rank_final",
            "avg_opp_rel"]
    r[cols].round(3).to_csv(OUT / "player_ratings_v2_adjusted.csv")
    print(f"\nshrinkage: match noise s2 {s2:.2f}; minutes at which a rating is half signal, by position: "
          + ", ".join(f"{p} {s2 * 80 / t:.0f}" for p, t in tau2.items()))

    # ---- split-half reliability: raw vs Elo-only (the competition shift is a constant per player, so it would
    # inflate a split-half test for free; only the match-varying opponent term is tested this way)
    pm = pm.sort_values(["pid", "date"])
    pm["half"] = pm.groupby("pid").cumcount() % 2
    def split(col):
        h = pm.groupby(["pid", "half"]).agg(o=(col, "sum"), m=("minutes", "sum"))
        h = h[h.m >= MIN_MINUTES / 2]
        v = (h.o / h.m * 80).unstack().dropna()
        v = v[v.index.isin(r.index)]
        return float(v[0].corr(v[1])), len(v)
    sh_raw, n_sh = split("over")
    sh_elo, _ = split("elo_only_over")
    print(f"\nsplit-half r: raw {sh_raw:.3f}, opponent-adjusted {sh_elo:.3f} (n={n_sh})")

    # shrinkage test: does a shrunk odd-match rating predict the even-match rating better than the unshrunk one?
    h = pm[pm.pid.isin(r.index)].groupby(["pid", "half"]).agg(o=("adj_over", "sum"), m=("minutes", "sum")).unstack()
    h = h.dropna()
    h = h[(h[("m", 0)] >= 80) & (h[("m", 1)] >= 80)]
    xa, xb = h[("o", 0)] / h[("m", 0)] * 80, h[("o", 1)] / h[("m", 1)] * 80
    pos_h = r.position.reindex(h.index)
    sa = shrink(xa, h[("m", 0)], pos_h)
    wb = h[("m", 1)]
    shrink_val = dict(n_players=int(len(h)),
                      rmse_unshrunk=float(np.sqrt(np.average((xa - xb) ** 2, weights=wb))),
                      rmse_shrunk=float(np.sqrt(np.average((sa - xb) ** 2, weights=wb))))
    # where it matters: the top 20 per position on the unshrunk odd-match rating
    top = xa.groupby(pos_h).rank(ascending=False) <= 20
    shrink_val.update(top_n=int(top.sum()), top_mean_odd=float(xa[top].mean()), top_mean_odd_shrunk=float(sa[top].mean()),
                      top_mean_even=float(xb[top].mean()))
    print("shrinkage test (odd matches -> even matches):", {k: round(x, 3) for k, x in shrink_val.items()})

    # ---- leave-players-out test: club rating -> Test production
    test_m = pc.index[(pc["Tests"] >= 160) & ((pc.drop(columns="Tests") >= 160).sum(axis=1) >= 1)]
    folds = np.array_split(rng.permutation(test_m), 5)
    rows = []
    for f in folds:
        train = pm[~pm.pid.isin(f)]
        _, c_f, b_f = fit(train, np.array(sorted(train.pid.unique())), comps)
        hold = pm[pm.pid.isin(f)]
        club, tst = hold[hold.comp != "Tests"], hold[hold.comp == "Tests"]
        club_adj = club.over - (club.comp.map(c_f).fillna(0) + b_f["b_opp"] * club.opp_rel) * club.minutes / 80
        tst_adj_target = tst.over                      # target: what he actually produced in Tests (raw)
        g = pd.DataFrame({
            "club_raw": club.groupby("pid").over.sum() / club.groupby("pid").minutes.sum() * 80,
            "club_adj": club_adj.groupby(club.pid).sum() / club.groupby("pid").minutes.sum() * 80
                        + (b_f["b_opp"] * tst.groupby("pid").opp_rel.mean()).reindex(club.pid.unique()).fillna(0),
            "test": tst_adj_target.groupby(tst.pid).sum() / tst.groupby("pid").minutes.sum() * 80,
            "w": tst.groupby("pid").minutes.sum()}).dropna()
        rows.append(g)
    v = pd.concat(rows)
    wm = lambda x: float(np.average(x, weights=v.w))
    val = dict(n_players=int(len(v)),
               mae_raw=wm((v.club_raw - v.test).abs()), mae_adj=wm((v.club_adj - v.test).abs()),
               bias_raw=wm(v.club_raw - v.test), bias_adj=wm(v.club_adj - v.test),
               r_raw=float(v.club_raw.corr(v.test)), r_adj=float(v.club_adj.corr(v.test)))
    print("\nleave-players-out, club rating predicting Test production (minute-weighted):")
    print({k: round(x, 3) for k, x in val.items()})

    # rank agreement raw vs adjusted
    rank_r = float(r.over_per80.rank().corr(r.adj_per80.rank()))
    meta = dict(n_player_matches=int(len(pm)), n_players_rated=int(len(r)), n_movers=int(movers.sum()),
                b_opp_per100elo=float(b["b_opp"]), b_opp_ci=[float(x) for x in opp_ci], b_own_per100elo=float(b["b_own"]),
                b_home=float(b["b_home"]), split_half_raw=sh_raw, split_half_opp_adj=sh_elo,
                spearman_raw_vs_adj=rank_r, validation=val, n_boot=N_BOOT, match_noise_s2=s2,
                tau2_by_position=tau2.to_dict(), shrinkage_validation=shrink_val,
                spearman_raw_vs_final=float(r.over_per80.rank().corr(r.final_per80.rank())),
                note="Competition effects identified only through players in 2+ competitions; Tests = 0.")
    json.dump(meta, open(OUT / "opponent_adjust_meta.json", "w"), indent=2)
    print(f"Spearman raw vs adjusted (all rated): {rank_r:.3f}")

    print("\nTop 3 per position, final (raw rank in brackets):")
    for p_, d in r.groupby("position"):
        print(f"  {p_:11s}", ", ".join(f"{x.player} [{x.main_comp}, {x.minutes:.0f}m] {x.final_per80:+.1f} (was #{x.rank_raw})"
                                         for x in d.head(3).itertuples()))


if __name__ == "__main__":
    main()
