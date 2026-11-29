"""Rugby game print: every possession of a match, and how it ended.

Usage:
    python build_print.py <match_id> [--title "..."] [--tagline "..." (default: final score and venue)]
                          [--colors "#E9E9E6,#FFB81C"] [--out NAME]

One row per possession, top to bottom in match order. The home team always attacks to the right,
the away team to the left. Each bar runs from where the team won the ball to the furthest point it
reached. A single symbol after the bar says how the possession ended:

    try (+ conversion posts after it: team colour if converted, grey if missed)
    goal / missed goal (posts; dotted line from the kick spot)
    kicked away, penalty conceded, knock-on / handling error, turned over

Nothing is inferred. A penalty or a knock-on is shown only where the source records it: the World
Rugby event feed, or a hand log made from the match video (see video_to_timeline.py).

<match_id> is a World Rugby match id with positional play-by-play, or a cache id written by
video_to_timeline.py. Writes ./output/<out>.pdf, .png and .html (hover a row for details).
"""
import argparse
import datetime as dt
import html
import io
import json
import urllib.request
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon

API = "https://api.wr-rims-prod.pulselive.com/rugby/v3/match/{id}/{ep}"
HERE = Path(__file__).resolve().parent
CACHE = HERE / "cache"
OUT = HERE / "output"

BG = "#F3E8D4"      # warm off-white paper
INK = "#1E2228"
MUTED = "#6B6F76"
GRID = "#1E2228"
FONT = "Bahnschrift"
TEAM_COLORS = {   # kit colours that hold 3:1 contrast on the paper background (check pairs with the validator)
    "England": "#C8102E", "South Africa": "#007A4D", "New Zealand": "#1E2228",
    "Australia": "#B8860B", "France": "#2456B8", "Ireland": "#00704A",
    "Wales": "#C8102E", "Scotland": "#1F3A93", "Argentina": "#3A7CA5",
    "Italy": "#2456B8", "Japan": "#C8102E", "Fiji": "#1E2228",
}
SCORES = {"Try": 5, "Penalty Try": 7, "Penalty": 3, "Drop goal": 3}
KICKS_AT_GOAL = ("Penalty", "Missed Penalty", "Drop goal")
IGNORE = ("Replacement", "Change Match Status", "Yellow Card", "Red Card", "Conversion",
          "Missed Conversion")
ERROR_WORDS = ("knock on", "forward pass", "bad pass", "handling")
MAX_SPEED = 10.0  # m/s between consecutive ground events; faster = mis-recorded coordinate
END_LABELS = {"try": "try", "goal": "goal", "miss": "missed kick at goal", "kick": "kicked away",
              "pen": "penalty conceded", "error": "knock-on / handling error", "turnover": "turned over",
              "half": "half ended"}
START_LABELS = {"lineout": "lineout", "scrum": "scrum", "restart": "restart", "kick": "kick received",
                "turnover": "turnover won", "penalty": "penalty", None: "not recorded"}


# ================================================================ data
def fetch(match_id, ep):
    f = CACHE / str(match_id) / f"{ep}.json"
    if f.exists():
        return json.loads(f.read_text(encoding="utf-8"))
    req = urllib.request.Request(API.format(id=match_id, ep=ep), headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=30) as r:
        js = json.load(r)
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text(json.dumps(js), encoding="utf-8")
    return js


def has(e, word):
    return any(word.lower() in s.lower() for s in e.get("info") or [])


def pos(e):
    p = e.get("position") or {}
    x, y = p.get("x"), p.get("y")
    if x == 0 and (y or 0) == 0:          # placeholder for "no position"
        x = y = None
    return x, y, p.get("ex"), p.get("ey")


def attack_dirs(tl):
    """+1 if a team attacks toward x=100 in a half, -1 toward x=0 (from kick vectors and try spots)."""
    votes = {}
    for e in tl:
        t, ph = e["teamIndex"], e["phase"]
        if t not in (0, 1):
            continue
        x, _, ex, _ = pos(e)
        v = 0
        if ex is not None and x is not None and e["typeLabel"] in ("Kick",) + KICKS_AT_GOAL:
            v = 1 if ex > x else -1
        elif e["typeLabel"] == "Try" and x is not None:
            v = 1 if x > 50 else -1
        if v:
            votes[(ph, t)] = votes.get((ph, t), 0) + v
            votes[(ph, 1 - t)] = votes.get((ph, 1 - t), 0) - v
    return {k: (1 if v >= 0 else -1) for k, v in votes.items()}


def owner(e):
    """Team in possession implied by an event (turnover-type events are logged against the loser)."""
    t, lab = e["teamIndex"], e["typeLabel"]
    if lab == "Ruck":
        return 1 - t if has(e, "lost") else t
    if lab == "Lineout throw":
        return 1 - t if has(e, "Lost Outright") else t
    if lab == "Restart":
        return t if has(e, "Own Player") else 1 - t
    if lab in ("Turnover", "Tackle"):
        return 1 - t
    return t


def possessions(tl):
    out, cur = [], None
    for e in tl:
        if e["typeLabel"].startswith(IGNORE) or e["teamIndex"] not in (0, 1):
            continue
        o = owner(e)
        if cur is None or o != cur["team"] or e["phase"] != cur["phase"]:
            cur = {"team": o, "phase": e["phase"], "ev": [], "prev": out[-1] if out else None}
            out.append(cur)
        cur["ev"].append(e)
        if e["typeLabel"] in SCORES or e["typeLabel"].startswith("Missed"):
            cur = None                     # a score or kick at goal always ends the possession
    for k, p in enumerate(out):
        p["next"] = out[k + 1] if k + 1 < len(out) else None
    return out


def opens_with_penalty(p):
    """True when a possession starts with a recorded penalty (awarded, or kicked at goal)."""
    return any(e["typeLabel"] in ("Penalty awarded",) + KICKS_AT_GOAL for e in p["ev"][:2])


def how_started(p):
    first, prev = p["ev"][0], p["prev"]
    lab = first["typeLabel"]
    if lab == "Lineout throw":
        return "lineout"
    if lab == "Scrum":
        return "scrum"
    if lab == "Restart":
        return "restart"
    if opens_with_penalty(p):
        return "penalty"
    if prev and prev["phase"] == p["phase"] and prev["ev"][-1]["typeLabel"] == "Kick":
        return "kick"
    if lab == "Turnover" or (lab == "Ruck" and has(first, "lost")):
        return "turnover"
    return None


def how_ended(p):
    last, nxt = p["ev"][-1], p["next"]
    lab = last["typeLabel"]
    if lab in ("Try", "Penalty Try"):
        return "try"
    if lab in ("Penalty", "Drop goal"):
        return "goal"
    if lab.startswith("Missed"):
        return "miss"
    if lab == "Kick":
        return "kick"
    if nxt is None or nxt["phase"] != p["phase"]:
        return "half"
    if opens_with_penalty(nxt):
        return "pen"
    if any(has(nxt["ev"][0], w) for w in ERROR_WORDS):
        return "error"
    return "turnover"


def build_rows(tl, names):
    dirs = attack_dirs(tl)
    rows, score = [], [0, 0]
    for p in possessions(tl):
        s, ph = p["team"], p["phase"]
        d = dirs.get((ph, s), 1 if s == 0 else -1)
        nx = lambda x, d=d: x if d == 1 else 100 - x      # metres from own try line
        pts = []                                          # (dist, label, secs, y)
        if how_started(p) == "kick":                      # possession starts where the kick landed
            _, _, ex, ey = pos(p["prev"]["ev"][-1])
            if ex is not None:
                pts.append((nx(ex), "recv", p["prev"]["ev"][-1]["time"]["secs"], ey or 50))
        for e in p["ev"]:
            x, y, ex, ey = pos(e)
            if e["typeLabel"] == "Restart" and e["teamIndex"] != s:   # opponent's kick-off: start where it landed
                if ex is not None:
                    pts.append((nx(ex), "recv", e["time"]["secs"], ey or 50))
                continue
            if x is not None:
                pts.append((nx(x), e["typeLabel"], e["time"]["secs"], y if y is not None else 50))
        kept = []
        for q in pts:                                     # drop physically impossible jumps
            if kept and kept[-1][1] not in ("Kick", "recv") and q[1] != "recv" and q[1] not in SCORES:
                a = kept[-1]
                dist = ((q[0] - a[0]) ** 2 + (0.7 * (q[3] - a[3])) ** 2) ** 0.5
                if dist / max(q[2] - a[2], 1) > MAX_SPEED:
                    continue
            kept.append(q)
        if not kept:
            continue
        reach = [q[0] for q in kept if q[1] != "Kick"]    # where they carried it (kicks at goal: the spot)
        start_d = kept[0][0]
        end = how_ended(p)
        far = 100 if end == "try" else max(reach + [start_d])
        ended = 100 if end == "try" else kept[-1][0]          # where the possession actually finished
        last = p["ev"][-1]
        label, conv = None, None
        if last["typeLabel"] in SCORES:
            add = SCORES[last["typeLabel"]]
            if last["typeLabel"] == "Try":
                i = tl.index(last)
                for f in tl[i + 1:i + 8]:
                    if f["teamIndex"] == s and f["typeLabel"] in ("Conversion", "Missed Conversion"):
                        conv = f["typeLabel"] == "Conversion"
                        add += 2 if conv else 0
                        cname = names.get(f.get("playerId"), "")
                        break
            score[s] += add
            kind = {"Try": "Try", "Penalty Try": "Penalty try", "Penalty": "Penalty goal",
                    "Drop goal": "Drop goal"}[last["typeLabel"]]
            label = f"{kind}: {names.get(last.get('playerId'), '')}"
            if conv is not None:
                label += f", converted by {cname}" if conv else ", conversion missed"
        rows.append(dict(team=s, phase=ph, start=how_started(p), end=end, a=start_d, b=max(far, start_d + 1.5), ended=max(ended, start_d),
                         label=label, conv=conv, score=tuple(score), secs=p["ev"][0]["time"]["secs"],
                         kick_spot=nx(pos(last)[0]) if end in ("goal", "miss") and pos(last)[0] is not None else None))
    return rows, tuple(score)


def tint(hex_c, k=0.38):
    """Team colour mixed toward the paper colour: a pale version that still reads as the team."""
    a = [int(hex_c[i:i + 2], 16) for i in (1, 3, 5)]
    b = [int(BG[i:i + 2], 16) for i in (1, 3, 5)]
    return "#" + "".join(f"{round(x * k + y * (1 - k)):02X}" for x, y in zip(a, b))


# ================================================================ glyphs
def posts(ax, x, y, c, h, lw=2.2, z=6, gid=None):
    w = h * 0.42
    for xs, ys in (([x - w, x - w], [y - h * 0.35, y + h]), ([x + w, x + w], [y - h * 0.35, y + h]),
                   ([x - w, x + w], [y + h * 0.1, y + h * 0.1])):
        ln, = ax.plot(xs, ys, color=c, lw=lw, zorder=z, solid_capstyle="butt")
        ln.set_gid(gid)


def flag(ax, x, y, c, h, z=7, gid=None):
    ln, = ax.plot([x, x], [y, y + h], color=c, lw=1.6, zorder=z, solid_capstyle="butt")
    ln.set_gid(gid)
    pg = Polygon([(x, y + h), (x + h * 0.55, y + h * 0.8), (x, y + h * 0.6)], closed=True, color=c, lw=0,
                 zorder=z)
    pg.set_gid(gid)
    ax.add_patch(pg)


def end_glyph(ax, reason, x, y, c, opp_c, rm, ms, facing, gid=None):
    """The symbol that sits on its own after the bar."""
    arts = []
    if reason == "try":
        arts.append(ax.scatter(x, y, s=ms * 2.4, color=c, edgecolors=BG, linewidths=1.5, zorder=8))
        arts.append(ax.scatter(x, y, s=ms * 0.45, color=BG, zorder=9))
    elif reason in ("goal", "miss"):
        posts(ax, x, y, c if reason == "goal" else MUTED, rm * 0.62, lw=2.2 if reason == "goal" else 1.6, gid=gid)
    elif reason == "kick":
        arts.append(ax.scatter(x + 0.12 * facing, y, s=ms * 0.95, marker=">" if facing == 1 else "<",
                               color=c, zorder=6, linewidths=0))
    elif reason == "pen":
        flag(ax, x + 0.04 * facing, y - rm * 0.4, opp_c, rm * 0.85, gid=gid)
    elif reason == "error":
        h, xx = rm * 0.3, x + 0.13 * facing
        arts += ax.plot([xx - h, xx + h], [y - h, y + h], color=c, lw=2.4, zorder=6, solid_capstyle="round")
        arts += ax.plot([xx - h, xx + h], [y + h, y - h], color=c, lw=2.4, zorder=6, solid_capstyle="round")
    elif reason == "turnover":
        arts.append(ax.scatter(x + 0.13 * facing, y, s=ms * 0.9, marker="D", facecolor=opp_c, edgecolor=BG,
                               linewidths=1.2, zorder=6))
    elif reason == "half":
        arts += ax.plot([x + 0.06 * facing] * 2, [y - rm * 0.25, y + rm * 0.25], color=MUTED, lw=2, zorder=6)
    for a in arts:
        a.set_gid(gid)


# ================================================================ build
def build(match_id, title=None, tagline=None, colors=None, out=None):
    tlj, summ = fetch(match_id, "timeline"), fetch(match_id, "summary")
    m, tl = tlj["match"], tlj["timeline"]
    video = any("video_secs" in e for e in tl)
    if sum(1 for e in tl if pos(e)[0] is not None and e["typeLabel"] == "Ruck") < 20:
        raise SystemExit("This match has no positional play-by-play in the World Rugby API; "
                         "log it from video first (video_to_timeline.py).")
    teams = [t["name"] for t in m["teams"]]
    abbr = [t.get("abbreviation") or t["name"][:3].upper() for t in m["teams"]]
    cols = colors or [TEAM_COLORS.get(n, c) for n, c in zip(teams, ("#C8102E", "#2456B8"))]
    names = {}
    for t in summ.get("teams", []):
        for e in (t.get("teamList") or {}).get("list") or []:
            p = e["player"]
            names[p["id"]] = p["name"]["last"]["known"] or p["name"]["last"]["official"]
    rows, score = build_rows(tl, names)
    final = tuple(m.get("scores") or score)

    W, H = 18, 24
    plt.rcParams["svg.fonttype"] = "path"
    fig = plt.figure(figsize=(W, H), facecolor=BG)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W); ax.set_ylim(0, H); ax.axis("off")
    T = dict(family=FONT, color=INK)

    # header
    date = m["time"]["label"]
    venue = m.get("venue") or {}
    comp = title or (m.get("events") or [{}])[0].get("label", "")
    dstr = dt.date.fromisoformat(date).strftime("%d %B %Y").lstrip("0").upper()
    city = (venue.get("city") or "").split(",")[-1].strip()
    place = f"{city}, {venue.get('country', '')}".upper().strip(", ")
    ax.text(1.6, 22.7, dstr, fontsize=15, weight="bold", ha="left", **T)
    ax.text(W / 2, 22.7, comp.upper(), fontsize=15, weight="bold", ha="center", **T)
    ax.text(W - 1.6, 22.7, place, fontsize=15, weight="bold", ha="right", **T)
    for k, (sx, nxp, ha) in enumerate(((W / 2 - 0.35, W / 2 - 3.1, "right"), (W / 2 + 0.35, W / 2 + 3.1, "left"))):
        ax.text(sx, 20.95, str(final[k]), fontsize=100, weight="bold", ha=ha, va="baseline", family=FONT,
                color=cols[k])
        ax.text(nxp, 20.95, abbr[k], fontsize=60, weight="bold", ha=ha, va="baseline", family=FONT, color=cols[k])

    # pitch
    L, R = 2.2, W - 2.2
    top, bot = 19.6, 4.9
    X0, X1 = L + 0.45, R - 0.45                 # try lines (0.45" of in-goal either side)

    def X(dist, team):
        dist = min(max(dist, 0), 100)
        return X0 + (X1 - X0) * (dist / 100.0 if team == 0 else 1 - dist / 100.0)

    for dd in (0, 22, 40, 50, 60, 78, 100):
        xx = X0 + (X1 - X0) * dd / 100
        ax.plot([xx, xx], [bot, top], color=GRID, lw=1.4 if dd in (0, 100, 50) else 0.8,
                alpha=0.5 if dd in (0, 100) else 0.2, ls=(0, (2, 3)) if dd in (40, 60) else "-", zorder=1)
        lab = {0: "", 100: "", 22: "22", 78: "22", 40: "10", 60: "10", 50: "50"}[dd]
        for yy, va in ((top + 0.12, "bottom"), (bot - 0.12, "top")):
            ax.text(xx, yy, lab, fontsize=10, ha="center", va=va, color=MUTED, family=FONT)
    for xx in (L, R):
        ax.plot([xx, xx], [bot, top], color=GRID, lw=0.8, alpha=0.18, zorder=1)

    # rows
    n = len(rows)
    gap = 0.4 if any(r["phase"] != rows[0]["phase"] for r in rows) else 0
    rh = (top - bot - gap - 0.2) / n
    rm = min(rh, 0.62)                          # symbol scale
    bar_lw = max(5.0, min(16.0, rm * 72 * 0.5))
    ms = (rm * 72 * 0.78) ** 2                 # symbols fill most of the row height
    y, tips, prev_phase = top - 0.1, [], rows[0]["phase"]
    for k, r in enumerate(rows):
        if r["phase"] != prev_phase:
            yh = y - gap / 2
            ax.plot([L, R], [yh, yh], color=GRID, lw=0.8, alpha=0.35, zorder=1)
            ht = rows[k - 1]["score"]
            ax.text(W / 2, yh, f" HT {ht[0]}–{ht[1]} ", fontsize=9.5, ha="center", va="center", color=MUTED,
                    family=FONT, bbox=dict(boxstyle="square,pad=0.15", fc=BG, ec="none"), zorder=2)
            y -= gap
            prev_phase = r["phase"]
        yc, y = y - rh / 2, y - rh
        t, c, gid, fc = r["team"], cols[r["team"]], f"pos{k}", (1 if r["team"] == 0 else -1)
        e = r["end"]
        xa, xb = X(r["a"], t), X(r["ended"] if e not in ("goal", "miss") else min(r["b"], r["kick_spot"] or r["b"]), t)
        fold = e == "kick" and r["b"] - r["a"] < 10 and not r["label"]
        if fold:                                   # kick caught and kicked straight back: a quiet tick
            x0 = X(r["a"], t)
            x1 = x0 + max(X(r["ended"], t) - x0, 0.22 * fc, key=lambda v: v * fc)
            ln, = ax.plot([x0, x1], [yc, yc], color=c, lw=1.6, solid_capstyle="round", zorder=4)
            ln.set_gid(gid)
            tips.append(dict(id=gid, minute=int(r["secs"] // 60) + 1, team=teams[t], start=START_LABELS[r["start"]],
                             gain=round(max(r["ended"] - r["a"], 0)), reached=round(min(r["b"], 100)),
                             end="kicked straight back", label="", score=f"{r['score'][0]}–{r['score'][1]}"))
            continue
        given_back = r["b"] - r["ended"] if e != "try" else 0
        if given_back >= 8:                         # shadow: how far the attack got before going backwards
            ln, = ax.plot([xa, X(r["b"], t)], [yc, yc], color=tint(c), lw=bar_lw, solid_capstyle="round", zorder=2)
            ln.set_gid(gid)
        if e not in ("goal", "miss", "half"):      # stop short so the end symbol stands alone
            xb -= ((0.30 if e == "try" else 0.03) + bar_lw / 72 / 2) * fc
            if (xb - xa) * fc < 0.12:                 # very short possession: keep a visible stub
                xb = xa + 0.12 * fc
        ln, = ax.plot([xa, xb], [yc, yc], color=c, lw=bar_lw, solid_capstyle="round", zorder=4)
        ln.set_gid(gid)
        if e in ("goal", "miss"):
            ks = X(r["kick_spot"], t) if r["kick_spot"] is not None else xb
            ln, = ax.plot([ks, X(100, t)], [yc, yc], color=c if e == "goal" else MUTED, lw=1.2,
                          ls=(0, (2, 3)), zorder=3)
            ln.set_gid(gid)
            end_glyph(ax, e, X(100, t), yc, c, c, rm, ms, fc, gid)
        elif e == "try":
            end_glyph(ax, "try", X(100, t), yc, c, c, rm, ms, fc, gid)
            if r["conv"] is not None:
                posts(ax, X(100, t) + 0.36 * fc, yc - rm * 0.2, c if r["conv"] else MUTED, rm * 0.55,
                      lw=2.0 if r["conv"] else 1.4, gid=gid)
        else:
            gx = X(r["ended"], t)
            if (gx - (xb + (0.03 + bar_lw / 72 / 2) * fc)) * fc < 0:   # stub was lengthened: move the symbol with it
                gx = xb + (0.03 + bar_lw / 72 / 2) * fc
            end_glyph(ax, e, gx, yc, c, c, rm, ms, fc, gid)
        if r["label"]:
            ax.text(R + 0.5 if t == 0 else L - 0.5, yc, f"{r['score'][0]}–{r['score'][1]}", fontsize=10,
                    weight="bold", ha="left" if t == 0 else "right", va="center", family=FONT, color=c)
        tips.append(dict(id=gid, minute=int(r["secs"] // 60) + 1, team=teams[t], start=START_LABELS[r["start"]],
                         gain=round(max(r["ended"] - r["a"], 0)), reached=round(min(r["b"], 100)),
                         end=END_LABELS[e], label=r["label"] or "", score=f"{r['score'][0]}–{r['score'][1]}"))

    # legend
    ly = 3.35
    items = [("bar", "GROUND GAINED"), ("back", "GROUND GIVEN BACK"), ("try", "TRY"),
             ("goal", "PENALTY / CONVERSION"), ("miss", "MISSED PEN. / CONV."), ("kick", "KICKED AWAY"), ("pen", "PENALTY CONCEDED"),
             ("error", "KNOCK-ON / ERROR"), ("turnover", "TURNED OVER"), ("tick", "KICKED STRAIGHT BACK")]
    xs = [2.4 + i * (W - 4.8) / (len(items) - 1) for i in range(len(items))]
    for (kd, lab), lx in zip(items, xs):
        gy = ly + 0.32
        if kd == "tick":
            ax.plot([lx - 0.2, lx + 0.2], [gy, gy], color=INK, lw=1.6, solid_capstyle="round")
        elif kd in ("bar", "back"):
            ax.plot([lx - 0.32, lx + 0.32], [gy, gy], color=tint(INK) if kd == "back" else INK, lw=bar_lw,
                    solid_capstyle="round")
        else:
            off = {"try": 0, "goal": 0, "miss": 0}.get(kd, -0.15)
            end_glyph(ax, kd, lx + off, gy - (0.08 if kd in ("pen", "goal", "miss") else 0), INK, INK,
                      0.4, 160 if kd == "try" else 200, 1)
        ax.text(lx, ly - 0.05, lab, fontsize=8.5, ha="center", va="top", color=MUTED, family=FONT)
    ax.text(W / 2, ly - 0.42, "POSITIONS ESTIMATED FROM BROADCAST VIDEO" if video
            else "PITCH POSITIONS: WORLD RUGBY EVENT FEED", fontsize=8, ha="center", va="top", color=MUTED,
            family=FONT)
    if not tagline:
        tagline = f"{teams[0]} {final[0]} · {teams[1]} {final[1]} · {venue.get('name', '')}"
    ax.text(W / 2, 1.55, tagline.upper(), fontsize=24, weight="bold", ha="center", va="center",
            family=FONT, color=INK)
    ax.text(W - 1.6, 0.6, "DATA: WORLD RUGBY" + (" · VIDEO LOG" if video else ""), fontsize=7.5, ha="right",
            color=MUTED, family=FONT)
    ax.text(1.6, 0.6, f"{abbr[0]} ATTACKS RIGHT  ·  {abbr[1]} ATTACKS LEFT", fontsize=8.5, ha="left",
            color=MUTED, family=FONT)

    OUT.mkdir(exist_ok=True)
    out = out or f"{date}_{abbr[0]}_v_{abbr[1]}"
    fig.savefig(OUT / f"{out}.pdf", facecolor=BG)
    fig.savefig(OUT / f"{out}.png", dpi=60, facecolor=BG)
    buf = io.StringIO()
    fig.savefig(buf, format="svg", facecolor=BG)
    plt.close(fig)
    svg = buf.getvalue()
    write_html(OUT / f"{out}.html", svg[svg.index("<svg"):], tips, teams, abbr, final, comp, video)

    ends = {}
    for r in rows:
        ends[r["end"]] = ends.get(r["end"], 0) + 1
    print(f"Wrote {OUT / out}.pdf/.png/.html  possessions: {n}  endings: {ends}")
    print(f"  score check: {score} vs official {final}")


# ================================================================ html
def write_html(path, svg, tips, teams, abbr, final, comp, video):
    rows_html = "\n".join(
        f"<tr><td>{t['minute']}'</td><td>{html.escape(t['team'])}</td><td>{html.escape(t['start'])}</td>"
        f"<td>{t['gain']} m</td><td>{t['reached']} m</td><td>{html.escape(t['end'])}</td>"
        f"<td>{html.escape(t['label'])}</td><td>{t['score']}</td></tr>" for t in tips)
    source = ("Events were logged by hand from the broadcast video; positions are estimated from pitch markings. "
              "Scores, scorers and conversions come from the official World Rugby timeline." if video else
              "Events and positions come from the World Rugby event feed.")
    title = f"{abbr[0]} {final[0]}–{final[1]} {abbr[1]} · {comp}"
    page = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>{html.escape(title)}</title>
<style>
  :root {{ color-scheme: light; }}
  body {{ margin: 0; background: {BG}; color: {INK}; font-family: Bahnschrift, "DIN Alternate", "Segoe UI", sans-serif; }}
  main {{ max-width: 960px; margin: 0 auto; padding: 24px 16px 48px; }}
  .print svg {{ width: 100%; height: auto; display: block; }}
  .print [id^="pos"] {{ cursor: pointer; }}
  .print.hovering [id^="pos"] {{ opacity: .35; transition: opacity .12s; }}
  .print.hovering [id^="pos"].on {{ opacity: 1; }}
  #tip {{ position: fixed; pointer-events: none; background: #FFFFFF; border: 1px solid #D8D2C6;
         border-radius: 6px; padding: 10px 12px; font-size: 13px; line-height: 1.45; max-width: 280px;
         box-shadow: 0 6px 20px rgba(0,0,0,.12); display: none; z-index: 10; }}
  #tip .k {{ color: {MUTED}; }}
  details {{ margin-top: 28px; }}
  summary {{ cursor: pointer; color: {MUTED}; font-size: 14px; letter-spacing: .04em; text-transform: uppercase; }}
  table {{ width: 100%; border-collapse: collapse; margin-top: 12px; font-size: 13px; font-variant-numeric: tabular-nums; }}
  th, td {{ text-align: left; padding: 6px 8px; border-bottom: 1px solid #DDD6C9; }}
  th {{ color: {MUTED}; font-weight: 600; }}
  p.note {{ color: {MUTED}; font-size: 13px; line-height: 1.5; }}
</style></head>
<body><main>
<div class="print" id="print">{svg}</div>
<p class="note">One row per possession. {html.escape(teams[0])} attack to the right, {html.escape(teams[1])} to the left.
Each bar runs from where the ball was won to the furthest point reached; the symbol after it says how the possession
ended. {html.escape(source)} Hover a row for details.</p>
<details><summary>Table view</summary>
<table><thead><tr><th>Min</th><th>Team</th><th>Started from</th><th>Gain</th><th>Reached</th>
<th>Ended</th><th>Score detail</th><th>Score</th></tr></thead><tbody>
{rows_html}
</tbody></table></details>
</main>
<div id="tip" role="tooltip"></div>
<script>
const TIPS = {json.dumps({t["id"]: t for t in tips})};
const box = document.getElementById('print'), tip = document.getElementById('tip');
function groupOf(el) {{ while (el && el !== box) {{ if (el.id && TIPS[el.id]) return el.id; el = el.parentNode; }} return null; }}
box.addEventListener('mousemove', ev => {{
  const id = groupOf(ev.target);
  box.querySelectorAll('.on').forEach(n => n.classList.remove('on'));
  if (!id) {{ tip.style.display = 'none'; box.classList.remove('hovering'); return; }}
  box.classList.add('hovering');
  box.querySelectorAll('[id="' + id + '"]').forEach(n => n.classList.add('on'));
  const t = TIPS[id];
  tip.innerHTML = `<b>${{t.minute}}' · ${{t.team}}</b><br>` +
    `<span class="k">Started:</span> ${{t.start}}<br>` +
    `<span class="k">Gain:</span> ${{t.gain}} m · <span class="k">Reached:</span> ${{t.reached}} m<br>` +
    `<span class="k">Ended:</span> ${{t.end}}` + (t.label ? `<br>${{t.label}} · <b>${{t.score}}</b>` : '');
  tip.style.display = 'block';
  tip.style.left = Math.min(ev.clientX + 14, innerWidth - tip.offsetWidth - 8) + 'px';
  tip.style.top = Math.min(ev.clientY + 14, innerHeight - tip.offsetHeight - 8) + 'px';
}});
box.addEventListener('mouseleave', () => {{ tip.style.display = 'none'; box.classList.remove('hovering');
  box.querySelectorAll('.on').forEach(n => n.classList.remove('on')); }});
</script>
</body></html>"""
    path.write_text(page, encoding="utf-8")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("match_id")
    ap.add_argument("--title")
    ap.add_argument("--tagline")
    ap.add_argument("--colors", help="two hex colours, home first")
    ap.add_argument("--out")
    a = ap.parse_args()
    build(a.match_id, a.title, a.tagline, a.colors.split(",") if a.colors else None, a.out)
