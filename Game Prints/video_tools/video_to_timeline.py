"""Turn a hand-logged video event CSV into a World Rugby-style timeline the print builder can draw.

Usage:
    python video_to_timeline.py <events.csv> <official_match_dir> <out_id>

events.csv          the hand log (see video_logs/*.csv header for the schema)
official_match_dir  folder with raw_timeline.json and raw_summary.json from fetch_wr_match.py
out_id              cache id to write under ./cache/<out_id>/ (then: python build_print.py <out_id>)

Positions in the log are metres from the logging team's own try line. They are mapped to absolute
pitch x (home team attacking toward 100 for the whole match, which the print normalises anyway).
Scores, scorers, conversions and the match clock come from the official timeline: logged tries and
goals are paired in order with official ones of the same team and type, and those pairs anchor a
piecewise-linear video-time -> match-clock mapping for every other event.
"""
import csv
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]           # Game Prints/ (cache lives there)


def main(log_path, official_dir, out_id):
    off = Path(official_dir)
    otl = json.loads((off / "raw_timeline.json").read_text(encoding="utf-8"))
    summ = json.loads((off / "raw_summary.json").read_text(encoding="utf-8"))
    match = otl["match"]
    abbr = [t.get("abbreviation") or t["name"][:3].upper() for t in match["teams"]]
    tix = {a: i for i, a in enumerate(abbr)}
    oev = otl["timeline"]

    rows = []
    with open(log_path, encoding="utf-8") as f:
        lines = [ln for ln in f if not ln.startswith("#")]
    for r in csv.DictReader(lines):
        r["vt"] = float(r["vt"])
        r["half"] = int(r["half"])
        r["d"] = float(r["d"]) if r.get("d") not in (None, "") else None
        r["d2"] = float(r["d2"]) if r.get("d2") not in (None, "") else None
        rows.append(r)
    rows.sort(key=lambda r: r["vt"])

    # ---- clock anchors: logged scores paired in order with official scores of same team + type
    kind_map = {"try": "Try", "pengoal": "Penalty", "penmiss": "Missed Penalty"}
    anchors = [(0.0, 0.0)]
    for kind, olab in kind_map.items():
        for team in abbr:
            mine = [r["vt"] for r in rows if r["event"] == kind and r["team"] == team]
            theirs = [e["time"]["secs"] for e in oev if e["typeLabel"] == olab and e["teamIndex"] == tix[team]]
            anchors += list(zip(mine, theirs))
    # half-time anchor: first logged event of half 2 is the second-half kick-off at 40:00
    h2 = [r["vt"] for r in rows if r["half"] == 2]
    if h2:
        anchors.append((min(h2), 2400.0))
    anchors = sorted(set(anchors))

    def clock(vt, half):
        pts = [a for a in anchors if (a[1] >= 2400) == (half == 2)] or anchors
        if half == 2 and not any(a[1] >= 2400 for a in anchors):
            pts = anchors
        pts = sorted(pts)
        if vt <= pts[0][0]:
            return pts[0][1] + (vt - pts[0][0])
        for (v0, c0), (v1, c1) in zip(pts, pts[1:]):
            if v0 <= vt <= v1:
                return c0 + (c1 - c0) * (vt - v0) / max(v1 - v0, 1e-6)
        return pts[-1][1] + (vt - pts[-1][0])

    def ax(team_i, d):
        if d is None:
            return None
        return d if team_i == 0 else 100 - d

    used = {k: {a: 0 for a in abbr} for k in kind_map}
    out = []
    for r in rows:
        if r["event"] in ("gap", "note"):           # unseen stretch / commentary row: nothing to draw
            continue
        ti = tix[r["team"]]
        phase = "L1" if r["half"] == 1 else "L2"
        if r.get("clock"):                          # match clock read off the broadcast scoreboard
            mm, ss = r["clock"].split(":")
            secs = int(mm) * 60 + int(ss)
        else:
            secs = int(round(clock(r["vt"], r["half"])))
        if r["half"] == 2:
            secs = max(secs, 2400)
        x, ex = ax(ti, r["d"]), ax(ti, r["d2"])
        ev, note = r["event"], (r.get("note") or "").lower()
        base = dict(phase=phase, time={"secs": secs, "label": f"{secs // 60:02d}:{secs % 60:02d}"},
                    group=None, points=0, playerId=None, playerAltId=None,
                    position={"x": x, "y": 50, "ex": ex, "ey": 50 if ex is not None else None, "m": None},
                    link=None, timestamp=None, video_secs=r["vt"])
        if ev == "restart":
            out.append({**base, "type": "Restart", "typeLabel": "Restart", "teamIndex": ti,
                        "info": ["Own Player" if "own" in note else "Opp Player"]})
        elif ev == "kickrecv":
            out.append({**base, "type": "Carry", "typeLabel": "Carry", "teamIndex": ti, "info": []})
        elif ev == "ruck":
            out.append({**base, "type": "Ruck", "typeLabel": "Ruck", "teamIndex": ti, "info": ["Ruck won"]})
        elif ev == "maul":
            out.append({**base, "type": "Maul", "typeLabel": "Maul", "teamIndex": ti, "info": []})
        elif ev == "linebreak":
            out.append({**base, "type": "Linebreak", "typeLabel": "Linebreak", "teamIndex": ti, "info": []})
        elif ev == "kick":
            out.append({**base, "type": "Kick", "typeLabel": "Kick", "teamIndex": ti, "info": []})
        elif ev == "lineout":
            out.append({**base, "type": "Lineout", "typeLabel": "Lineout throw", "teamIndex": ti,
                        "info": ["Won clean"]})
        elif ev == "lineout_steal":     # team = stealing side; the throw belonged to the other side
            out.append({**base, "type": "Lineout", "typeLabel": "Lineout throw", "teamIndex": 1 - ti,
                        "info": ["Lost Outright"], "position": {**base["position"], "x": x}})
        elif ev == "scrum":
            out.append({**base, "type": "Scrum", "typeLabel": "Scrum", "teamIndex": ti, "info": []})
        elif ev == "penalty":
            out.append({**base, "type": "PenaltyAwarded", "typeLabel": "Penalty awarded", "teamIndex": ti,
                        "info": []})
        elif ev == "turnover":          # team = side that WON the ball; feed convention is the loser
            info = (["Knock On"] if "knock" in note else ["Forward Pass"] if "forward" in note
                    else ["Carried In Touch"] if "touch" in note else [])
            out.append({**base, "type": "Turnover", "typeLabel": "Turnover", "teamIndex": 1 - ti, "info": info})
        elif ev in kind_map:
            olab = kind_map[ev]
            k = used[ev][r["team"]]
            offs = [e for e in oev if e["typeLabel"] == olab and e["teamIndex"] == ti]
            o = offs[k] if k < len(offs) else None
            used[ev][r["team"]] += 1
            pid = o.get("playerId") if o else None
            if ev == "try":
                x = 100 if ti == 0 else 0
            out.append({**base, "type": olab, "typeLabel": olab, "teamIndex": ti, "info": [],
                        "playerId": pid, "position": {**base["position"], "x": x}})
            if ev == "try" and o is not None:
                # copy the official conversion that followed this try
                oi = oev.index(o)
                for f in oev[oi + 1:oi + 8]:
                    if f["teamIndex"] == ti and f["typeLabel"] in ("Conversion", "Missed Conversion"):
                        out.append({**f, "time": {**f["time"], "secs": secs + 30}})
                        break
    # cards and status changes straight from the official feed (not drawn, kept for completeness)
    for e in oev:
        if e["typeLabel"] in ("Yellow Card", "Red Card", "Change Match Status"):
            out.append(e)
    phase_order = {"L1": 0, "LHT": 1, "L2": 2, "LFT": 3, "C": 4}
    out.sort(key=lambda e: (phase_order.get(e["phase"], 5), e["time"]["secs"]))

    cache = HERE / "cache" / out_id
    cache.mkdir(parents=True, exist_ok=True)
    (cache / "timeline.json").write_text(json.dumps({"match": match, "timeline": out}), encoding="utf-8")
    (cache / "summary.json").write_text(json.dumps(summ), encoding="utf-8")
    logged = {k: sum(1 for r in rows if r["event"] == k) for k in ("ruck", "lineout", "scrum", "penalty", "try",
                                                                    "pengoal", "kick", "turnover")}
    print(f"Wrote cache/{out_id}: {len(out)} events from {len(rows)} logged rows; anchors {len(anchors)}")
    print(f"  logged counts: {logged}")


if __name__ == "__main__":
    main(*sys.argv[1:4])
