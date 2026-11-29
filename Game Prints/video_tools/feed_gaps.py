"""For matches WITH the World Rugby event feed: list only what the feed can't tell us, as review questions.

Usage:
    python feed_gaps.py <match_id> <board.csv> <out_doubts.json>

<match_id>  World Rugby match id (timeline cached by build_print.fetch)
<board.csv> scoreboard readout of the match video (scoreboard.py read), used to map match clock -> video time

A gap is a possession whose start isn't recorded (usually a scrum, a free kick or a tap penalty) or that ended
in a turnover with no recorded cause. Each becomes a doubt for make_review_page.py, pointing at the video
second where the scoreboard clock shows that moment. Everything else on the print comes from the feed.
"""
import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import build_print as bp  # noqa: E402

START_OPTS = ["Scrum", "Penalty (tap, or kicked to touch)", "Free kick", "Lineout", "Turnover at the ruck or maul",
              "Kick received"]
END_OPTS = ["Knock-on or forward pass (scrum to the other side)", "Penalty conceded", "Turnover at the ruck",
            "Maul turnover or held up", "Carried into touch", "Intercepted"]


def clock_to_video(board):
    """match-clock seconds -> first video second showing that clock (clock is continuous across halves)."""
    m = {}
    for r in csv.DictReader(open(board, encoding="utf-8")):
        c = r["clock"]
        if r["on"] == "1" and ":" in c:
            mm, ss = c.split(":")
            if mm.isdigit() and ss.isdigit():
                m.setdefault(int(mm) * 60 + int(ss), int(r["sec"]))
    keys = sorted(m)

    def f(secs):
        near = min(keys, key=lambda k: abs(k - secs)) if keys else None
        return None if near is None else m[near] + (secs - near)
    return f


def main(match_id, board, out):
    tl = bp.fetch(match_id, "timeline")["timeline"]
    to_vt = clock_to_video(board)
    doubts = []
    for p in bp.possessions(tl):
        team = "home" if p["team"] == 0 else "away"
        t0, t1 = p["ev"][0]["time"]["secs"], p["ev"][-1]["time"]["secs"]
        if bp.how_started(p) is None:
            doubts.append(dict(vt=to_vt(t0), clock=f"{t0 // 60:02d}:{t0 % 60:02d}",
                               q=f"How did the {team} team win the ball here?", options=START_OPTS))
        if bp.how_ended(p) == "turnover":
            doubts.append(dict(vt=to_vt(t1), clock=f"{t1 // 60:02d}:{t1 % 60:02d}",
                               q=f"How did the {team} team lose the ball here?", options=END_OPTS))
    doubts = [d for d in doubts if d["vt"] is not None]
    for i, d in enumerate(doubts, 1):
        d["id"] = i
    Path(out).write_text(json.dumps(doubts, indent=1), encoding="utf-8")
    print(f"{len(doubts)} gaps -> {out}")


if __name__ == "__main__":
    main(*sys.argv[1:4])
