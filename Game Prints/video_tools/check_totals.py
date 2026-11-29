"""Compare a hand video log with the official World Rugby team totals, as the log grows.

Usage:
    python check_totals.py <events.csv> <team_stats.csv> [--upto MM:SS]

Counts per team from the log (scrums on own feed incl. resets, lineouts on own throw, penalties conceded, tries) and compares
them with the official full-match totals. The log may cover only part of the match, so it also shows the
pro-rata expectation for the match time covered. Flags:
    OVER   the log already has more than the full-match official total: something is double-counted
    HIGH   more than 1.5x the pro-rata expectation (and at least 3 more): probably over-logging
    LOW    under half the pro-rata expectation (and at least 3 fewer): probably missing events
"""
import csv
import sys
from pathlib import Path


def secs(c):
    m, s = c.split(":")
    return int(m) * 60 + int(s)


def main(log, stats, upto=None):
    rows = [r for r in csv.DictReader(l for l in open(log, encoding="utf-8") if not l.startswith("#"))]
    st = {r["stat"]: r for r in csv.DictReader(open(stats, encoding="utf-8"))}
    teams = [k for k in next(iter(st.values())) if k != "stat"]
    abbr = {"France": "FRA", "South Africa": "RSA"}
    ab = [abbr.get(t, t[:3].upper()) for t in teams]
    if upto:
        rows = [r for r in rows if r.get("clock") and secs(r["clock"]) <= secs(upto)]
    covered = max((secs(r["clock"]) for r in rows if r.get("clock")), default=0)
    frac = min(covered / 4800, 1)

    def n(team, ev, skip=()):          # official ScrumsTotal includes resets, so nothing is skipped
        return sum(1 for r in rows if r["team"] == team and r["event"] == ev
                   and not any(w in (r.get("note") or "").lower() for w in skip))

    other = {ab[0]: ab[1], ab[1]: ab[0]}
    checks = []
    for i, t in enumerate(teams):
        a = ab[i]
        checks += [
            (f"{a} scrums (own feed)", n(a, "scrum"), float(st["ScrumsTotal"][t] or 0)),
            (f"{a} lineouts (own throw)", n(a, "lineout") + sum(1 for r in rows if r["event"] == "lineout_steal"
                                                               and r["team"] == other[a]),
             float(st["TotalLineouts"][t] or 0)),
            (f"{a} penalties conceded", n(other[a], "penalty"), float(st["PenaltiesConceded"][t] or 0)),
            (f"{a} tries", n(a, "try"), float(st["Tries"][t] or 0)),
        ]
    print(f"Log covers match clock up to {covered // 60}:{covered % 60:02d} ({frac:.0%} of 80 min)\n")
    print(f"{'':28s}{'log':>5s}{'official':>10s}{'pro-rata':>10s}  flag")
    bad = 0
    for name, got, off in checks:
        exp = off * frac
        flag = ""
        if got > off:
            flag = "OVER"
        elif got > 1.5 * exp and got - exp >= 3:
            flag = "HIGH"
        elif got < 0.5 * exp and exp - got >= 3:
            flag = "LOW"
        bad += bool(flag)
        print(f"{name:28s}{got:5d}{off:10.0f}{exp:10.1f}  {flag}")
    return bad


if __name__ == "__main__":
    upto = sys.argv[sys.argv.index("--upto") + 1] if "--upto" in sys.argv else None
    sys.exit(1 if main(sys.argv[1], sys.argv[2], upto) else 0)
