"""Turn the per-second scoreboard readout into a timeline of events, and flag replays.

Usage:
    python board_events.py <work_dir>        (needs frames.csv and board.csv from scoreboard.py)

Writes <work_dir>/board_events.csv with one row per event:
    score        score changed (new score)
    card         a sin-bin chip appeared (side, colour)
    caption      a caption appeared: PHASE n / ADVANTAGE / REFEREE DECISION (+ team colour) / TMO REVIEW / ...
    clock_stop   the match clock stopped (and clock_start when it restarts): referee time-off
    replay       a replay window (between two broadcast stingers, or scoreboard hidden mid-play)
and <work_dir>/live.csv: per second, is this live play (scoreboard on, not inside a replay window)?

Replays: the broadcaster wipes into and out of replays with a full-screen stinger: an almost all-black frame
(>60% dark) or a large area of the yellow logo colour. A replay is the stretch between an in-stinger and the next
stinger within 45 s. The match clock keeps running during most replays, so a frozen clock is not enough.
Cards: a sin-bin chip counts as a new card only if it stays up for 20+ on-screen seconds and that side had no chip
in the previous 5 minutes (the chip disappears whenever the scoreboard is hidden, e.g. during replays).
"""
import csv
import sys
from pathlib import Path


def load(p):
    return list(csv.DictReader(open(p, encoding="utf-8")))


def secs(c):
    try:
        m, s = c.split(":")
        return int(m) * 60 + int(s)
    except Exception:
        return None


def main(work, stinger_yellow=0.08, stinger_dark=0.6):
    work = Path(work)
    fr = {int(r["sec"]): r for r in load(work / "frames.csv")}
    bd = {int(r["sec"]): r for r in load(work / "board.csv")}
    n = max(bd) + 1
    ev = []

    # ---- stingers and replay windows
    sting = [s for s in range(n) if s in fr and (float(fr[s]["yellow"]) >= stinger_yellow
                                                   or float(fr[s]["dark"]) >= stinger_dark)]
    blocks = []                                   # merge consecutive stinger seconds
    for s in sting:
        if blocks and s - blocks[-1][1] <= 2:
            blocks[-1][1] = s
        else:
            blocks.append([s, s])
    replay = [False] * n
    i = 0
    while i < len(blocks) - 1:
        a, b = blocks[i], blocks[i + 1]
        if b[0] - a[1] <= 45:
            for s in range(a[0], b[1] + 1):
                replay[s] = True
            ev.append(dict(sec=a[0], end=b[1], kind="replay", value=f"{b[1] - a[0] + 1}s", side=""))
            i += 2
        else:
            i += 1

    # ---- per-second reads, cleaned: clock must be a plausible running value
    clock = [None] * n
    for s in range(n):
        r = bd.get(s)
        if r and r["on"] == "1":
            clock[s] = secs(r["clock"])
    live = [bool(bd.get(s) and bd[s]["on"] == "1" and not replay[s]) for s in range(n)]

    # clock stops: the same reading for 4+ consecutive on-screen seconds
    run_start, last = None, None
    for s in range(n):
        c = clock[s]
        if c is None:
            continue
        if last is not None and c == last[1]:
            if run_start is None and s - last[0] <= 2:
                run_start = last[0]
        else:
            if run_start is not None and last[0] - run_start >= 3:
                ev.append(dict(sec=run_start, end=last[0], kind="clock_stop", value=f"{last[1] // 60:02d}:{last[1] % 60:02d}",
                               side=""))
            run_start = None
        last = (s, c)

    # score changes (require the new score to hold for 3 reads, to ignore misreads)
    def score(s):
        r = bd.get(s)
        return (r["fra"], r["rsa"]) if r and r["on"] == "1" and r["fra"].isdigit() and r["rsa"].isdigit() else None
    cur = None
    for s in range(n):
        sc = score(s)
        if sc and sc != cur:
            nxt = [score(t) for t in range(s, min(n, s + 8)) if score(t)]
            if len(nxt) >= 3 and all(x == sc for x in nxt[:3]):
                if cur is not None:
                    ev.append(dict(sec=s, end=s, kind="score", value=f"{sc[0]}-{sc[1]}", side=""))
                cur = sc

    # card chips: new card = chip held for 20+ on-screen reads, none on that side in the previous 300 s
    for side in ("fra", "rsa"):
        seen = [s for s in range(n) if bd.get(s) and bd[s]["on"] == "1" and bd[s][f"chip_{side}"] in ("yellow", "red")]
        last = -10 ** 6
        i = 0
        while i < len(seen):
            j = i
            while j + 1 < len(seen) and seen[j + 1] - seen[j] <= 30:
                j += 1
            run = seen[i:j + 1]
            if len(run) >= 20 and run[0] - last > 300:
                cols = [bd[t][f"chip_{side}"] for t in run[:20]]
                ev.append(dict(sec=run[0], end=run[-1], kind="card", side=side.upper(),
                               value="red" if cols.count("red") > cols.count("yellow") else "yellow"))
            last = run[-1]
            i = j + 1

    # captions: start of each run of the same caption type
    prevc = ""
    for s in range(n):
        r = bd.get(s)
        cap = r["caption"] if r and r["on"] == "1" else ""
        if cap and cap != prevc:
            val = cap + (f" {r['phase']}" if r.get("phase") else "")
            ev.append(dict(sec=s, end=s, kind="caption", value=val,
                           side={"blue": "FRA", "green": "RSA"}.get(r["cap_team"], "") if cap == "REFEREE DECISION" else ""))
        elif cap == "PHASE" and r.get("phase") and prevc == "PHASE":
            pass
        prevc = cap

    ev.sort(key=lambda e: e["sec"])
    for e in ev:
        c = clock[e["sec"]] if e["sec"] < n else None
        e["clock"] = f"{c // 60:02d}:{c % 60:02d}" if c is not None else ""
    with open(work / "board_events.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["sec", "end", "clock", "kind", "value", "side"]); w.writeheader(); w.writerows(ev)
    with open(work / "live.csv", "w", newline="") as fh:
        w = csv.writer(fh); w.writerow(["sec", "live", "replay"])
        for s in range(n):
            w.writerow([s, int(live[s]), int(replay[s])])
    kinds = {}
    for e in ev:
        kinds[e["kind"]] = kinds.get(e["kind"], 0) + 1
    print(f"{len(ev)} events: {kinds}; replay seconds: {sum(replay)}")


if __name__ == "__main__":
    main(sys.argv[1], float(sys.argv[2]) if len(sys.argv) > 2 else 0.08)
