"""Close-up frame strips around set pieces and kicks, to settle who won the ball.

Usage:
    python dense_sheets.py <video> <events.csv> <out_dir> [--from VT] [--to VT]

For every restart, lineout, scrum and kick in the log, writes <out_dir>/<vt>_<event>.jpg: 16 frames, one every
0.6 s, from 1 s before the event to 8 s after, with the scoreboard clock visible. Use alongside the 2.5 s review
sheets: the coarse pass finds the event, this strip shows who caught it / won it.
"""
import csv
import sys
from pathlib import Path

import cv2
import numpy as np

EVENTS = ("restart", "lineout", "scrum", "kick")


def strip(cap, vt):
    tiles = []
    for k in range(16):
        t = vt - 1 + 0.6 * k
        cap.set(cv2.CAP_PROP_POS_MSEC, max(t, 0) * 1000)
        ok, f = cap.read()
        f = cv2.resize(f if ok else np.zeros((720, 1280, 3), np.uint8), (400, 225))
        cv2.rectangle(f, (0, 0), (92, 24), (0, 0, 0), -1)
        cv2.putText(f, f"{t - vt:+.1f}s", (4, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
        tiles.append(f)
    return np.vstack([np.hstack(tiles[i:i + 4]) for i in range(0, 16, 4)])


def main():
    video, log, out = sys.argv[1], sys.argv[2], Path(sys.argv[3])
    lo = float(sys.argv[sys.argv.index("--from") + 1]) if "--from" in sys.argv else 0
    hi = float(sys.argv[sys.argv.index("--to") + 1]) if "--to" in sys.argv else 1e9
    out.mkdir(parents=True, exist_ok=True)
    rows = [r for r in csv.DictReader(l for l in open(log, encoding="utf-8") if not l.startswith("#"))
            if r["event"] in EVENTS and lo <= float(r["vt"]) <= hi]
    cap = cv2.VideoCapture(video)
    for r in rows:
        cv2.imwrite(str(out / f"{float(r['vt']):07.1f}_{r['event']}.jpg"), strip(cap, float(r["vt"])),
                    [cv2.IMWRITE_JPEG_QUALITY, 80])
    print(f"wrote {len(rows)} strips to {out}")


if __name__ == "__main__":
    main()
