"""Read the broadcast scoreboard (Nations Championship 2026 graphics package) once per second.

Subcommands
    dump    <video> <work_dir>            one pass over the video: save the scoreboard crop for every second
                                          plus whole-frame stats (for replay-stinger detection) to frames.csv
    glyphs  <work_dir>                    cut every digit glyph out of the crops, cluster them, and write
                                          clusters.png (one row per cluster) for a human to label once
    label   <work_dir> "<digits>"         assign a digit (or '-' for junk) to each cluster, in row order
    captions <work_dir> "sec=NAME,..."    name caption types from example seconds (fingerprint of the first word)
    read    <work_dir>                    classify every glyph and write board.csv: clock, score, card chips,
                                          clock-box colour, caption type, caption team colour, phase number

All pixel boxes are for 1280x720 frames of this broadcast. A different broadcaster needs new boxes.
"""
import csv
import json
import sys
from pathlib import Path

import cv2
import numpy as np

# ---- pixel boxes (y0, y1, x0, x1) in a 1280x720 frame ---------------------------------------
CROP = (20, 205, 40, 300)                 # everything we keep per second
LOGO = (57, 95, 80, 125)                  # yellow logo: is the scoreboard on screen?
CLOCK = (101, 120, 66, 138)
SCORE = [(70, 97, 145, 210), (70, 97, 219, 285)]      # FRA, RSA
CHIP = [(41, 52, 141, 150), (41, 52, 215, 224)]       # sin-bin card chip, FRA / RSA side
CAPTION = (127, 152, 66, 286)             # white caption bar (PHASE n, TMO REVIEW, REFEREE DECISION...)
CAPTION_TEAM = (153, 158, 70, 280)        # team colour strip under the caption (advantage, phase, decision)
GLYPH = (10, 14)                          # normalised glyph size (w, h)


def sub(img, box):
    y0, y1, x0, x1 = box
    return img[y0 - CROP[0]:y1 - CROP[0], x0 - CROP[2]:x1 - CROP[2]]


def frame_stats(f):
    small = cv2.resize(f, (160, 90), interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
    yellow = ((hsv[..., 0] >= 25) & (hsv[..., 0] <= 40) & (hsv[..., 1] > 150) & (hsv[..., 2] > 150)).mean()
    dark = (hsv[..., 2] < 40).mean()
    green = ((hsv[..., 0] >= 35) & (hsv[..., 0] <= 85) & (hsv[..., 1] > 60) & (hsv[..., 2] > 50)).mean()
    return small, yellow, dark, green


def dump(video, work):
    work = Path(work); (work / "crops").mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(video)
    fps = cap.get(cv2.CAP_PROP_FPS)
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    rows, prev, fi, sec = [], None, 0, 0
    while fi < n:
        if not cap.grab():
            break
        if fi == int(round(sec * fps)):
            ok, f = cap.retrieve()
            if ok:
                y0, y1, x0, x1 = CROP
                cv2.imwrite(str(work / "crops" / f"{sec:05d}.png"), f[y0:y1, x0:x1])
                small, yel, dark, green = frame_stats(f)
                diff = float(np.abs(small.astype(int) - prev.astype(int)).mean()) if prev is not None else 0.0
                prev = small
                rows.append(dict(sec=sec, yellow=round(yel, 4), dark=round(dark, 4), green=round(green, 4),
                                 diff=round(diff, 2)))
            sec += 1
        fi += 1
    with open(work / "frames.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    print(f"dumped {len(rows)} seconds")


def components(gray_text, min_h, max_h):
    """Connected components of a binary text mask, left to right, as normalised glyph vectors."""
    n, lab, st, _ = cv2.connectedComponentsWithStats(gray_text.astype(np.uint8), 8)
    out = []
    for i in range(1, n):
        x, y, w, h, area = st[i]
        if min_h <= h <= max_h and area >= 6:
            g = (lab[y:y + h, x:x + w] == i).astype(np.float32)
            g = cv2.resize(g, GLYPH, interpolation=cv2.INTER_AREA)
            out.append((x, g.flatten(), w / h))
    out.sort(key=lambda t: t[0])
    return out


def text_mask(region, dark_text=False):
    g = cv2.cvtColor(region, cv2.COLOR_BGR2GRAY)
    return (g < 90) if dark_text else (g > 165)


def glyph_sets(crop):
    """Glyphs for clock, scores and the phase caption from one crop."""
    sets = {}
    sets["clock"] = components(text_mask(sub(crop, CLOCK)), 10, 18)
    for k, box in enumerate(SCORE):
        sets[f"score{k}"] = components(text_mask(sub(crop, box)), 14, 24)
    cap = sub(crop, CAPTION)
    if cv2.cvtColor(cap, cv2.COLOR_BGR2GRAY).mean() > 170:            # white caption bar present
        sets["caption"] = components(text_mask(cap, dark_text=True), 10, 18)
    return sets


def glyphs(work):
    work = Path(work)
    feats, origin = [], []
    for p in sorted((work / "crops").glob("*.png"))[::3]:
        crop = cv2.imread(str(p))
        if not on_screen(crop):
            continue
        for k, gs in glyph_sets(crop).items():
            for x, v, ar in gs:
                feats.append(np.append(v, ar)); origin.append(k)
    X = np.array(feats, np.float32)
    k = 40
    crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 50, 0.01)
    _, lab, cent = cv2.kmeans(X, k, None, crit, 5, cv2.KMEANS_PP_CENTERS)
    lab = lab.flatten()
    rows = []
    for c in range(k):
        idx = np.where(lab == c)[0]
        idx = idx[np.linspace(0, len(idx) - 1, min(8, len(idx))).astype(int)]
        tiles = [cv2.resize((X[i, :-1].reshape(GLYPH[1], GLYPH[0]) * 255).astype(np.uint8), (30, 42),
                            interpolation=cv2.INTER_NEAREST) for i in idx]
        tiles += [np.zeros((42, 30), np.uint8)] * (8 - len(tiles))
        gap = np.full((42, 14), 60, np.uint8)
        parts = [np.full((42, 70), 40, np.uint8)]
        for t in tiles:
            parts += [t, gap]
        row = np.hstack(parts)
        cv2.putText(row, f"{c} n={int((lab == c).sum())}", (2, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.38, 255, 1)
        rows.append(np.vstack([row, np.full((8, row.shape[1]), 60, np.uint8)]))
    cv2.imwrite(str(work / "clusters.png"), np.vstack(rows))
    np.save(work / "centroids.npy", cent)
    print(f"{len(X)} glyphs in {k} clusters -> clusters.png")


def label(work, digits):
    work = Path(work)
    cent = np.load(work / "centroids.npy")
    assert len(digits) == len(cent), f"need {len(cent)} labels, got {len(digits)}"
    json.dump({"labels": list(digits)}, open(work / "labels.json", "w"))
    print("saved labels")


def on_screen(crop):
    hsv = cv2.cvtColor(sub(crop, LOGO), cv2.COLOR_BGR2HSV)
    return ((hsv[..., 0] >= 25) & (hsv[..., 0] <= 40) & (hsv[..., 1] > 120) & (hsv[..., 2] > 120)).mean() > 0.15


def classify(gs, cent, labels):
    s = ""
    for _, v, ar in gs:
        d = ((cent - np.append(v, ar)) ** 2).sum(1)
        s += labels[int(d.argmin())]
    return s.replace("-", "")


def colour(region):
    b, g, r = region.reshape(-1, 3).mean(0)
    hsv = cv2.cvtColor(np.uint8([[[b, g, r]]]), cv2.COLOR_BGR2HSV)[0, 0]
    if hsv[1] < 60:
        return "white" if hsv[2] > 170 else ("black" if hsv[2] < 70 else "grey")
    h = hsv[0]
    if h < 10 or h > 165:
        return "red"
    if 15 <= h <= 35:
        return "yellow"
    if 40 <= h <= 85:
        return "green"
    if 95 <= h <= 130:
        return "blue"
    return "other"


def caption_profile(crop):
    """Ink profile of the caption's first 48 px of text (the first word): a fingerprint of the caption type."""
    m = text_mask(sub(crop, CAPTION), dark_text=True).astype(np.float32)
    cols = m.mean(0)
    ink = np.where(cols > 0.02)[0]
    if len(ink) == 0:
        return None
    prof = cols[ink[0]:ink[0] + 48]
    prof = np.pad(prof, (0, 48 - len(prof)))
    return prof / (np.linalg.norm(prof) + 1e-6)


def timer_chip(crop, k):
    """Colour of the sin-bin chip on side k, or '' when there is no timer box (the black bar with a countdown)."""
    y0, y1 = CHIP[k][0], CHIP[k][1]
    x0 = CHIP[k][3] + 3
    box = cv2.cvtColor(sub(crop, (y0, y1, x0, x0 + 58)), cv2.COLOR_BGR2HSV)
    if (box[..., 2] < 60).mean() < 0.5 or (box[..., 2] > 170).mean() < 0.05:   # needs dark bar + white digits
        return ""
    chip = cv2.cvtColor(sub(crop, CHIP[k]), cv2.COLOR_BGR2HSV)
    sat = (chip[..., 1] > 120) & (chip[..., 2] > 120)
    if sat.mean() < 0.3:
        return ""
    red = (((chip[..., 0] < 10) | (chip[..., 0] > 165)) & sat).mean()
    yel = (((chip[..., 0] >= 18) & (chip[..., 0] <= 35)) & sat).mean()
    return "red" if red > 0.15 else ("yellow" if yel > 0.2 else "")


def clock_red(crop):
    """The clock box turns red once time is up (40:00+ / 80:00+): the next stoppage ends the half."""
    hsv = cv2.cvtColor(sub(crop, CLOCK), cv2.COLOR_BGR2HSV)
    return (((hsv[..., 0] < 10) | (hsv[..., 0] > 165)) & (hsv[..., 1] > 120) & (hsv[..., 2] > 100)).mean() > 0.4


def captions(work, pairs):
    """Name caption types from example seconds: pairs like '2700=PHASE,2042=REFEREE DECISION'."""
    work = Path(work)
    refs = {}
    for pr in pairs.split(","):
        sec, name = pr.split("=")
        prof = caption_profile(cv2.imread(str(work / "crops" / f"{int(sec):05d}.png")))
        refs.setdefault(name, []).append(prof.tolist())
    json.dump(refs, open(work / "captions.json", "w"))
    print(f"saved {len(refs)} caption types")


def read(work):
    work = Path(work)
    cent = np.load(work / "centroids.npy")
    labels = json.load(open(work / "labels.json"))["labels"]
    refs = json.load(open(work / "captions.json")) if (work / "captions.json").exists() else {}
    refs = {k: [np.array(v) for v in vs] for k, vs in refs.items()}
    out = []
    for p in sorted((work / "crops").glob("*.png")):
        sec = int(p.stem)
        crop = cv2.imread(str(p))
        row = dict(sec=sec, on=0, clock="", fra="", rsa="", time_up=0, chip_fra="", chip_rsa="",
                   caption="", cap_team="", phase="")
        if on_screen(crop):
            gs = glyph_sets(crop)
            row["on"] = 1
            c = classify(gs["clock"], cent, labels)
            row["clock"] = f"{c[:-2]}:{c[-2:]}" if len(c) >= 3 else ""
            row["fra"] = classify(gs["score0"], cent, labels)
            row["rsa"] = classify(gs["score1"], cent, labels)
            row["time_up"] = int(clock_red(crop))
            row["chip_fra"] = timer_chip(crop, 0)
            row["chip_rsa"] = timer_chip(crop, 1)
            prof = caption_profile(crop) if "caption" in gs else None
            if prof is not None:
                best, score = "other", 0.0
                for name, vs in refs.items():
                    sc = max(float(prof @ v) for v in vs)
                    if sc > score:
                        best, score = name, sc
                row["caption"] = best if score > 0.9 else "other"
                if row["caption"] == "PHASE":
                    digits = [g for g in gs["caption"] if g[0] > 75]       # skip the word, keep the number
                    row["phase"] = classify(digits, cent, labels)
                row["cap_team"] = colour(sub(crop, CAPTION_TEAM))
        out.append(row)
    with open(work / "board.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(out[0])); w.writeheader(); w.writerows(out)
    print(f"read {len(out)} seconds -> board.csv")


if __name__ == "__main__":
    cmd = sys.argv[1]
    {"dump": lambda: dump(sys.argv[2], sys.argv[3]), "glyphs": lambda: glyphs(sys.argv[2]),
     "label": lambda: label(sys.argv[2], sys.argv[3]), "read": lambda: read(sys.argv[2]),
     "captions": lambda: captions(sys.argv[2], sys.argv[3])}[cmd]()
