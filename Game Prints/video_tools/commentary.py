"""Transcribe the broadcast commentary and look up what was said around a moment.

    python commentary.py transcribe <audio> <out.csv> [--model small.en]
        word-level timestamps (video seconds) via faster-whisper, CPU int8. One row per segment:
        start, end, text.
    python commentary.py around <transcript.csv> <vt> [--before 8] [--after 20]
        print the commentary from vt-before to vt+after.
    python commentary.py keywords <transcript.csv> <out.csv>
        every mention of a refereeing keyword (penalty, knock on, held up, advantage, scrum, mark, free kick,
        dead, 50:22, card, TMO, try...) with its video second: a backbone for checking the log.

The transcript is in video time, so it lines up with the frame sheets and the scoreboard readout directly.
Commentary lags the action by a second or two, and commentators sometimes speculate; treat it as evidence
alongside the frames, not as the record.
"""
import csv
import re
import sys

KEYWORDS = ["penalty", "penalised", "knock on", "knocked on", "knock-on", "forward pass", "held up",
            "advantage", "scrum", "free kick", "mark", "dead", "in-goal", "in goal", "touch", "50-22", "fifty-22",
            "yellow", "red card", "sin bin", "tmo", "try", "turnover", "jackal", "not releasing", "offside",
            "collapsing", "high tackle", "lineout", "drop-out", "drop out", "reset", "conversion", "kicks at goal"]


def load_audio(path, sr=16000):
    """Decode to 16 kHz mono float32 ourselves (faster-whisper's own decoder breaks on some PyAV versions)."""
    import av
    import numpy as np
    chunks = []
    with av.open(path) as c:
        rs = av.AudioResampler(format="s16", layout="mono", rate=sr)
        for frame in c.decode(audio=0):
            for f in rs.resample(frame):
                chunks.append(f.to_ndarray().reshape(-1))
    return np.concatenate(chunks).astype(np.float32) / 32768.0


def transcribe(audio, out, model="small.en"):
    from faster_whisper import WhisperModel
    m = WhisperModel(model, device="cpu", compute_type="int8")
    segs, info = m.transcribe(load_audio(audio), language="en", vad_filter=True, beam_size=1,
                              initial_prompt="Rugby union commentary, France v South Africa: Dupont, Lucu, "
                                             "Kolisi, Marx, Reinach, scrum, lineout, ruck, maul, TMO.")
    with open(out, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh); w.writerow(["start", "end", "text"])
        for s in segs:
            w.writerow([round(s.start, 1), round(s.end, 1), s.text.strip()])
            fh.flush()
            if int(s.start) % 300 < 5:
                print(f"{s.start / 60:.0f} min", flush=True)
    print("done")


def load(p):
    return [dict(start=float(r["start"]), end=float(r["end"]), text=r["text"])
            for r in csv.DictReader(open(p, encoding="utf-8"))]


def around(p, vt, before=8, after=20):
    out = [r for r in load(p) if r["end"] >= vt - before and r["start"] <= vt + after]
    return " ".join(f"[{r['start'] - vt:+.0f}s] {r['text']}" for r in out)


def keywords(p, out):
    rows = []
    for r in load(p):
        t = r["text"].lower()
        hits = [k for k in KEYWORDS if re.search(r"\b" + re.escape(k) + r"\b", t)]
        if hits:
            rows.append(dict(start=r["start"], hits="|".join(hits), text=r["text"]))
    with open(out, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=["start", "hits", "text"]); w.writeheader(); w.writerows(rows)
    print(f"{len(rows)} keyword segments -> {out}")


if __name__ == "__main__":
    a = sys.argv
    opt = lambda k, d: type(d)(a[a.index(k) + 1]) if k in a else d
    if a[1] == "transcribe":
        transcribe(a[2], a[3], opt("--model", "small.en"))
    elif a[1] == "around":
        print(around(a[2], float(a[3]), opt("--before", 8.0), opt("--after", 20.0)))
    elif a[1] == "keywords":
        keywords(a[2], a[3])
