"""Build a local review page for doubtful video-log events.

Usage:
    python make_review_page.py <video.mp4> <doubts.json> <out_dir> [--yt VIDEO_ID]

doubts.json: list of {id, vt, clock, q, options[, dense]}; options[0] is the recommendation.
dense=true gives 16 frames at 0.75 s (vt-2 to vt+9) for who-caught-it / who-won-it questions.
For each doubt, saves a strip of 8 frames (vt-12 s to vt+16 s) into out_dir and writes
out_dir/review.html: frames, options (recommendation pre-selected), a note box, and a
"Copy answers" button that puts a short text summary on the clipboard to paste back.
The page and frames stay local (broadcast footage: not for publishing).
"""
import argparse
import html
import json
from pathlib import Path

import cv2
import numpy as np


def strip(cap, vt, path, dense=False):
    """8 frames every 4 s (vt-12 to vt+16), or with dense=True 16 frames every 0.75 s (vt-2 to vt+9)."""
    tiles = []
    times = [vt - 2 + 0.75 * k for k in range(16)] if dense else [vt - 12 + 4 * k for k in range(8)]
    for t in times:
        t = max(t, 0)
        cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000)
        ok, f = cap.read()
        if not ok:
            f = np.zeros((360, 640, 3), np.uint8)
        f = cv2.resize(f, (480, 270))
        cv2.rectangle(f, (0, 0), (118, 30), (0, 0, 0), -1)
        cv2.putText(f, f"{t - vt:+.{1 if dense else 0}f}s", (6, 22), cv2.FONT_HERSHEY_SIMPLEX,
                    0.7, (0, 255, 255), 2)
        tiles.append(f)
    img = np.vstack([np.hstack(tiles[i:i + 4]) for i in range(0, len(tiles), 4)])
    cv2.imwrite(str(path), img, [cv2.IMWRITE_JPEG_QUALITY, 80])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("video"); ap.add_argument("doubts"); ap.add_argument("out_dir")
    ap.add_argument("--yt", default="")
    a = ap.parse_args()
    out = Path(a.out_dir); out.mkdir(parents=True, exist_ok=True)
    doubts = json.loads(Path(a.doubts).read_text(encoding="utf-8"))
    cap = cv2.VideoCapture(a.video)
    cards = []
    for d in doubts:
        img = f"doubt_{d['id']:02d}.jpg"
        strip(cap, d["vt"], out / img, d.get("dense", False))
        link = (f' · <a href="https://youtu.be/{a.yt}?t={max(int(d["vt"]) - 15, 0)}" target="_blank">'
                f'watch on YouTube</a>') if a.yt else ""
        opts = "".join(
            f'<label class="opt{" rec" if i == 0 else ""}"><input type="radio" name="d{d["id"]}" value="{i}"'
            f'{" checked" if i == 0 else ""}> <span>{chr(65 + i)}. {html.escape(o)}'
            f'{" <em>recommended</em>" if i == 0 else ""}</span></label>'
            for i, o in enumerate(d["options"]))
        cards.append(f"""<section class="card" data-id="{d['id']}">
<h2>#{d['id']} · match clock {html.escape(d['clock'])}{link}</h2>
<p class="q">{html.escape(d['q'])}</p>
<img src="{img}" alt="Frames around {html.escape(d['clock'])}">{('<p class="said"><b>Commentary:</b> ' + html.escape(d['said']) + '</p>') if d.get('said') else ''}
<div class="opts">{opts}
<label class="opt"><input type="radio" name="d{d['id']}" value="x"> <span>Other / not sure (write below)</span></label></div>
<textarea placeholder="Optional note"></textarea></section>""")
    page = f"""<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1"><title>Review doubts</title>
<style>
body{{margin:0;background:#121820;color:#F2F2F0;font-family:"Segoe UI",system-ui,sans-serif}}
main{{max-width:1000px;margin:0 auto;padding:24px 16px 120px}}
h1{{font-size:22px}} .card{{background:#1A222C;border:1px solid #2A3440;border-radius:8px;padding:16px;margin:18px 0}}
h2{{font-size:15px;color:#8A93A0;font-weight:600;margin:0 0 6px}} a{{color:#7CC4F2}}
.q{{font-size:17px;margin:4px 0 12px}} .said{{color:#C9CFD6;font-size:14px;line-height:1.5;margin:10px 0 0}} img{{width:100%;border-radius:4px;display:block}}
.opts{{display:grid;gap:6px;margin-top:12px}} .opt{{display:flex;gap:8px;align-items:flex-start;padding:8px 10px;
border:1px solid #2A3440;border-radius:6px;cursor:pointer}} .opt:has(input:checked){{border-color:#FFB81C;background:#241F12}}
em{{color:#FFB81C;font-style:normal;font-size:13px;margin-left:6px}}
textarea{{width:100%;box-sizing:border-box;margin-top:8px;background:#121820;color:#F2F2F0;border:1px solid #2A3440;
border-radius:6px;padding:8px;min-height:38px;font:inherit}}
.bar{{position:fixed;left:0;right:0;bottom:0;background:#0D1218;border-top:1px solid #2A3440;padding:12px;text-align:center}}
button{{background:#FFB81C;color:#121820;border:0;border-radius:6px;padding:10px 18px;font-weight:700;font-size:15px;cursor:pointer}}
#ok{{color:#8A93A0;margin-left:12px}}
</style></head><body><main>
<h1>{len(doubts)} moments to check</h1>
<p style="color:#8A93A0">Each strip runs from 12 s before the moment to 16 s after (close-up strips: 2 s before to 9 s after). My recommendation is pre-selected:
change it if it's wrong, then press <b>Copy answers</b> and paste the result into the chat.</p>
{''.join(cards)}</main>
<div class="bar"><button id="copy">Copy answers</button><span id="ok"></span></div>
<script>
document.getElementById('copy').onclick = async () => {{
  const lines = [...document.querySelectorAll('.card')].map(c => {{
    const v = c.querySelector('input:checked').value, n = c.querySelector('textarea').value.trim();
    return '#' + c.dataset.id + ': ' + (v === 'x' ? 'other' : String.fromCharCode(65 + +v)) + (n ? ' (' + n + ')' : '');
  }});
  const txt = lines.join('\\n');
  try {{ await navigator.clipboard.writeText(txt); document.getElementById('ok').textContent = 'Copied. Paste it into the chat.'; }}
  catch (e) {{ prompt('Copy this:', txt); }}
}};
</script></body></html>"""
    (out / "review.html").write_text(page, encoding="utf-8")
    print(f"Wrote {out / 'review.html'} ({len(doubts)} doubts)")


if __name__ == "__main__":
    main()
