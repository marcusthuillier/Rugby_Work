# Game Prints

Poster-style prints (18x24 in, off-white paper) of a rugby match: every possession, top to bottom in match order, each drawn as a bar of
ground gained with one symbol for how it ended (try + conversion, goal, missed goal, kicked away, penalty
conceded, knock-on/error, turned over). Output is a print PDF, a PNG preview and an interactive HTML page
(hover a row for details; table view).

Nothing on a print is inferred. Events come from the World Rugby event feed, or from a hand log of the match
video that a person has checked.

## Two routes

**Matches with World Rugby positional data** (big Tests, Super Rugby): fully automatic.

    python build_print.py <world_rugby_match_id> --title "..." --tagline "..."

The feed doesn't record scrums or why a turnover happened. To fill those in from the video, see step 4 below
(`feed_gaps.py`).

**Matches without it**: log the match from the broadcast video, then build the print from the log.

1. Download the video (yt-dlp with a JS runtime, e.g. deno) to a scratch folder.
2. Read the scoreboard once per second:

        python video_tools/scoreboard.py dump <video> <work>
        python video_tools/scoreboard.py glyphs <work>       # look at clusters.png, then:
        python video_tools/scoreboard.py label <work> "<one char per cluster, '-' for junk>"
        python video_tools/scoreboard.py captions <work> "sec=PHASE,sec=ADVANTAGE,..."
        python video_tools/scoreboard.py read <work>
        python video_tools/board_events.py <work>

   This gives exact match clock, score changes, phase counts (and whose phases), advantage (and to whom),
   referee decisions (team + reason), TMO reviews, clock stops and **replay windows**. The pixel boxes are for
   the 2026 Nations Championship graphics package; another broadcaster needs new boxes.
3. Log events by hand from frame sheets into `video_logs/<match>_events_v2.csv` (schema in the file header),
   using the board events as the backbone and `video_tools/dense_sheets.py` for close-ups of set pieces and
   kicks. Skip rows inside replay windows.
4. Every ~10 match minutes, put the doubtful moments into a doubts JSON and build a review page:

        python video_tools/make_review_page.py <video> <doubts.json> review/<name> --yt <youtube_id>

   Open `review/<name>/review.html`, pick an answer per moment (the recommendation is pre-selected), press
   **Copy answers** and paste them back. For feed matches, `video_tools/feed_gaps.py` writes the doubts JSON
   automatically (only the gaps the feed can't explain).
   Commentary helps settle calls the frames can't (knock-on vs penalty, held up, advantage pulled back).
   Download the audio track (yt-dlp `-f 140`), then:

        python video_tools/commentary.py transcribe <audio.m4a> video_logs/<match>_commentary.csv
        python video_tools/commentary.py around video_logs/<match>_commentary.csv <video_second>

   (faster-whisper, CPU; about 30 min for a full match. Commentators speculate: use it as evidence with the
   frames, not as the record.)
5. Check the log against the official totals as it grows:

        python video_tools/check_totals.py video_logs/<log>.csv <team_stats.csv>

6. Convert and draw:

        python video_tools/video_to_timeline.py video_logs/<log>.csv <official_match_dir> <cache_id>
        python build_print.py <cache_id> --title "..." --tagline "..."

## Folders

| Path | What |
|---|---|
| `build_print.py` | The print renderer (PDF/PNG/HTML) |
| `video_tools/` | Video logging tools (scoreboard reader, replay/event extraction, review page, totals check, close-up strips, feed gaps, log converter) |
| `video_logs/` | Hand logs and doubts files. `_events.csv` = first pass (full match, unchecked); `_events_v2.csv` = second pass with user-confirmed doubts (in progress) |
| `review/` | Generated review pages (local only: they contain broadcast frames, don't publish) |
| `cache/` | World Rugby API responses and converted video logs |
| `output/` | Finished prints |

## Known limits

- Positions in video logs are hand estimates from pitch markings (about ±10 m). An automatic pitch-line reader
  was tried and dropped: this broadcast's main camera looks down the pitch, so the cross-field lines aren't
  usable without modelling each camera angle (the abandoned CV route).
- Sin-bin chips on the scoreboard are a cross-check only; cards come from the official timeline.
- The red clock box means time is up (40:00+/80:00+), not a penalty.
