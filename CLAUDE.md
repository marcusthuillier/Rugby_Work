# Rugby_Work

Active areas: `Articles/`, `Betting Model/`, `ELOR/`, `Player Impact Model/`, `rugby_data/` (collection pipeline feeding the models above). `World Rugby/` is reference PDFs only, not code.

`archive/Reinforcement Learning/` is **abandoned**. It's a CV/tracking pipeline (video → frame extraction → YOLO player/ball detection → homography → RL tactical model) that never worked. Don't propose enhancements, integrations, or new models that depend on it — e.g. bridging tracked player positions to stats, or expected-try models from tracking data. Future modeling ideas should build on the stats-based side instead: Elo enhancements, betting model enhancements, player impact/plus-minus models from box-score and roster data.

## Planned reorg (not started)
User eventually wants: clearer folder names, dedup of leftover files (e.g. `ELOR/Datasets` has several overlapping fixture CSVs — `fixtures.csv`, `fixtures_api.csv`, `fixtures_backup.csv`, `fixtures_pre_github_merge.csv` — that look like merge leftovers), an archive location for the RL work rather than deletion, and a consistent `data/` + `code/` split per subproject with its own README.

Don't start this reorg unprompted — user explicitly said to discuss it later. Wait for them to raise it before proposing a concrete folder layout or moving files.
