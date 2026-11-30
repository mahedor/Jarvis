# followme/ — follow-me drone (Parrot ANAFI 4K)

The live follow-me loop: drone video → YOLOv8n person/vehicle detector (INT8 OpenVINO) → BoT-SORT tracker
(with camera-motion compensation, five settings tuned 11-27) → lock-on with OSNet re-ID → yaw/forward-back commands back to
the drone over Olympe. Laptop = brain, drone = body. Moved here from the laptop's `Downloads`
folder on 2026-11-19 so it lives with the rest of Jarvis.

**Status: flown on four days (real flights, not counting `--fake` runs).**
- **2026-10-29:** the first real flights with `live_follow.py` (drone A, INT8 detector, stock BoT-SORT): detector +
  tracker following, no re-ID yet (lock-on was built 11-10).
- **2026-11-15:** the first lock-on flight: follow, OSNet re-ID re-locks and the two-way spin search all ran on the real
  drone (`.pt` detector, re-lock 0.70).
- **2026-11-22:** drone B's first flights and the first two-drone flight, both drones from one laptop (look here / go
  there was not flown).
- **2026-11-28:** the first flight with the full decided setup (INT8 at 0.23 / 0.29, `botsort_tuned.yaml`, re-lock
  0.79, margin 0.05). The spin search turned past him without re-locking; the spin fix that followed (`0ee07ac`) has
  not flown yet.

Map position logged numbers but is not yet checked against reality. Every flight is listed in the flight log (below).
Nothing in `demo/` imports this folder.

## Files

| File | What it does |
|---|---|
| `live_follow.py` | The program you fly with: video, detector thread, keys, follow logic, logging |
| `lockon.py` | Lock-on: pick one person, keep a re-ID gallery (OSNet), re-lock only on a confident match |
| `replay.py` | Replay a recorded flight or any video through the flight program without flying (same settings, same decisions check); also the shared controller, target drawing and class names |
| `record.py` | Olympe connection, telemetry (incl. GPS), and the fake drone used by tests |
| `geo.py` | Map position: target box → ray → flat ground → meters north/east of takeoff |
| `drone_settings.py` | Same max tilt / rotation / climb speed on both drones: read, `--save` (drone A), `--apply`; live_follow applies `drone_profile.json` on connect |
| `botsort_tuned.yaml` | The tracker settings that fly (Michael 11-27): Ultralytics' `botsort.yaml` with only five values changed (high / new 0.40, low 0.05, match 0.90, buffer 60). Decision record `results/followme_tracker_settings_choice.json`; `live_follow.py` stops if the file differs from it |
| `flight_log.py` | The flight log: one row per flight in `~/follow_logs`, newest first, with the settings it flew under (drone, model + INT8, detector precision, cutoffs + source, tracker (+ tuned values), imgsz, re-ID + cutoff, pre-flight result) and what happened (duration, FOLLOW time, re-locks, spin searches, battery, video files, boxes.jsonl) → `flight_log.csv` + `flight_log.md`. The only flight list. Runs by itself at the end of every `live_follow.py` run; `python flight_log.py [--root DIR] [--copy-to DIR]` backfills |
| `flight_log_annotations.json` | What the flight log's runs did NOT record, each note with its source (Michael 11-27): drone corrections and what the chat history says about a run (model, cutoffs, tracker, re-ID, fake test or real flight, who was followed). Merged into the log on every regenerate, always marked "from chat history:" / "corrected ...; program logged: ..." |
| `lookhere.py` | Two drones: share a clicked ground spot (GPS); the other drone looks at it (V) or flies there (X) |
| `calibrate_camera.py` | Checkerboard video → `camera_calib.json` (optional; on standby) |
| `flight_decisions.json` | The settings that were actually decided (value, source, date). `live_follow.py` and `replay.py` check against it at startup and stop on any difference |
| `side_by_side.py` | Two videos side by side with label bars (name + time), for the talk: two run folders aligned by wall clock, two replays aligned by the flight's `t_s`, or any two videos. See Talk videos below |
| `time_trackers.py` | Laptop-CPU speed of the 15 tuned tracker setups + the flying `botsort_tuned.yaml` (tracker update only, on the flight detector's boxes cached once per frame; settings read from `results/followme_tracker_tuning_all_summary.json`). See Tracker speed below |
| `bytetrack_tuned.yaml`, `botsort_reid_cmc_tuned.yaml` | Comparison trackers (11-27, not decided): the fastest and slowest laptop-bench setups at their tuned settings, built as `time_trackers.py` builds them; fly only with `--off-decisions --label` (see Flight vs bench) |
| `flight_vs_bench.py` | Flight timings (`detector.csv`, follow.csv) vs the laptop bench JSON per tracker config, with a linear fit and predictions for every bench row. See Flight vs bench |
| `flight_plan_1128.txt` | Print copy of the 11-28 comparison flight plan |
| `blind_spot_check.py` | The dusk blind spot on flight `20261029_182029` (frames 3507-3879, every 6th) re-checked with today's flight detector: hits per model in gap_fps.py's region, per-frame JSON + a short clip. See Talk videos (Nov 28) |
| `progression.py` | The progression video (11-28): one flight replayed through each build stage (stock YOLOv8n -> VisDrone only -> flight model at 0.25 -> F1-max cutoffs -> INT8 -> tuned tracker), the same moment one stage after another, captioned with what each replay measured; `progression.json` holds the numbers. See Progression video (Nov 28) |
| `test_*.py` | 324 tests: logic on made-up inputs, full runs against the fake drone, the cutoffs recomputed from the sweeps' curves, `.pt` and INT8 (`test_cutoffs_evidence.py`), the re-lock cutoff checked against its evidence (`test_reid_evidence.py`), the re-lock margin checked against the lock-on settings sweep (`test_reid_margin_evidence.py`), replay running the flight program's settings (`test_replay.py`), the tuned tracker settings checked against their record and the sweep, and the detector precision read from the export (`test_live_follow.py`), the flight log + its annotations (`test_flight_log.py`), the tracker speed timer (`test_time_trackers.py`), the side-by-side videos on tiny synthetic clips (`test_side_by_side.py`), and the flight-vs-bench work: per-cycle timing, the comparison trackers and their construction, `flight_vs_bench.py` on synthetic flights, the flight plan's commands (`test_flight_vs_bench.py`), the blind-spot re-check: gap_fps.py's frames and region, the file-boundary mapping, the hit rule, stops (`test_blind_spot_check.py`), the progression video's stages: each passes replay's check with exactly its declared deviations and a label naming them, one change per stage, a full run on a fake-drone flight (`test_progression.py`) |

## Folders

- `weights/` — put `vd_mav_cl_s42_int8_openvino_model/` (the detector for flying AND replays, INT8 OpenVINO),
  `vd_mav_cl_s42.pt` (same detector unquantized; a replay with it is a deviation, `--off-decisions`) and
  `osnet_x0_25_msmt17.pt` (re-ID) here.
- `drone_profile.json` — the shared max tilt / rotation / climb / altitude / distance / gimbal settings, saved
  from drone A (11-22) and pushed to whichever drone connects. Committed so every clone flies the same.
  `lockon.py` looks in `weights/` first.
- Flight logs are **not** kept here: every run writes `~/follow_logs/<YYYYMMDD_HHMMSS>_<droneA|droneB>/` (with `drone.json`: name, serial, firmware; a `drone` column in follow.csv; `boxes.jsonl`: every box the program saw each frame; and `overlay_*.mp4`: the on-screen view with boxes and labels exactly as shown live — `--no-overlay-video` turns it off) (video chunks +
  `follow.csv`, 300+ MB per flight) in the WSL home, outside the repo and OneDrive. `--out` changes it.
- `~/follow_logs/flight_log.md` / `flight_log.csv` — the flight log (see Flight log below), rewritten at the end of
  every run.

## Setup (WSL, uv-managed venv `~/jarvis-follow`)

Michael's clone, as seen from WSL: `/mnt/c/Users/mahed/OneDrive/Documents/Jarvis/jarvis-lean` (branch
`followme-folder`); every command below runs from its `followme/` folder. (That clone also holds untracked `AGENTS.md`
and `followme/reid_speed.json`; leave them alone.)

```bash
source ~/jarvis-follow/bin/activate
# boxmot without its OpenCV downgrade, then the helpers it needs
uv pip install --no-deps boxmot==26.0.0
uv pip install gdown timm filterpy "rich>=15" click lapcpp pandas platformdirs pyarrow \
  scikit-learn threadpoolctl huggingface-hub tqdm typing-extensions
```

Check: `python -c "import lockon; e, n = lockon.make_embedder('osnet'); print(n)"` →
`re-ID: osnet_x0_25_msmt17`.

## Run

```bash
cd /mnt/c/Users/mahed/OneDrive/Documents/Jarvis/jarvis-lean/followme
source ~/jarvis-follow/bin/activate
python -m pytest -q test_live_follow.py test_lockon.py test_geo.py test_lookhere.py test_drone_settings.py test_cutoffs_evidence.py test_reid_evidence.py test_reid_margin_evidence.py test_replay.py test_flight_log.py test_time_trackers.py test_side_by_side.py test_flight_vs_bench.py test_blind_spot_check.py test_progression.py   # expect 324 passed
python live_follow.py                                                     # laptop on the drone's Wi-Fi (INT8 + OSNet by default)
python live_follow.py --fake --fake-detector                              # no drone: simulated drone + person (still needs OSNet)
python live_follow.py --search-mode pause --off-decisions --label "comparison search-mode pause"   # stop-and-look comparison run (11-28, not the default)
python3 flight_log.py --root ~/follow_logs --copy-to /mnt/c/Users/mahed/Downloads   # backfill the flight log, copy it where Windows sees it
```

## Replay (test without flying)

```bash
python replay.py --source ~/follow_logs/<YYYYMMDD_HHMMSS>_droneA       # a flight: replays its recorded lock, N and M
python replay.py --source clip.mp4 --lock-id 3                          # any video: lock onto replay track 3 (3@120 = from frame 120)
python replay.py --source clip.mp4 --window                             # click a box to lock, SPACE pause, Q quit
python replay.py --source ~/follow_logs/20261029_182029 --lock-id only@18s   # no boxes.jsonl: lock the only person in view at t = 18 s
```

- `--lock-id TID`, `TID@FRAME`, `TID@SECONDSs`: lock onto replay track TID the first time it is seen at / after that
  point. `only@SECONDSs` (or `only@FRAME`): the **only** person track in view then, a stand-in for clicking them on a
  flight with no `boxes.jsonl`. With several people in view it locks **nobody** (no biggest / nearest / most confident)
  and prints and saves their IDs, so you rerun with `TID@FRAME`; with nobody in view it waits for the first person.
  Where and on which track the lock landed is printed and saved in `replay_info.json` (`lock`).
- `--label 'cutoff 0.79'` (comparison runs, 11-27): a neutral caption on every frame of `replay.mp4`. With
  `--off-decisions` it takes the place of the red per-frame DEVIATION banner, but only if it names every deviating value
  (`--label comparison` with `--match-sim 0.79` stops). The deviation is still printed at the start and the end, saved in
  `replay_info.json` (`preflight`, plus `label` and `frame_caption`) and in commands.csv's `deviation` column.

Replay runs **what we fly** (Michael 11-26: "replay always matches whatever we're flying, unless I state explicitly
otherwise"): it has no settings of its own. Flags and defaults, detector, cutoffs, tracker, input size, re-ID,
match_sim, click-to-lock, `LOST_S` / `STALE_S` and the two-way 360° search (`SEARCH_YAW`, `SEARCH_S`) all come from `live_follow.py` / `lockon.py`,
and the same check against `flight_decisions.json` runs first: any difference **stops**; `--off-decisions` runs it with
a DEVIATION banner (printed at the start and the end, saved in `replay_info.json`, stamped on every frame of
`replay.mp4` and in a `deviation` column of `commands.csv`). Nothing locks by itself: the lock is the flight's
recorded click (placed on the replay track that overlaps the recorded target box, from `boxes.jsonl`), `--lock-id`, or
a window click. Re-locks after a loss are the replay's own re-ID. Output in `<source>/replay/` (`--out`):
`replay.mp4`, `commands.csv` (the commands it would send next to the flight's `flight_*` columns), `replay_info.json`.

Known offline deviations, printed on every run and saved in `replay_info.json`: no drone profile (no drone); commands
are not sent, so the picture keeps showing what the flight did; the spin search counts turn from the recorded
`drone_yaw_deg`, not from replay's own yaw (no yaw telemetry → ends on the `SEARCH_S` timeout), and its frames turn at
the speed the flight flew, so **replay cannot test the slower spin of 11-29** (it commands `SEARCH_YAW` 25%, but every
flight before 11-29 spun at 50%; on that footage it can test the re-lock cutoff only); detection runs on
every frame one at a time (live: background thread, newest frame), so `STALE_S` never fires and track IDs / re-ID
timing can differ; frames are the re-encoded mp4; only lock / N / mode are replayed from the operator, not look/go
or sticks; with `--search-mode pause` replay makes the same pause decisions but sees the flight's frames and yaw (a
flight flown without the pause kept spinning, so replay's "still" looks are spinning frames). Flights before 11-22 have no `boxes.jsonl` and need `--lock-id` or `--window`.

Keys (window focused): T take off · L land · SPACE hover + manual · Q quit (lands first) ·
W/S forward/back · A/D left/right · R/F up/down · Z/C turn · G/B camera up/down · 1/2/3 speed ·
M follow on/off · N new lock (forget target + re-ID gallery) · click a box to lock onto it ·
P point mode (overseer: next click shares a ground spot) · O share the tracked target continuously (overseer) ·
V look at the shared spot (keeps watching a shared target) · X go to it.

## Lock-on behavior (Michael 2026-11-20)

- **Nothing locks until you click a box** (person or vehicle). Lock-on runs in both modes, so clicking
  yourself in MANUAL starts your re-ID gallery right away; pressing **M** keeps the target and gallery.
  **N** forgets them. With no target, FOLLOW hovers and shows "NO TARGET (click someone)".
- If the target's track ID is lost, it searches and **only** takes a person back on a confident re-ID
  match against their own gallery. It never locks onto anyone new: no nearest-box guess, no automatic
  "biggest person" (`--auto-lock` exists only for the fake-drone test).
- **Search (Michael 2026-11-21):** only clean boxes are compared (confident, not tiny, not cut off by the
  frame edge, not overlapping another person — the same rule as gallery samples), and a refused track is
  looked at again every 2 s instead of being dropped after 3 quick checks. Cutoff stayed 0.70 then.
- **Cutoff (Michael 2026-11-29 13:09 PST): 0.70** (`lockon.MATCH_SIM`, read from `results/followme_reid_cutoff.json`):
  "Let's change the threshold down to 0.7 and let's spin slower." 0.70 from 11-14, 0.79 on 11-28 (Michael 2026-11-28
  13:14 PST), 0.70 again from 11-29; both earlier decisions stay in the record under `previous_decisions`. See the 11-29
  and 11-28 change log entries.
- **Margin (Michael 2026-11-27):** a match is accepted only if it also beats the runner-up by 0.05
  (`lockon.MARGIN`, read from `results/followme_reid_margin_choice.json`). See the 11-27 change log entry. Measured at
  cutoff 0.70, the cutoff that flies again from 11-29; flown at 0.79 on 11-28 without re-measurement (the record's
  `known_gap`, closed 11-29 and kept as history).
- **Gallery (Michael 2026-11-29 21:01 PST): the last 10 looks of the target, one per second at most**
  (`lockon.GALLERY_MAX` 10, `ADD_EVERY_S` 1.0; was 12). The talk slide said "12 looks = 12 seconds"; his words: "Let's
  say 10 bro come on it's not that deep", so the drone flies what the slide says. Decision `gallery_max`. 10 was not
  measured (the 11-27 sweep ran 1 / 3 / 5 / 8 / 12 / 20; 8 and 12 score within noise of each other). See the 11-29
  change log entry.
- **Spin search, no 2 s wait (Michael 2026-11-28 16:35 PST, "let's also drop the 2-second wait for spins"):** while
  the drone spins, a refused track is looked at again every 0.3 s (`RECHECK_S`) for as long as it is in view, instead
  of 3 quick looks then a 2 s wait (`RETRY_S`, still used while following / hovering). Decision `retry_during_search`
  = false in `flight_decisions.json`. A look counts when it is requested (11-28 race fix), so the 3 quick looks are 3
  different frames at least 0.3 s apart.
- **Spin speed (Michael 2026-11-29): `SEARCH_YAW` 25%, `SEARCH_S` 60 s.** "let's spin slower" (13:09 PST); asked how
  much, he chose "25% (~21°/s)" (~13:25 PST; the option: "Half speed: ~17 s per turn, ~3–3.7 s in view. Both turns
  ~34 s, so the 40 s search timeout goes to 60 s."). Was 50%, measured ~43 deg/s (Nov 22 and Nov 28 telemetry), ~1.4-1.85
  s in view per pass, and OSNet scored his spinning views 0.57-0.71 vs 0.80-0.84 still. **Untested:** that yaw scales
  linearly with % (~21 deg/s is half of ~43, not measured) and that turning slower raises his scores; nothing has flown
  at 25% yet. Decisions `search_yaw` = 25.0 and `search_s` = 60.0 in `flight_decisions.json`, checked at startup and in
  replay (replay commands the yaw and runs the timeout, but its frames are the flight's).
- **Stop-and-look (opt-in comparison mode, `--search-mode pause`, 11-28):** a new usable person mid-spin stops the spin
  (yaw 0, nothing else moves), the gimbal tilts to centre them vertically as in FOLLOW, and after 0.5 s
  (`SEARCH_SETTLE_S`) lock-on takes 3 fresh still looks; it re-locks (FOLLOW), or the spin resumes when they are refused,
  leave view or 2.0 s (`SEARCH_PAUSE_S`) pass. One pause per track ID per search; the gimbal stays where the pause left
  it. Shown as `SEARCH (paused: checking id N, 1.2/2.0 s)`. Not the default: it needs `--off-decisions` and a `--label`
  naming it (decision `search_mode` = spin). Both constants chosen 11-28, not measured.
- **Vehicles:** OSNet only knows people, so a lost vehicle is not re-acquired automatically; click it again.
  A vehicle re-ID model is a planned add-on. Follow distance is tuned for people.

## Two drones: look here / go there (Michael 2026-11-22, not yet flown)

Overseer (high drone) and worker (lower drone) each run `live_follow.py`, sharing clicked spots:

```bash
# one laptop (two programs):  --share-file /tmp/jarvis_spot.json on both
python live_follow.py --name droneA --share-file /tmp/jarvis_spot.json
python live_follow.py --name droneB --listen droneA --share-file /tmp/jarvis_spot.json --ip 192.168.53.1
# two laptops: --mqtt <broker host> instead of --share-file (topic jarvis/sensor/<name>/target)
```

On the overseer press **P** and click the ground spot. On the worker press **V** (hover, turn + tilt the camera to look
at it) or **X** (turn to face it, fly slowly at a fixed height, stop `STOP_M` = 6 m short; refuses spots more than
40 m away). Any movement key, SPACE or L takes control back. Needs a GPS fix and a true compass heading on both drones
(heading unverified on the ANAFI 4K); the ground is assumed flat.

## Flight log (Michael 11-27)

One place listing every real flight with the context it was filmed under, so a flight video can be watched knowing the
settings and situation. Nothing is filled in by hand: at the end of every `live_follow.py` run (after the logs are
closed and the drone has landed) `flight_log.update()` rescans the logs root and rewrites `flight_log.csv` and
`flight_log.md` there, newest first. If that fails (e.g. Excel has the csv open) it prints a warning with the backfill
command and the program exits normally. Backfill or refresh by hand: `python flight_log.py [--root DIR] [--rebuild]
[--copy-to DIR]`; on Michael's laptop:

```bash
cd /mnt/c/Users/mahed/OneDrive/Documents/Jarvis/jarvis-lean/followme
python3 flight_log.py --root ~/follow_logs --copy-to /mnt/c/Users/mahed/Downloads
```

`--copy-to DIR` also copies `flight_log.csv` and `flight_log.md` into DIR (which must already exist; a mistyped
folder stops with an error), so Windows can open them from Downloads. Edit typed notes in the copy under
`~/follow_logs`, not the Downloads copy: only that one is read back on regenerate.

- `precision`: the detector's precision as flown, from drone.json's `detector` record (since 11-27, e.g. `INT8 OpenVINO,
  static 384x640`); older runs say `INT8 (derived from the model path; precision not logged)` only when the recorded
  model path ends in `_int8_openvino_model`, otherwise **not logged**.
- Every field is read from the run's own `drone.json` and `follow.csv`; a field that version of `live_follow.py` did not
  record shows **not logged** (never guessed: e.g. the 11-15 / 11-22 flights show no model, because drone.json had no
  model field until aae2f0f). The md lists which drone.json fields exist since which commit.
- Times are measured from `t_s`, not frames / an assumed 30 fps. FOLLOW time = time in FOLLOW mode (and, in brackets,
  on target); re-locks = re-ID re-locks (`reacquired_reid` onsets); clicks / N use `replay.recorded_locks`' rule.
- spin searches = spin searches started: transitions into a `state` starting `SEARCH (spinning` (a run that starts
  mid-spin does not count it; since 11-28 a stop-and-look `SEARCH (paused ...` in between does not start a new one). boxes.jsonl = yes / no (every box per frame, logged since 0af1cfb). path = the run
  folder's full path (csv only).
- Fake-drone runs (`drone_nickname` "fake") are left out (`--include-fake` lists them).
- Notes (optional): a `notes.txt` in the run folder (column `notes.txt`), or type into the `notes` column of
  `flight_log.csv`; typed notes are kept on every regenerate, matched by run folder (also if the folder is deleted).
- Unchanged run folders come from a cache (`.flight_log_cache.json`), so the call at the end of a flight is fast.

### Annotations: what the program did not record (`flight_log_annotations.json`, Michael 11-27)

Runs from before a field was logged (all 31 runs up to 11-22 show model / cutoffs / tracker / preflight **not logged**)
or with a wrong recorded value get their context from `followme/flight_log_annotations.json`, committed next to
`flight_log.py` and merged on every regenerate (applied after the cache, so an edit shows on the next update). Michael's
rule: never guess; anything not recorded by the program says where it came from. Keyed by run folder:

```json
"20261122_153153_droneA": {
  "drone":   {"value": "droneB", "reason": "corrected 11-27: serial ... and firmware 1.8.2 are drone B's; ..."},
  "history": {"run": "...", "followed": "...", "model": "vd_mav_cl_s42.pt (not INT8): the command Claude gave (11-22 15:23 PST, seq 26900 ...)"}
}
```

- `drone` (a correction): the column shows `droneB (corrected 11-27: ...; program logged: droneA)`.
- `history` (what the chat history says): a note for a column the run left empty (`drone`, `model`, `precision`,
  `cutoffs`, `tracker`, `imgsz`, `re-ID`) shows there as `not logged; from chat history: <note>`; any other key (`run`,
  `followed`, `code edits`, ...), or a column the program did fill, goes in the `history` column (csv and md), which
  always starts `from chat history:`. A value the program logged is never overwritten.
- Every note cites its source: the chat date / time (Michael's local time: PDT on 10-29, PST from 11-01) and message
  number (`seq`), or a commit. A field the chat does not clearly cover for a run is left out, so it stays **not
  logged**. A key that matches no run folder, an unknown entry key, or a `drone` override without a reason is ignored
  with a `flight log WARNING` line; a missing or broken file never stops the log.

## Talk videos (Michael 11-27)

Both made on the laptop (WSL). Copy the results to Windows with `cp ~/talk_videos/*.mp4 /mnt/c/Users/mahed/Downloads/`.
`side_by_side.py` writes H.264 through ffmpeg when `ffmpeg` is on PATH (`which ffmpeg`; `sudo apt install ffmpeg`),
else OpenCV's mp4v (plays in VLC, maybe not in PowerPoint). Both print which encoder they used.

**Video 1: re-lock cutoff 0.70 vs 0.79 on the same flight.** The flight is `20261029_182029` (10-29 18:20, 8,670
frames: the flight both `results/followme_reid_replay_1029*.json` replays used, per their decision record
`results/followme_reid_cutoff.json`). Those replays ran the then-settings (`vd_mav_cl_s42.pt`, stock `botsort.yaml`,
lockon.py of 11-21 / 11-22). These commands run what flies today (INT8, 0.23 / 0.29, `botsort_tuned.yaml`, today's
search), so **the percentages are re-measured** and may differ from 54.6% / 39.3% (0.70) and 33.2% / 60.7% (0.79):
read them from each run's `replay_info.json` `summary`. Since 11-29 0.70 is what flies again (0.79 on 11-28), so the
**0.79** run is the deviation (`--off-decisions`); its label names it. (Michael 11-28: 0.70 vs 0.79 is not in the
talk; the commands stay correct for whoever runs them.) Lock: the flight has no `boxes.jsonl`, so `--lock-id only@18s` (the old replays' first lock was at t = 18.0 s);
track IDs are the same in both runs (the tracker doesn't depend on the cutoff), so both lock the same track.

```bash
cd /mnt/c/Users/mahed/OneDrive/Documents/Jarvis/jarvis-lean/followme
source ~/jarvis-follow/bin/activate
python replay.py --source ~/follow_logs/20261029_182029 --lock-id only@18s --label "cutoff 0.70" --out ~/talk_videos/reid_cutoff_070
python replay.py --source ~/follow_logs/20261029_182029 --lock-id only@18s --match-sim 0.79 --off-decisions --label "cutoff 0.79" --out ~/talk_videos/reid_cutoff_079
python side_by_side.py ~/talk_videos/reid_cutoff_070 ~/talk_videos/reid_cutoff_079 --out ~/talk_videos/reid_cutoff_070_vs_079.mp4
```

If a replay prints `NOTE: --lock-id only@18s: 2 people in view ...`, nothing was locked: rerun both with the
`--lock-id TID@FRAME` it suggests (check which one is you in that run's `replay.mp4`).

**Video 2: the 11-22 two-drone flight.** `20261122_162719_droneA` and `20261122_162740_droneB` (flown from one laptop, so
one clock; B started 21 s later). Default span: only while both record (`--span union` adds A's first 21 s with B's
side "not recording yet"); `--start S --duration S` cut a clip; `--offset S` nudges the right side by eye.

```bash
cd /mnt/c/Users/mahed/OneDrive/Documents/Jarvis/jarvis-lean/followme
source ~/jarvis-follow/bin/activate
python side_by_side.py ~/follow_logs/20261122_162719_droneA ~/follow_logs/20261122_162740_droneB --out ~/talk_videos/flight_1122_two_drones.mp4
```

How `side_by_side.py` aligns: a run folder's frames are its follow.csv rows (`video_file`, `frame_in_file`, `t_s`;
older logs without `frame_in_file`: counted per chunk), at start time + `t_s`. The start time is the folder name
(live_follow names the folder a few ms before `t_s` = 0; whole seconds, so up to 1 s early), refined to follow.csv's
modification time minus its last `t_s` when that lands within 2 s after the folder time (follow.csv is flushed on every
row; a copied folder loses its mtime and falls back to the name). Which one was used is printed per input. A replay
folder's frames are its commands.csv rows at the flight's `t_s` (labels from `replay_info.json`'s `--label`); any
other video runs on frame / fps. Each output frame (every 1/`--fps` s) shows each side's latest frame at or before that
time. Labels: `drone A` / `drone B` from the folder name, the replay's label, else the name; `--labels L R` overrides.

## Talk videos (Nov 28): R7, R8, R9 with today's flight settings

Three talk videos re-made with what flies today (INT8 export, cutoffs 0.23 / 0.29, imgsz 640, `botsort_tuned.yaml`,
OSNet at 0.70 (0.79 on 11-28 only), margin 0.05). Every replay that is not what flies is labelled and saved as a deviation. **The old
numbers have no evidence file (R7, R8) or used the old `.pt` at 0.25 (R9): present only what these runs save.**
Everything lands in `/mnt/c/Users/mahed/Downloads/talk_videos/` (Windows: `Downloads\talk_videos`). The flight
`20261029_182029` is read from its copy in `Downloads\jarvis_videos` (follow.csv + video_000..004.mp4).
`side_by_side.py` and `blind_spot_check.py` write H.264 when `ffmpeg` is installed in WSL, else mp4v (plays in VLC);
`replay.py`'s own `replay.mp4` is always mp4v.

1. `cd /mnt/c/Users/mahed/OneDrive/Documents/Jarvis/jarvis-lean/followme`
2. `source ~/jarvis-follow/bin/activate`
3. `git pull`
4. `which ffmpeg` (prints nothing = not installed; then step 5, else skip it)
5. `sudo apt install ffmpeg`
6. `python replay.py --source /mnt/c/Users/mahed/Downloads/jarvis_videos/20261029_182029 --lock-id only@18s --label "OSNet re-ID, cutoff 0.70" --out /mnt/c/Users/mahed/Downloads/talk_videos/r8_osnet_070`
7. `python replay.py --source /mnt/c/Users/mahed/Downloads/jarvis_videos/20261029_182029 --lock-id only@18s --reid hist --off-decisions --label "colour histogram re-ID (hist)" --out /mnt/c/Users/mahed/Downloads/talk_videos/r8_hist`
8. `python side_by_side.py /mnt/c/Users/mahed/Downloads/talk_videos/r8_hist /mnt/c/Users/mahed/Downloads/talk_videos/r8_osnet_070 --out /mnt/c/Users/mahed/Downloads/talk_videos/R8_histogram_vs_osnet.mp4`
9. `python blind_spot_check.py --run /mnt/c/Users/mahed/Downloads/jarvis_videos/20261029_182029 --also yolo11l=yolo11l.pt --out /mnt/c/Users/mahed/Downloads/talk_videos/r9_blind_spot`
10. `ls -d ~/recordings/2026102*` (find the Oct 25 record.py folder; below it is assumed to be `20261025_173214`, unverified: use the one this lists)
11. `python replay.py --source ~/recordings/20261025_173214 --lock-id only@0s --model yolov8n.pt --off-decisions --label "stock yolov8n.pt (FP32, INT8 False, cutoffs results/followme_cutoffs_balanced.json)" --out /mnt/c/Users/mahed/Downloads/talk_videos/r7_stock_yolov8n`
12. `python replay.py --source ~/recordings/20261025_173214 --lock-id only@0s --label "trained INT8 (flies today)" --out /mnt/c/Users/mahed/Downloads/talk_videos/r7_trained_int8`
13. `python side_by_side.py /mnt/c/Users/mahed/Downloads/talk_videos/r7_stock_yolov8n /mnt/c/Users/mahed/Downloads/talk_videos/r7_trained_int8 --labels "stock yolov8n" "trained INT8 (flies today)" --out /mnt/c/Users/mahed/Downloads/talk_videos/R7_stock_vs_trained.mp4`

Where each number is (nothing else is evidence):

- **R8, histogram vs OSNet (steps 6-8).** Each replay folder's `replay_info.json`: `lock_events` (every lock and re-ID
  re-lock with frame, flight time `t_s`, track IDs, similarity and the target box), `target_segments` (how long each
  track was followed, and how it started) and `summary`; the same list as text in `lock_events.txt`, and per frame in
  `commands.csv` (`target_id`, `lock_event`, `best_sim`, `target_x1..y2`). A replay cannot tell who is who: whether a
  re-lock landed on Michael or a stranger is checked by eye at that `t_s` in `R8_histogram_vs_osnet.mp4` (the old "191 s,
  dark-shirt stranger, ~100 s" story is not evidence). The histogram runs at the decided cutoff, 0.70 again since 11-29 (only the
  appearance model changes). Step 6 runs the same settings as Video 1's 0.70 side above (only the label and folder
  differ), so it can stand in for it. A step 6 / 7 run made on 11-28 (after 13:14 PST) or 11-29 before the change ran
  0.79, one made before 11-28 ran 0.70 (its `replay_info.json` `running` says which).
- **R9, blind spot (step 9).** `r9_blind_spot/blind_spot.json`: per model `summary.hits` / `of` (in how many of the 63
  frames a person box's centre is in Michael's region), `ms_median` / `fps` (this laptop), every frame's boxes, the
  flight's own recorded state on those frames, and gap_fps.py's 11-22 numbers under `previous` for reference
  (byte-exact copies in `results/followme_blind_spot_gap_fps*.json`, the script in `results/followme_blind_spot_gap_fps.py.txt`).
  Models: `flight detector (INT8, 0.23, tracked)` = live_follow's `Detector.process` on every frame from 3447 (2 s
  pre-roll) to 3879, counted on the 63 frames (what flies); `flight detector, no tracker` = model.predict at 0.23 (gap_fps's
  method with today's model and cutoff) plus `max_conf_in_region` per frame (how close a miss was, at conf 0.01); and
  `yolo11l (conf 0.25)` as gap_fps ran it (`yolo11l.pt` is in this folder; drop `--also ...` to skip it). The clip
  `blind_spot.mp4` shows the 63 frames at real speed (each held 6 frame times), one panel per model, region drawn,
  boxes whose centre is inside it green, a running "seen in N of M". Frame numbers are follow.csv's (= gap_fps's running
  index: 1800 frames per chunk); 3507 is `video_001.mp4` frame 1707 (t_s 121.7), 3879 is `video_002.mp4` frame 279
  (t_s 134.1). The old "1:59.8-2:12.7" matches neither t_s nor frame / 30, so quote t_s.
  Optional RF-DETR panel (needs the separate env gap_fps.py used; its activation command is not recorded here): in that
  env, from this folder, `python blind_spot_check.py --run /mnt/c/Users/mahed/Downloads/jarvis_videos/20261029_182029 --no-flight --also rfdetr=/mnt/c/Users/mahed/Downloads/rfdetr_final_best_total.pth --name rfdetr --out /mnt/c/Users/mahed/Downloads/talk_videos/r9_blind_spot`,
  then rerun step 9 with `--merge /mnt/c/Users/mahed/Downloads/talk_videos/r9_blind_spot/rfdetr.json` added.
- **R7, stock vs trained (steps 10-13).** Each replay's `replay_info.json` `summary`: `target_lost_pct` (FOLLOW frames
  from the first lock on that are not FOLLOWING), `person_track_ids` (distinct tracker IDs on people), `target_ids_used`,
  `det_ms_after_warmup` (model.track ms per frame on this laptop, mean / median / p95); definitions in
  `summary_definitions`. These are not the old numbers' definitions (the pre-11-26 replay re-locked onto the nearest
  person by itself and counted its target IDs), so compare only the two new runs. Stock yolov8n runs at its own F1-max
  cutoffs from the same sweep (entry `yolov8n`: 0.14 / 0.14), with the same tracker and lock rule; the label must name all
  four deviations (replay stops otherwise). `yolov8n.pt` is in this folder. A record.py folder has no recorded click,
  so `--lock-id only@0s` locks the first person who is alone in view (each run prints and saves where:
  `replay_info.json` `lock`). If a run prints `NOTE: ... people in view ... NOTHING was locked`, rerun that run with the
  `--lock-id TID@FRAME` it suggests; track IDs differ between the two models, so pick the same person by box position.

Time on a CPU laptop (estimates, not measured on Michael's laptop): steps 6 and 7 each ~5-15 min (8,670 frames; the
replay prints its fps and ETA), step 8 ~3-6 min, step 9 ~1-3 min (most of it YOLO11l on 66 frames), steps 11-12 depend
on the clip's length (stock yolov8n .pt is slower per frame than the INT8 export), step 13 a few minutes.

## Progression video (Nov 28)

One flight replayed through each stage of the build, one stage after another on the **same moment**, so the audience
sees each improvement. `progression.py` has no settings of its own: every stage is `replay.py` with a few flags (so
the same OSNet lock-on at the decided 0.70 / margin 0.05, search and click-to-lock in every stage), and stages 1-5
are decisions deviations, run with `--off-decisions` and a `--label` naming every deviating value (stamped on each
frame). Before any replay runs, every stage is checked with replay's own functions; a stage that would deviate in
anything other than its declared settings stops (so a later decision change can't make the video show something else).

| stage | detector | cutoffs | tracker | what it shows |
|---|---|---|---|---|
| 1 | `yolov8n.pt` (stock COCO) | 0.25 / 0.25 (command line) | stock `botsort.yaml` | where it started |
| 2 | `weights/vd_gray_s42.pt` (VisDrone only, the forgetting ablation's baseline) | 0.25 / 0.25 | `botsort.yaml` | close-range people missed |
| 2b (optional) | `weights/vd_coco_m_s42.pt` (VisDrone + 6.5k COCO) | 0.25 / 0.25 | `botsort.yaml` | COCO mixed back in |
| 3 | `weights/vd_mav_cl_s42.pt` (VisDrone + MAVREC + 13k COCO, FP32) | 0.25 / 0.25 | `botsort.yaml` | the flight model at the old default cutoff |
| 4 | same `.pt` | 0.24 / 0.28 (`results/followme_cutoffs_balanced.json`) | `botsort.yaml` | F1-max cutoffs |
| 5 | INT8 export | 0.23 / 0.29 (`results/followme_cutoffs_balanced_int8.json`) | `botsort.yaml` | INT8 speed |
| 6 | INT8 export | 0.23 / 0.29 | `botsort_tuned.yaml` | exactly what flies (no flags) |

Consecutive stages differ in one setting (4 -> 5: the INT8 export with its own cutoffs); `test_progression.py` checks
that, the labels and the deviations. `vd_gray_s42.pt` and `vd_coco_m_s42.pt` were copied 11-28 from Google Drive
`live_models/` (the folder the cutoff sweep's models and the flying `vd_mav_cl_s42.pt` come from; same file size as
the laptop's copy) into `followme/weights/` (sha256 `4d9a9816...7b64` and `dc36d23c...940d`). Stage 1 at 0.25, not
the F1-max 0.14 R7 used: 0.25 was live_follow's default until 11-26, so stages 1-3 share it and stage 4 shows the sweep.

The lock is the flight's recorded click (`boxes.jsonl`), placed in each stage on the replay track overlapping the
recorded target box; a detector that never boxes the target there never locks (printed, and the caption says
"no lock yet"). `--lock-id` is passed to every stage if given. Each replay runs from the flight's first frame to the
end of the clip (`--max-frames`), so the re-ID gallery builds up as in the flight. Outputs, in `--out`:
`stage_<id>_<slug>/` (each replay's own `replay.mp4`, `commands.csv`, `replay_info.json`; reused on a rerun when the
command matches and it covers the clip; `--force` reruns), `progression.mp4` (per stage a 2 s title card, then the
clip at the flight's own clock with a caption: stage, detector / cutoffs / tracker, and what it measured in this clip;
a summary card at the end) and `progression.json` (every number the captions show, `clip_definitions`, and each
replay's `summary` for the whole replay). H.264 if `ffmpeg` is installed in WSL, else mp4v.

1. `cd /mnt/c/Users/mahed/OneDrive/Documents/Jarvis/jarvis-lean/followme`
2. `source ~/jarvis-follow/bin/activate`
3. `git pull`
4. `ls -d ~/follow_logs/20261128_*` (tonight's flights; the first real one is used below as `20261128_HHMMSS_droneA`: put its name in steps 5-7)
5. `python progression.py --source ~/follow_logs/20261128_HHMMSS_droneA --timeline` (seconds, no model: per 5 s, people in view, the target's box height, mode / state, clicks, N, re-locks, from the flight's own logs; prints a suggested `--start`: 5 s before the first moment after the lock with 2+ people in view)
6. `python progression.py --source ~/follow_logs/20261128_HHMMSS_droneA --start 60 --duration 25 --out /mnt/c/Users/mahed/Downloads/talk_videos/progression` (put the start you want from step 5; leave `--start` out to use the suggestion. It checks all six stages first, then runs six replays, then writes the video)
7. Optional, with stage 2b: the same command plus `--stages 1,2,2b,3,4,5,6` (reuses stages 1-6, runs only 2b, re-renders). Another moment that ends no later: add `--render-only` with the new `--start` (no replay rerun).

Time (estimate, not measured on the laptop): each replay runs every frame from the flight's start to the clip's end;
from the 11-28 R7 runs (model.track 47 ms per frame for a `.pt`, 22 ms INT8 on the laptop) roughly 2 min of replay
per flight minute for each `.pt` stage (1-4) and ~1 min for each INT8 stage (5-6): about 10 min per flight minute up
to the clip's end for all six, plus ~1-2 min for the video. Each replay prints its fps and ETA. Disk: each
`replay.mp4` is ~30 KB per frame (mp4v), so ~1 GB per 6 stages x 3 min.

## Tracker speed (laptop CPU, Michael 11-27)

FPS of the 15 tracker setups of the 11-27 Colab tuning, each at its tuned settings, measured on Michael's laptop
(Ryzen 7 7735HS, CPU only: his rule, talk speed numbers come only from there), to show next to their tuned HOTA.

```bash
source ~/jarvis-follow/bin/activate
cd /mnt/c/Users/mahed/OneDrive/Documents/Jarvis/jarvis-lean/followme && python time_trackers.py
python time_trackers.py --save ../results/followme_tracker_speed.json      # also keep a copy in results/
python time_trackers.py --video ~/follow_logs/<run>/video_000.mp4 --frames 600 --start 300
```

- Frames: the newest real flight's clean `video_*.mp4` under `~/follow_logs` (never `overlay_*.mp4`, never a fake-drone
  run), or `--video` (file or run folder); the first `--frames` (600) after `--start`.
- Detector: the flight detector exactly as `live_follow.py` resolves it (`resolve_detection`: INT8 export + its F1-max
  cutoffs, stops if missing; `Detector`'s model and arguments: imgsz 640, conf = the lower cutoff), run **once** per
  frame; the boxes are cached in memory and every setup gets the same boxes on the same frames.
- Setups and settings: the 15 labels of `results/followme_tracker_tuning_all_summary.json` (byte-exact from Drive
  `jarvis_det/tracker_tuning_all_vd_mav_cl_s42_summary.json`, written by `tracker_tuning_all.py`), each built the way
  that script built it (the tracker's Ultralytics YAML + `with_reid` / `gmc_method` / re-ID model `yolo26n-cls.pt` on
  box crops) plus that setup's `chosen.settings_changed`. All six trackers are Ultralytics built-ins (ByteTrack,
  BoT-SORT, OC-SORT, Deep OC-SORT, FastTrack, TrackTrack; tuned under 8.4.184, whose tracker YAMLs and code equal
  8.4.216's); boxmot is not used. Every summary row uses its `chosen` block, so the summary's BoT-SORT + CMC row
  is timed at match 0.95 (beside its val HOTA 0.2788).
- 16th row, `BoT-SORT + CMC (flies)`, right after it: `botsort_tuned.yaml` exactly as `live_follow.resolve_tracker`
  resolves it (stops if the file differs from its decision record; match 0.90), every key of the file passed to the
  tracker; its val HOTA (0.2776) is read from `results/followme_tracker_settings_choice.json`.
- Timing: `time.perf_counter` around `tracker.update(boxes, frame)` only, which includes camera-motion compensation and
  the re-ID encoder (forced to the CPU) where the setup has them. Fresh tracker per setup; the first 20 frames
  (`--warmup`) run untimed. Per setup: mean ms/frame, p95 ms, FPS = 1000 / mean; the detector's ms for reference.
- Output: a 16-row table (with each setup's tuned val HOTA from the summary), `~/follow_logs/tracker_speed_<YYYYMMDD_HHMMSS>.json`
  (CPU model from `/proc/cpuinfo`, thread counts, library versions, video, detector, every row), and a copy at `--save`.
  If `yolo26n-cls.pt` is not in `weights/`, it says so and Ultralytics downloads it there (5.5 MB) when the first re-ID
  setup is built. A setup that cannot be built or fails mid-run prints its error in its row; the others still run.
  Expect roughly 5-10 minutes for 600 frames (most of it the six re-ID setups; more boxes per frame = slower).

## Flight vs bench (Michael 11-27)

Goal: learn how `time_trackers.py`'s laptop bench (tracker.update only, cached boxes) translates into flight speed, so a
later bench run predicts flight FPS. Fly three trackers under the same conditions, then fit flight ms against bench ms.

What every flight logs since 11-27 (`live_follow.py`): `detector.csv` in the run folder, one row per detector cycle:
`box_age_ms` (frame arrival -> boxes published), `cycle_ms` (result to result; 1000 / it = detector FPS), `busy_ms`
(model.track + lock-on re-ID), `idle_ms`, `queue_ms`, `det_ms` (model.track), Ultralytics' `pre_ms` / `infer_ms` /
`post_ms`, `track_ms` (tracker.update alone: the call the bench times, via a pass-through timer on the tracker
Ultralytics built; empty on cycle 1), `embed_ms`, `n_boxes`. follow.csv adds `det_n` / `track_ms` (which cycle each frame
row used); loop FPS = follow.csv rows per second. drone.json adds `tracker.bench_setup` (its bench row),
`tracker_runtime` (what Ultralytics built: tracker class, re-ID encoder and its device), `label` and `comparison`. The
flight log gains `comparison` and `timing` columns. Before 11-27 there was only follow.csv's per-frame `det_ms` (the last
model.track time, repeated until the next result) and `det_age_ms`: no cycle count, no tracker time.

Comparison trackers (not decided; each = the installed Ultralytics stock yaml + the grid switches + that row's
`chosen.settings_changed` from `results/followme_tracker_tuning_all_summary.json`, exactly `time_trackers.py`'s
construction; `live_follow.resolve_tracker` stops if a file differs):

| file | bench row | laptop bench (11-27, 7735HS) |
|---|---|---|
| `bytetrack_tuned.yaml` | `bytetrack` | 0.44 ms (fastest) |
| `botsort_tuned.yaml` (what flies) | `BoT-SORT + CMC (flies)` | 6.22 ms |
| `botsort_reid_cmc_tuned.yaml` | `botsort\|reid+\|gmc+` | 25.02 ms (slowest) |

Not TrackTrack + re-ID + CMC (22.36 ms): inside `model.track` TrackTrack also runs a second, looser NMS on every frame
(track-aware initialization), which the bench's `tracker.update` call does not include, so its flight time would not be
comparable with its bench number; BoT-SORT + re-ID + CMC is the slower row anyway. Flying a comparison tracker needs
`--off-decisions` and `--label` naming the file (else STOP); `--label` must name every deviating value, as in replay. The
re-ID tracker needs `weights/yolo26n-cls.pt` on disk (STOP otherwise: no internet on the drone's Wi-Fi).

### Flight plan 11-28 (print copy: `flight_plan_1128.txt`)

- Same drone, same spot in the front yard, same take-off point, ~3 m up, gimbal level-ish, the same slow walking loop.
  Each config: take off, click yourself, M (FOLLOW), walk 3-5 min, land. Only airborne cycles count.
- Laptop: the same power state for all three flights AND the bench run afterwards (plugged in, same Windows power mode),
  nothing else running. Laptop power changes CPU speed more than anything here.
- Battery: one ANAFI battery may cover all three, but FOLLOW is refused under 25 %; swap if it reads under 40 % before
  the next flight. The drone's battery does not change laptop timings.
- Re-ID flight: more CPU load, so older boxes and later reactions. Default `--max-speed` 20; if the view stutters or
  `STALE -> HOVER` shows, SPACE (hover) and L (land). Detections older than 0.6 s make it hover by itself.

Tonight at home (internet; the fake runs use the real detector and trackers on the fake video, no drone):

```bash
cd /mnt/c/Users/mahed/OneDrive/Documents/Jarvis/jarvis-lean/followme
source ~/jarvis-follow/bin/activate
git pull
python -c "from ultralytics import YOLO; YOLO('weights/yolo26n-cls.pt')"
python live_follow.py --fake --tracker bytetrack_tuned.yaml --off-decisions --label "comparison bytetrack_tuned.yaml" --seconds 20
python live_follow.py --fake --tracker botsort_reid_cmc_tuned.yaml --off-decisions --label "comparison botsort_reid_cmc_tuned.yaml" --seconds 20
```

In the yard (laptop on the drone's Wi-Fi), one run per config:

```bash
cd /mnt/c/Users/mahed/OneDrive/Documents/Jarvis/jarvis-lean/followme
source ~/jarvis-follow/bin/activate
python live_follow.py --label "comparison botsort_tuned.yaml"
python live_follow.py --tracker bytetrack_tuned.yaml --off-decisions --label "comparison bytetrack_tuned.yaml"
python live_follow.py --tracker botsort_reid_cmc_tuned.yaml --off-decisions --label "comparison botsort_reid_cmc_tuned.yaml"
```

Back home, same laptop power state: bench all 16 setups on the newest flight's footage (skipping the first 20 s), then
compare:

```bash
cd /mnt/c/Users/mahed/OneDrive/Documents/Jarvis/jarvis-lean/followme
source ~/jarvis-follow/bin/activate
python time_trackers.py --start 600
python flight_vs_bench.py --since 20261128 --labelled-only --save ~/follow_logs/flight_vs_bench_1128.json
python3 flight_log.py --root ~/follow_logs --copy-to /mnt/c/Users/mahed/Downloads
```

`flight_vs_bench.py` (stdlib only) reads each run's drone.json / detector.csv / follow.csv and the bench JSON (`--bench`,
else the newest `~/follow_logs/tracker_speed_*.json`, else `results/followme_tracker_speed.json`), matches each flight to
its bench row by `tracker.bench_setup` (and checks the flight's tracker settings contain the row's), skips the first 20
cycles of each run (the bench's warm-up) and non-airborne cycles, and prints per config: bench ms, flight track ms (mean,
p95), cycle ms and detector FPS, busy ms, inference ms, box age, loop FPS, boxes per cycle. With two or more configs it
fits `y = a + b x bench_ms` for track ms, cycle ms and loop FPS, prints the residuals (two points: exact, nothing checks
it; three: a rough fit), and applies the lines to every bench row, starring extrapolations. Skipped runs are listed with
the reason (no detector.csv, fake, no bench row, settings differ).

## Change log

- **2026-11-29 (Michael, 21:01 PST): re-ID gallery 12 -> 10 looks (`lockon.GALLERY_MAX`).** On the talk slide's
  "12 looks, one per second = 12 seconds" his words were: "Let's say 10 bro come on it's not that deep". So the slide
  says 10 and, to keep the talk true, the drone flies 10 (decided with his request; he can revert). **10 was not
  measured:** the 11-27 lock-on settings sweep (`results/followme_lockon_settings_sweep_summary.json`,
  `one_at_a_time_from_current.G`, check half, margin 0.05, cutoff 0.70) ran GALLERY_MAX 1 / 3 / 5 / 8 / 12 / 20: right
  re-locks 0.6958 / 0.725 / 0.725 / 0.7333 / 0.725 / 0.725, wrong re-locks with the target present 0.025 / 0.025 /
  0.025 / 0.0208 / 0.0167 / 0.0167. 10 lies between 8 and 12, which are 2 and 1 trials of 240 apart. New decision
  `gallery_max` = 10 in `flight_decisions.json` (`skip_with` [] like `reid_margin`: no flag, FollowLogic's
  `TargetLock` runs `lockon.GALLERY_MAX` live and in replay); `running_settings` reports it, so the startup check
  stops if `lockon.GALLERY_MAX` is changed without a new decision, and `drone.json` `running` records it (the flight log
  shows it under other settings). The re-lock margin was measured at 12: `results/followme_reid_margin_choice.json`
  gets an **open** `gallery_gap` (measured 12, flown 10 from 2026-11-29, with the 8 and 12 rows), and
  `test_reid_margin_evidence.py` asserts it (measured G 12, flown = lockon's 10, 10 absent from the sweep). Tests: 1 new
  in `test_live_follow.py` (the decision, checked in every mode), 1 in `test_reid_margin_evidence.py` (the gap);
  decision, preflight and replay assertions extended. 324 in all.
- **2026-11-29 (Michael, 13:09 / ~13:25 PST): slower spin search, `SEARCH_YAW` 50 -> 25%, `SEARCH_S` 40 -> 60 s.**
  His words: "Let's change the threshold down to 0.7 and let's spin slower." Asked how much slower, he answered
  "25% (~21°/s)"; the option text was "Half speed: ~17 s per turn, ~3–3.7 s in view. Both turns ~34 s, so the 40 s
  search timeout goes to 60 s." Background: at 50% the drone turned ~43 deg/s (Nov 22 and Nov 28 telemetry), so he was
  in view ~1.4-1.85 s per pass, and OSNet scored his spinning views 0.57-0.71 vs 0.80-0.84 still. **Untested:** that
  yaw scales linearly with % and that slower turning raises his scores (nothing has flown at 25%). New decisions
  `search_yaw` = 25.0 and `search_s` = 60.0 in `flight_decisions.json`; `running_settings` now reports both, so the
  startup check stops on `--search-yaw` / `--search-s` that differ (unless `--off-decisions`) and `drone.json`
  `running` records them (the flight log shows them under other settings). `skip_with` is empty for both, like
  `search_deg` / `search_both_ways`: replay's FollowLogic commands the yaw (commands.csv) and gives up after `SEARCH_S`
  of spinning on the recorded clock, so it shares the decision. But **replay cannot test the slower spin**: its frames
  and `drone_yaw_deg` are the flight's (every flight before 11-29 spun at 50%); new `replay.OFFLINE_DEVIATIONS` line.
  On old footage replay can test the 0.70 cutoff only. Tests: 2 new in `test_live_follow.py` (the decisions and the
  check in every mode; the default spin is 25% and times out after 60 s), 1 in `test_replay.py`; decision and preflight
  assertions extended. 322 in all.
- **2026-11-29 (Michael, 13:09 PST): re-lock cutoff 0.79 -> 0.70 for flights (and therefore replay).** His words:
  "Let's change the threshold down to 0.7 and let's spin slower." (just before: "So you're telling me things would
  have gotten caught with the 0.7 threshold?"). Reason, from the 11-28 flight `20261128_161128_droneA` (follow.csv
  `best_sim`; **from flight follow.csv, not committed, no evidence file**): every spinning pass of him scored below
  0.79; the best look per spin search was 0.687 (frames 3103-3600), 0.714 (frames 4360-4863, one track, 168.26 s) and
  0.710 (frames 5912-6412, 4-6 tracks, ~212.5 s). At 0.70 two of the three would have had a passing look (by a hair;
  the margin was not checked), at 0.79 none. Cost (re-ID benchmark, already in the record): a single stranger look
  passes 8.1% at 0.70 vs 0.97% at 0.79; returning-target looks 87% vs 62%. `results/followme_reid_cutoff.json` now
  holds `match_sim` 0.70 with his words and these numbers under `evidence.flight_1128` (`file: null`, like
  `replay_nov27_code`); the 0.79 decision of 11-28 moves to `previous_decisions` beside the 11-21 0.70 one. Not in the
  talk (`in_talk` false). `flight_decisions.json` `match_sim` = 0.70, so a flight or replay at 0.79 now needs
  `--off-decisions`. **The margin's known gap is closed:** the margin 0.05 was measured at 0.70, flown at 0.79 only
  2026-11-28 to 2026-11-29; from 11-29 the flown cutoff equals the measured one.
  `results/followme_reid_margin_choice.json` keeps `known_gap` as closed history (`status`, `until`, `closed`), and
  `test_reid_margin_evidence.py` asserts again that the margin was measured at the cutoff that flies. Talk-video
  commands above updated (the 0.79 side is the deviation again; R8 step 6 is `r8_osnet_070`). The slower spin ("let's spin slower") is its own
  entry. Tests: `test_reid_evidence.py` (3 new: the two history entries, the cost quote, the unfiled flight
  scores), `test_reid_margin_evidence.py` (gap closed), deviation strings in `test_live_follow.py` / `test_replay.py` /
  `test_progression.py`: 319 in all.
- **2026-11-28 (Michael, 16:29 / 16:35 / 16:39 PST): spin search after the 11-28 flight diagnosis.** That flight's
  logs: on every spinning pass he was detected and tracked (~1.4-1.85 s in view per pass at ~43 deg/s) but OSNet scored
  him 0.57-0.71, below 0.79; still views after the spin scored 0.80-0.84 and every re-lock came in the post-spin hover.
  - **Race fix (default).** The detector thread asked lock-on for the next cycle's crops before the main loop had
    applied the previous vector, so pairs ~50 ms apart on nearly the same image both counted toward the 3 quick checks
    (detector.csv cycles 2986/2987, 4196/4197). `lockon.wants_embedding` now records the look (count + time, pending)
    when it asks; `update` applies the vector once without recounting. `TargetLock` has a lock (`RLock`) because both
    threads now write `checked`; follow.csv's `best_sim` reads it via `best_checked_sim()`.
  - **No RETRY_S wait while spinning (default, decided).** "let's also drop the 2-second wait for spins": FollowLogic
    sets `lock.retry_wait = False` in the spinning (and paused) state, so a refused track is rechecked every
    `RECHECK_S` 0.3 s while in view; following / hovering / MANUAL keep `RETRY_S` 2.0 (unchanged). New decision
    `retry_during_search` = false (`live_follow.RETRY_DURING_SEARCH`), checked at startup.
  - **Stop-and-look (opt-in, `--search-mode pause`).** See Lock-on behavior. New decision `search_mode` = spin, so
    pause is a deviation that also needs a `--label` naming it (`live_follow.search_mode_problem`, like the comparison
    trackers); replay shares the flag. `SEARCH_PAUSE_S` 2.0, `SEARCH_SETTLE_S` 0.5 (chosen 11-28, not measured).
    `SEARCH_S` now counts spinning time only (the deadline moves out by the time spent paused). turned_deg keeps
    counting real telemetry rotation, also while paused. While paused the gimbal tilts to centre the candidate
    (replay.Controller's gimbal_delta through FOLLOW's gimbal path; left where it is when the pause ends).
    `flight_log.spin_searches` treats `SEARCH (paused` as inside the same search. New `replay.OFFLINE_DEVIATIONS` line.
  - Not changed: match_sim 0.79, margin 0.05, RETRY_S outside the spin, the controller / distance code. Tests: 22 new
    (5 in `test_lockon.py`, 16 in `test_live_follow.py`, 1 in `test_flight_log.py`): 316 in all.
- **2026-11-28 (Michael, 16:06 PST): progression video.** New `progression.py` (see Progression video (Nov 28)):
  the same flight through stages 1-6 (+ optional 2b), each stage a `replay.py` run with flags and a label naming its
  deviations, all stages checked before anything runs, clip window chosen by `--start` / `--duration` (or the
  `--timeline` suggestion), `progression.mp4` + `progression.json`. Weights `vd_gray_s42.pt` (VisDrone only) and
  `vd_coco_m_s42.pt` (VisDrone + 6.5k COCO) copied from Drive `live_models/` into the laptop's `followme/weights/`. No
  change to replay.py or live_follow.py. Tests: 12 in `test_progression.py`: 294 in all.
- **2026-11-28 (Michael, 13:14 PST): re-lock cutoff 0.70 -> 0.79 for flights (and therefore replay).** His words:
  "if we're not talking about 0.7 versus 0.79, then let's just run 0.79" (13:11: "Let's just run 0.79 and I won't
  even talk about this... 5 seconds isn't that much"). `results/followme_reid_cutoff.json` now holds `match_sim` 0.79
  with the decision, his words and the reason; the 11-21 0.70 decision stays under `previous_decisions`.
  `flight_decisions.json` `match_sim` = 0.79, so a flight or replay at 0.70 now needs `--off-decisions`.
  Evidence: 0.79 is the re-ID benchmark's stranger_p99 (0.789) to two decimals: 0.97% of single stranger looks pass at
  0.79 vs 8.1% at 0.70, returning-target looks 62% vs 87% (`followme_reid_bench_v3.json` + scores, checked by
  `test_reid_evidence.py`). The replay of `20261029_182029` with the 11-27 code that he decided from (0.70: following
  3,922 of 8,670 frames, 12 re-locks, lost/searching 2,299; 0.79: 3,781, 11, 2,440; the only difference 134.4-139.25 s,
  where 0.70 re-locked at 0.755; every re-lock checked by eye as him) has **no evidence file**: from chat 2026-11-27
  ~19:07 PST, replay outputs pasted by Michael. The record keeps it under `evidence.replay_nov27_code` with `file: null`.
  The committed 10-29 replays ran 0.79 only with the 11-21 code (lost ~2.5 min, before the 0f86828 search fixes).
  **Known gap: the re-lock margin 0.05 was measured at match_sim 0.70** (lock-on settings sweep); the sweep has no 0.79
  rows (its margin x cutoff rows are at 0.60-0.80, both halves pooled), so 0.05 is flown at 0.79 without
  re-measurement. `results/followme_reid_margin_choice.json` says so under `known_gap`, with the sweep's rows at 0.75
  and 0.80 for context; `test_reid_margin_evidence.py` now asserts the gap explicitly instead of "measured at the cutoff
  that flies". Re-running the sweep at 0.79 is Michael's call. Talk-video commands above updated (the 0.70 side is now
  the deviation). Tests: 2 new in `test_reid_evidence.py`, 2 in `test_reid_margin_evidence.py`: 271 in all.
- **2026-11-28 (Michael): talk videos R7 / R8 / R9 with today's settings; every number to a file.** New
  `blind_spot_check.py` (see Talk videos (Nov 28)): the 63 dusk frames of `20261029_182029` with gap_fps.py's region
  and hit rule, measured with the flight detector exactly as live_follow resolves it (tracked on every frame + a
  no-tracker pass), optional `--also` reference models (YOLO11l; RF-DETR only when asked, `--no-flight` / `--merge` for
  its separate env), JSON with every frame + a real-time clip; frames found through follow.csv across the
  video_001 / video_002 boundary; a missing frame, file or weights file stops. gap_fps.py and its two JSON outputs
  (11-22, Michael's laptop) committed byte-exact in `results/followme_blind_spot_gap_fps*` (sha256 pinned in the
  test). `replay.py` now saves what it measured: `summary` adds `target_lost_pct`, `target_ids_used`,
  `person_track_ids`, `det_ms` (+ after a 20-frame warm-up), `embed_ms`, with `summary_definitions`; `lock_events` and
  `target_segments` in `replay_info.json`, `lock_events.txt`, and the target box per frame in `commands.csv`; no new
  flag (test_replay's parity rules unchanged). `side_by_side.py`'s mp4v note now gives `sudo apt install ffmpeg`.
  Tests: 10 in `test_blind_spot_check.py`, 2 in `test_replay.py`: 267 in all.

- **2026-11-27 (Michael, 23:21 PST): re-lock margin recorded as a measured decision, kept at 0.05.** `lockon.MARGIN`
  (the best re-ID match must beat the runner-up by this much) is now read from the hand-written decision record
  `results/followme_reid_margin_choice.json`; missing file → **stops**, like `MATCH_SIM`. Evidence, byte-exact from
  Drive: `results/followme_lockon_settings_sweep.jsonl` + `_summary.json` (`lockon_settings_sweep.py`, Colab 11-27:
  OSNet x0_25 at match_sim 0.70 on MOT17 train FRCNN + VisDrone-MOT val, ground-truth boxes; it first reproduced
  reid_bench_v3's scores, worst difference 4.8e-07; sequences split per dataset, even index → choose half, odd →
  check half). Check half, margin 0 / 0.02 / 0.05 / 0.10: right re-locks 0.7875 / 0.7583 / 0.725 / 0.5958, wrong
  re-locks with the target present 0.1125 / 0.0667 / 0.0167 / 0.0042. Michael: at 0.02 the wrong re-locks with him
  present (~7%) are too high, at 0.10 the right re-locks (~60%) are too low, 0.05 is the balance. The sweep's own pick
  (margin 0.05 but GALLERY_MAX 5) is in the record; GALLERY_MAX, ADD_EVERY_S and the aggregation are not decided and
  stay as they are. `flight_decisions.json` adds `reid_margin` 0.05 (live and replay check it).
  `test_reid_margin_evidence.py` (20 tests) checks every number in the record against the two files. Not in the talk.
- **2026-11-27 (Michael): flight vs bench.** Per-cycle timing in every flight (`detector.csv`; follow.csv `det_n`,
  `track_ms`; drone.json `tracker.bench_setup`, `tracker_runtime`, `label`, `comparison`), timing-only: the tracker timer
  passes every call through unchanged. Two comparison trackers, `bytetrack_tuned.yaml` and `botsort_reid_cmc_tuned.yaml`,
  checked against their construction from the tuning summary; flying one needs `--off-decisions` + `--label` (now a
  live_follow flag too, same rule as replay's). The re-ID one stops if `yolo26n-cls.pt` is not on disk. Flight log:
  `comparison` and `timing` columns (cache schema 4). New `flight_vs_bench.py` and the flight plan above.
  `test_flight_vs_bench.py`: 21 new tests (yamls = construction, built trackers = the bench's, edited yaml / missing
  encoder stop, label rules end to end, the timer passes calls through and wraps once, one record per cycle, the three
  trackers through real `model.track`, detector.csv / follow.csv / drone.json of a fake run, flight-log columns, the fit
  recovering a known relation with warm-up / airborne / settings / fake / label filters, 2- and 1-config cases,
  bench-file choice, the plan's commands parse); `test_replay.py` / `test_flight_log.py` adjusted: 235 in all.

- **2026-11-27 (Michael): talk videos.** New `side_by_side.py` (see Talk videos): two run folders aligned by wall clock
  (folder-name start, refined by follow.csv mtime when within 2 s), two replays by `t_s`, or two videos, with label bars;
  ffmpeg / H.264 if installed, else OpenCV. `replay.py`: `--lock-id` takes `TID@SECONDSs` and `only@...` (the only person
  in view; several people = no lock, IDs printed) for pre-11-22 flights; `--label` for deliberate comparison runs (a
  neutral caption in place of the red per-frame banner, only if it names every deviating value; the deviation stays in
  the console banners, `replay_info.json` and commands.csv). 11 tests in `test_side_by_side.py` (wall-clock alignment of
  the 11-22 layout across chunks, overlap / union / start / duration / offset, mtime refinement only when plausible, old
  logs, replay alignment + labels, plain video, OpenCV and ffmpeg renders decoded pixel by pixel, encoder choice) + 5 in
  `test_replay.py` (`only` never chooses between people, label must name the deviation, label replaces the frame banner
  but keeps the deviation recorded, a hiding label stops, `only@1s` lock end to end): 214 in all.
- **2026-11-27 (Michael): tracker speed timer.** New `time_trackers.py` (see Tracker speed) and the tuning summary it
  reads, `results/followme_tracker_tuning_all_summary.json` (byte-exact from Drive). 14 new tests in
  `test_time_trackers.py` (15 setups with the summary's settings and the grid's construction, a changed file changes the
  settings, tuned keys exist in the installed tracker YAMLs, all 15 real trackers run on a tiny synthetic video with a
  fake detector called once per frame and kept out of the timing, build / mid-run failures stay in their row, JSON +
  `--save` copy, video choice, missing INT8 export stops, re-ID weights note) + 3 for the 16th row, the flying
  `botsort_tuned.yaml` (resolved as live_follow does, placed after the summary's BoT-SORT + CMC, built with the file's
  values, a changed file is an error in that row): 198 in all.
- **2026-11-27 (Michael): flight log annotations.** New committed `flight_log_annotations.json`, merged by
  `flight_log.py` on every regenerate (`load_annotations`, `annotate`; new `history` column in csv and md, `update(...,
  annotations=PATH)`): `drone` corrections shown with their reason and the program's value, and `history` notes from
  the chat transcript, each marked "from chat history:" and citing chat date / time + seq or a commit (see Flight log,
  Annotations). Filled for the 31 runs in Michael's 11-27 log: `20261122_153153_droneA` corrected to droneB (serial
  PI040416BA8J102372 / firmware 1.8.2 are drone B's; "droneA" was the program's fallback when the name wasn't read in
  time, fixed 553032f); the 15:15 / 15:17 runs labelled droneB as an inference (no serial logged): the laptop was on home
  Wi-Fi, which works only with drone B via its SkyController; drone A needs the laptop on drone A's own Wi-Fi. Fake-drone tests (10-29 x 9, from the
  pasted / given `--fake` commands) are marked as such but still listed (they predate drone.json, so the program can't
  tell). 6 new tests (override with reason, history fills only empty columns and never overwrites, unknown keys / bad
  entries warn and are ignored, missing / broken file never stops the log, edits apply to cached rows, every committed
  note cites a seq or commit and names a real run folder): 184 in all.

- **2026-11-27 (Michael): one flight log.** `flight_index.py` (11-22, commit 0af1cfb, wrote `flights.csv`) is folded
  into `flight_log.py` and deleted. Carried over: its spin-search count, by exactly its rule (`flight_log.spin_searches`,
  transitions into a state starting `SEARCH (spinning`; the existing `spin searches` column now uses it, so a run that
  starts mid-spin no longer counts one), its `boxes_logged` flag as a new `boxes.jsonl` column (yes / no), its folder
  path as a new `path` column (csv only, set on every update so it follows a moved root), and `--copy-to DIR` (copies
  `flight_log.csv` + `flight_log.md` there, e.g. `/mnt/c/Users/mahed/Downloads`; DIR must exist). Its other fields
  were already in the log (firmware, duration, airborne, FOLLOW / on-target time, re-ID re-locks, battery, LOOK/GO,
  video files). Cache schema 3. README Setup / Run now give the WSL path of Michael's clone and the backfill command.
  `test_live_follow.py`'s boxes test now checks `flight_log.summarize`; 10 new tests in `test_flight_log.py` (spin
  rule identical to the old expression on five state sequences, spin column, boxes.jsonl and path columns, `--copy-to`
  copies byte-identical files and refuses a missing folder, no copy without it, the old file and every reference gone):
  178 in all.

- **2026-11-27 (Michael): fly the tuned BoT-SORT settings; the detector's precision can't be missed.**
  - Tracker settings sweep (Colab today, `tracker_settings_sweep.py`; Ultralytics `botsort.yaml`, camera-motion
    compensation sparseOptFlow, re-ID off; chosen on VisDrone-MOT val class-average HOTA with the benchmark's own scoring
    and cached detections, checked on test-dev, MOT17 / MOT20 train and the flight-like INT8 detector). Committed
    byte-exact from Drive: `results/followme_tracker_settings_sweep.jsonl` (79 rows) and
    `results/followme_tracker_settings_sweep_summary.json`.
  - Michael chose **track_high_thresh 0.40, new_track_thresh 0.40, track_low_thresh 0.05, match_thresh 0.90,
    track_buffer 60**, fuse_score True, everything else stock. Not the val-best match_thresh 0.975: only +0.0026 on val
    (0.2802 vs 0.2776), within his ±0.003 seed-noise figure, and below stock on MOT20 (0.3166 vs 0.3173). 0.90 beats
    stock on every set (class-average HOTA, stock → tuned): val 0.2658 → 0.2776, test-dev 0.2927 → 0.2996, MOT17
    0.3946 → 0.4040, MOT20 0.3173 → 0.3326, INT8 val 0.2508 → 0.2574, INT8 test-dev 0.2823 → 0.2925.
  - New `botsort_tuned.yaml` (the installed ultralytics' stock file, five values edited, header citing the evidence)
    is the `--tracker` default for `live_follow.py` and so for `replay.py`; `flight_decisions.json` `tracker` is now
    `botsort_tuned.yaml`, so stock `botsort.yaml` **stops** the pre-flight / replay check unless `--off-decisions`.
    Decision record `results/followme_tracker_settings_choice.json`: the chosen values, four options (stock, 0.90,
    0.975, the sweep's earlier 0.35 / 0.90 / 30 pick) with class-average and person HOTA on all eight sets, the reason.
    `live_follow.resolve_tracker` stops if the yaml's five values differ from the record or the file is missing.
    In flight: live_follow hands the tracker only boxes >= 0.23, so a box needs >= 0.40 to start a track and 0.23-0.40
    only keeps one alive; `track_buffer` counts detector passes, not video frames.
  - Precision: `live_follow.detector_precision` reads it from the model files, never the folder name: the OpenVINO
    export's `metadata.yaml` (`args.int8` / `args.half`, or `args.quantize` on newer Ultralytics; `dynamic`, `imgsz`,
    calibration `data` / `fraction`) cross-checked against the FakeQuantize layers in its `.xml` (plus the NNCF
    parameters saved there), and the input shape from the `.xml`. Metadata and model disagreeing → `conflict`;
    nothing recorded → `not recorded`. A `.pt` is FP32 PyTorch (no half / quantize is passed). The flight export reads
    as INT8 (`args.int8 = true`, 67 FakeQuantize layers), static 384x640, Ultralytics 8.4.60, calibration
    `/content/data/int8_calib/calib.yaml` (fraction 1.0), NNCF 3.4.0 preset mixed, subset_size 300.
  - Startup (live and replay) now prints `detector: INT8 OpenVINO, static 384x640  (weights/…)`, where it came from,
    the export details, and a `tracker:` line with the five values. New decision `detector_precision` = `INT8`
    (Michael 11-22; skipped under `--fake-detector`). drone.json adds `detector` (the whole record),
    `running.detector_precision` and `tracker` (file + settings); replay_info.json the same.
  - `flight_log.py`: new `precision` column (csv + md; older runs: INT8 only from an `_int8_openvino_model` path, else
    not logged) and the tuned values in the `tracker` column; cache schema 2.
  - 13 new tests: yaml = record and stock otherwise (keys checked against the installed ultralytics), every number in
    the record found in the sweep rows, the stated reason re-checked, live and replay resolve to `botsort_tuned.yaml`,
    stock `botsort.yaml` stops (functions and an end-to-end start), edited / missing yaml or record stops, precision of
    the real export's metadata and of FP32 / FP16 / new-style / missing / conflicting / dynamic exports, precision as a
    pre-flight decision, drone.json records, flight-log column: 168 in all.

- **2026-11-27 (Michael): automatic flight log.** New `flight_log.py` (stdlib only) writes `flight_log.csv` +
  `flight_log.md` in the logs root, one row per flight, newest first: date/time, run folder, drone (+ serial,
  firmware), duration, frames, FPS, airborne time, battery, model (+INT8), cutoffs (+source), tracker (+settings file),
  imgsz, re-ID + re-lock cutoff, pre-flight pass / deviations, drone profile, FOLLOW time, re-locks, clicks / N, spin
  searches, LOOK/GO time, video files, any other `running` setting, notes. Missing fields read "not logged".
  `live_follow.py` calls it at the very end of its `finally` (after landing and closing the logs) inside a try: a
  failure prints a warning, never breaks shutdown. The fake-drone tests now pick run folders only (the logs root also
  holds the log files). `test_flight_log.py`: 17 new tests (new and old drone.json formats, missing / broken files,
  typed notes kept, newest first, fake runs left out, cache, the hook at exit and its failure path): 155 in all.


- **2026-11-26 (Michael): the INT8 model flies at its own measured cutoffs, person 0.23 / vehicle 0.29.** Rerun of the
  INT8 sweep, then "fly the measured INT8 cutoffs". Until now the INT8 export that flies took the `.pt`'s cutoffs
  (0.24 / 0.28) on the strength of an Oct 29 note that INT8 kept the same best cutoffs. **That note was wrong.**
  - Measured tonight (Colab, `thresholds_balanced.py`, same method; only change: one image per predict call at
    `imgsz=[384,640]`, because the export is static 384x640, the way `quantize_int8.py` scored it): **person 0.23**
    (mean F1 0.5364), **vehicle 0.29** (mean F1 0.5989) for `vd_mav_cl_s42_int8`. A `.pt` rerun in the same session
    reproduced 0.24 / 0.28 with identical curves; the older Drive file `jarvis_det/int8/int8_report.json` also says
    0.23 / 0.29.
  - Committed byte-exact from Drive: `results/followme_cutoffs_balanced_int8.json` and
    `results/followme_thresholds_balanced_int8.json` (the INT8 curves on the three sets).
  - `live_follow.resolve_cutoffs`: an INT8 export (`<name>_int8_openvino_model`) reads entry `<name>_int8` from the INT8
    file; anything else reads `<name>` / `<name>.pt` from `results/followme_cutoffs_balanced.json`. Exact names only and
    **no fallback** from INT8 to the `.pt` entry: missing INT8 file or entry → **stops**. Startup now prints
    `cutoffs: person >= 0.23, vehicle >= 0.29  (F1-max sweep for vd_mav_cl_s42_int8, results/followme_cutoffs_balanced_int8.json)`.
  - `flight_decisions.json` `detection_cutoffs` is now `results/followme_cutoffs_balanced_int8.json` (still "cutoffs read
    from the evidence file"); a `.pt` `--model` deviates on it as well as on the detector.
  - `test_cutoffs_evidence.py` recomputes the INT8 argmax from the INT8 curves and checks INT8 → 0.23 / 0.29,
    `.pt` → 0.24 / 0.28, INT8 entry or file missing → stop; `test_replay.py` checks a replay of the INT8 model gets
    0.23 / 0.29 and passes its settings check. 6 new tests: 138 in all.

- **2026-11-26 (Michael): replay runs what we fly.** "Replay lets you test things without flying", so it "always
  matches whatever we're flying, unless I state explicitly otherwise", and any deviation must be brought to his
  attention. Until now `replay.py` ran stock `yolov8n.pt` at one cutoff of 0.10 and grabbed the nearest/biggest person
  by itself (`pick_target`), none of which is what flies.
  - `replay.py` now builds its flags with `live_follow.add_flight_args` and runs `resolve_detection`,
    `Detector.process` (the live detector pass, now one method both use), `make_follow_logic` (the same `FollowLogic`
    + `lockon.TargetLock`) and `draw_follow`. It defines no setting of its own; `test_replay.py` fails if a replay-only
    flag, a different default or a shadow copy of a decided constant appears.
  - Same check as the pre-flight: `running_settings` + `check_decisions` against `flight_decisions.json`; mismatch →
    **stops**; `--off-decisions` → DEVIATION banner, saved in `replay_info.json`, on every frame and in `commands.csv`.
    The `replay` mode skips only `drone_profile_applied` (no drone).
  - Click-to-lock in replay: `pick_target` (nearest-box re-lock) is deleted. The lock comes from the flight log's
    recorded lock event, `--lock-id` or a window click; the recorded N and MANUAL/FOLLOW mode are replayed.
  - `flight_decisions.json` adds `lost_s` = 1.0 (Michael 11-26: "We can keep the 1 second spin": hover 1.0 s after
    the target is lost, then start the spin search; unchanged since the first commit, ce5675a). `LOST_S` moved from
    `replay.py` to `live_follow.py` next to `STALE_S`.
  - Unavoidable offline differences are listed in `replay.OFFLINE_DEVIATIONS` and printed on every run (see Replay).
  - 10 new tests (`test_replay.py`): 132 in all.

- **2026-11-26: re-lock cutoff read from its evidence; tracker and input size enforced.**
  - `lockon.MATCH_SIM` (0.70; 0.79 on 11-28, 0.70 again from 11-29) is now read from `results/followme_reid_cutoff.json`; missing file → **stops**. That file
    is a hand-written decision record, because 0.70 was Michael's judgment (11-21) among measured options, not a
    computed number. The evidence is committed byte-exact next to it: `followme_reid_bench_v3.json` and
    `followme_reid_scores_osnet_x0_25.npz` (re-ID benchmark, Colab 11-22: OSNet x0_25 ROC-AUC 0.965; at 0.70, 8.1% of
    single stranger looks pass and 87% of returning-target looks; 1% of strangers pass at 0.789), and the 10-29 flight
    replays (`followme_reid_replay_1029_before_fix.json`, 7 cutoffs 0.65-0.85, the table he chose from;
    `followme_reid_replay_1029.json`, 0.70 / 0.725 / 0.75 with the search fixes). No wrong re-lock at any cutoff; at
    0.79 he came back at 0.779 and stayed lost ~2½ min. `test_reid_evidence.py` recomputes the benchmark summary from
    the raw scores, reads each option's stranger / target rate from them, checks the replay numbers, and requires the
    chosen value to be a replayed option with no wrong re-lock and to equal what runs. `MARGIN` (0.05) is still unmeasured (measured and recorded 11-27, see above).
  - `flight_decisions.json` adds `tracker` = `botsort.yaml` and `imgsz` = 640 (Michael 11-26: keep both; skipped under
    `--fake-detector`). Tracker benchmark (`results/followme_tracker_scores.jsonl`, byte-exact from Drive): with
    `vd_mav_cl_s42`, BoT-SORT + camera-motion compensation, tracker re-ID off (Ultralytics' default `botsort.yaml`) has
    the top class-average HOTA on VisDrone-MOT val 0.266, test-dev 0.293, MOT17 0.395, MOT20 0.317. Person-only HOTA
    on VisDrone is a little higher with tracker re-ID (Deep OC-SORT + re-ID 0.328 vs 0.316 on val), at ~270 vs ~25 ms
    per frame and more ID switches. 640 has been the default since the first version and no flight command changed it.
    A test re-derives the winner from the scores file; `drone.json` now records `tracker` and `imgsz` under `running`.

- **2026-11-26: cutoffs read from the evidence; automatic pre-flight check instead of reading the printout.**
  - The sweep's own output now lives in the repo, byte-exact from Drive: `results/followme_cutoffs_balanced.json`
    (one person + one vehicle cutoff per model) and `results/followme_thresholds_balanced.json` (every model's F1 curve
    on each of the three sets). `live_follow.py` reads the cutoffs from the first file; the hardcoded `MODEL_CUTOFFS`
    is gone. Missing file, or a model not in it → **stops**, unless `--conf-person` and `--conf-vehicle` are both given.
    Model names must match an entry exactly (`<key>` or `<key>.pt`), no prefix guessing.
    `test_cutoffs_evidence.py` recomputes the argmax of the equal-weight mean F1 from the curves for all 9 models ×
    2 classes and fails if it no longer equals the cutoffs file. (At this point the INT8 model used its `.pt` entry on
    the strength of an Oct 29 note that INT8 kept the same best cutoffs. Wrong: INT8 measures 0.23 / 0.29 and now has
    its own file; see the later 11-26 entry.)
  - `flight_decisions.json` lists the decided settings: INT8 detector, cutoffs from the results file, OSNet re-ID,
    match_sim 0.70, drone profile applied, click-to-lock, 360° search both ways. At startup the program compares what
    is about to run with it and **stops** on any difference; `--off-decisions` flies the deviations on purpose. Either
    way the result (pass, or the deviations) is saved in `drone.json` as `preflight`, next to `running`.
    `--fake-detector` skips the two detector checks, `--fake` skips drone profile and click-to-lock. A profile push that
    reports a FAILED setting now counts as not applied (it used to print and fly on). `--no-profile`, a `.pt`
    `--model` or hand-set cutoffs now also need `--off-decisions`.

- **2026-11-26 (Michael): fly at the F1-max cutoffs, per class.** The program used one cutoff, 0.25, for every
  class: Ultralytics' default, never chosen for this model. The F1-max sweep (`thresholds_balanced.py`, Oct 28-29:
  confidence 0.05-0.95 in 0.01 steps, IoU >= 0.5, equal-weight average of F1 on VisDrone val, MAVREC val (aerial) and a
  COCO holdout) picked **0.24 for people and 0.28 for vehicles** for `vd_mav_cl_s42` (the `.pt`; the INT8 export's own sweep
  picks 0.23 / 0.29, see the later 11-26 entry; the old note that INT8 kept the same cutoffs was wrong).
  These are now built in (`MODEL_CUTOFFS` in `live_follow.py`), printed at startup and saved in `drone.json`. `--conf`
  is gone; `--conf-person` / `--conf-vehicle` override on purpose. A model with no known cutoffs **stops** unless both are
  given. The Oct 29-30 flights passed `--conf 0.24` (one cutoff, so vehicles also ran at 0.24); from Nov 15 the flag
  was missing from the run commands, so flights from Nov 15 until this fix ran at 0.25 for every class.

- **2026-11-22 (Michael): fly the INT8 detector from now on, and no silent fallbacks.**
  - Why: the INT8 decision (10-29: ~3x faster, -0.01 F1) was lost from the copied run command on 11-15, and the
    11-15 and 11-22 flights ran the `.pt` without anyone noticing. Commands are now plain `python live_follow.py`.
  - Detector: default is `weights/vd_mav_cl_s42_int8_openvino_model`. If it's missing the program **stops**
    (it used to quietly use the `.pt`). A `.pt` still runs if passed with `--model` on purpose, with a warning.
  - Re-ID: default is `--reid osnet`. If OSNet can't load the program **stops** (it used to quietly switch to the
    colour histogram, which lets strangers score 0.72-0.88, over the 0.70 cutoff). `auto` is gone; `hist` only by name.
  - Drone settings: if `drone_profile.json` can't be applied the program **stops** (it used to print and fly on
    with mismatched max speeds). `--no-profile` skips it on purpose. The profile file is now committed.
  - First flight on INT8 after this: the next one. Flights before it (11-15, 11-22) are `.pt` in the flight log.

## Notes

- Lint: `run_lint.sh` only checks `demo/`; this folder has style-only ruff findings (one-line
  statements, long lines) and no F-class errors.
- Design history and decisions (search behavior, re-ID cutoff, one- vs two-laptop setup) live in the
  project notes, not here.
