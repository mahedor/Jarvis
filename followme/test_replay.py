"""Tests for replay.py's contract (Michael 11-26): "replay always matches whatever we're flying, unless I state
explicitly otherwise", and any deviation must be brought to his attention.

  * replay's effective settings == live_follow's for every decision in flight_decisions.json, from ONE definition
    (a replay-only flag or default, or a shadow copy of a decided constant, fails here);
  * the same settings check as live_follow's pre-flight: a mismatch STOPS, --off-decisions runs it with a DEVIATION
    banner that is also saved in replay_info.json and commands.csv;
  * click-to-lock: no automatic lock and no nearest-box re-lock; the lock comes from the flight log, --lock-id or a
    window click.
There were no replay tests before 11-26 (the old replay.main was never run by the suite)."""
import csv
import json
import shutil
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import live_follow as lf  # noqa: E402
import replay  # noqa: E402
from test_live_follow import make_ov_export  # noqa: E402  (an INT8-like OpenVINO export folder, 11-27)

# flags only replay has: where to read/write and how to watch, none of which changes what the program decides
# (--label is shared since 11-27: live_follow's comparison flights use it too, same default, same label_problem rule)
REPLAY_ONLY = {"source", "lock_id", "max_frames", "window"}
SAME_FLAG_OTHER_DEFAULT = {"out"}      # both write output somewhere: live ~/follow_logs, replay <source>/replay


def _defaults(parser):
    return {a.dest: a.default for a in parser._actions}


def _int8_precision(tmp_path):
    """What detector_precision reads from the flight export's own metadata.yaml (the weights are not in the repo)."""
    return lf.detector_precision(make_ov_export(tmp_path))["precision"]


def test_replay_runs_live_follows_settings_for_every_decision(tmp_path):
    live = lf.build_parser().parse_args([])
    rep = replay.build_parser().parse_args(["--source", "x"])
    prec = _int8_precision(tmp_path)
    a_live, a_rep = lf.running_settings(live, True, precision=prec), lf.running_settings(rep, False, precision=prec)
    decisions = lf.load_decisions()
    for name, d in decisions.items():
        assert name in a_live, f"{name}: no reading in running_settings (would be a deviation in every run)"
        if "replay" in d["skip_with"]:
            continue                                   # drone_profile_applied: replay talks to no drone
        assert a_rep[name] == a_live[name] == d["value"], name
    assert [n for n, d in decisions.items() if "replay" in d["skip_with"]] == ["drone_profile_applied"]
    assert lf.follow_kwargs(rep) == lf.follow_kwargs(live)


def test_replay_of_the_int8_model_gets_the_int8_cutoffs_and_passes_the_check(tmp_path):
    """11-26: the INT8 export flies at its own measured cutoffs (0.23 / 0.29, results/followme_cutoffs_balanced_int8.json);
    replay of the same model must get the same pair from the same file, and its settings check (real detector, i.e.
    nothing skipped but drone_profile_applied) must pass."""
    rep = replay.build_parser().parse_args(["--source", "x"])
    live = lf.build_parser().parse_args([])
    assert rep.model == live.model == str(lf.INT8_MODEL)
    got = lf.resolve_cutoffs(rep.model, rep.conf_person, rep.conf_vehicle)
    assert got == lf.resolve_cutoffs(live.model, live.conf_person, live.conf_vehicle)
    assert got == (0.23, 0.29, "F1-max sweep for vd_mav_cl_s42_int8, results/followme_cutoffs_balanced_int8.json")
    actual = lf.running_settings(rep, drone_profile_applied=False, cutoffs=got[:2], precision=_int8_precision(tmp_path))
    assert actual["detection_cutoffs"] == "results/followme_cutoffs_balanced_int8.json"
    r = lf.check_decisions(actual, lf.load_decisions(), {"replay"})
    assert r["passed"], r["deviations"]
    assert "detection_cutoffs" in r["checked"] and [s["name"] for s in r["skipped"]] == ["drone_profile_applied"]
    # a .pt replay reads the .pt entry, and is (correctly) a deviation from what flies
    pt = replay.build_parser().parse_args(["--source", "x", "--model", "weights/vd_mav_cl_s42.pt"])
    assert lf.resolve_cutoffs(pt.model)[:2] == (0.24, 0.28)
    r = lf.check_decisions(lf.running_settings(pt, False, (0.24, 0.28)), lf.load_decisions(), {"replay"})
    assert {x["name"] for x in r["deviations"]} == {"detector_model", "detector_int8", "detector_precision",
                                                    "detection_cutoffs"}             # a .pt is FP32 (11-27)


def test_replay_has_no_settings_of_its_own():
    """Every flag replay shares with live_follow has live_follow's default; a new replay-only flag must be added to
    REPLAY_ONLY on purpose (i.e. someone decides it does not change what replay runs)."""
    d_live, d_rep = _defaults(lf.build_parser()), _defaults(replay.build_parser())
    assert set(d_rep) - set(d_live) == REPLAY_ONLY
    for dest in (set(d_rep) & set(d_live)) - SAME_FLAG_OTHER_DEFAULT:
        assert d_rep[dest] == d_live[dest], f"replay --{dest} default {d_rep[dest]!r} != live {d_live[dest]!r}"
    for name in ("LOST_S", "STALE_S", "MATCH_SIM", "TRACKER", "TRACKER_CHOICE_FILE", "IMGSZ", "INT8_MODEL", "CUTOFFS_FILE", "CUTOFFS_FILE_INT8",
                 "SEARCH_S",
                 "SEARCH_YAW", "SEARCH_DEG", "SEARCH_BOTH", "MARGIN", "GALLERY_MAX"):
        assert not hasattr(replay, name), f"replay.{name} would be a second source for a flight setting"


def test_offline_deviations_say_replay_cannot_test_the_slower_spin():
    """11-29: replay commands SEARCH_YAW but its frames and drone_yaw_deg are the flight's (FollowLogic gets the
    recorded telemetry), so the slower spin can only be tested by flying; the list must say so."""
    line = next(x for x in replay.OFFLINE_DEVIATIONS if x.startswith("search speed"))
    assert "SEARCH_YAW 50%" in line and "SEARCH_S 40 s" in line and "cannot show what a different spin speed" in line
    assert "only a flight can" in line and "re-lock cutoff" in line


def test_no_nearest_box_relock_left():
    """The old replay re-locked onto the nearest/biggest person by itself (pick_target). Gone; and lock-on only
    auto-locks with auto_lock=True, which is --auto-lock, a click_to_lock deviation."""
    assert not hasattr(replay, "pick_target")
    src = (HERE / "replay.py").read_text()
    assert "pick_target(" not in src and "auto_lock=True" not in src


def test_recorded_locks_are_clicks_and_resets_not_reid_relocks():
    def r(f, tid, ev):
        return dict(frame=str(f), target_id=tid, lock_event=ev)
    rows = [r(0, "", "no_target"), r(1, "3", "following"), r(2, "3", "gallery_add"), r(3, "5", "reacquired_reid"),
            r(4, "5", "following"), r(5, "", "no_target"), r(6, "8", "first_lock")]
    assert replay.recorded_locks(rows) == [(1, "pick", "3"), (5, "reset", None), (6, "pick", "8")]
    assert replay.recorded_locks([dict(frame="0", target_id="1")]) is None       # can't tell clicks from re-locks
    assert replay.parse_lock_id("") == (None, 0, None) and replay.parse_lock_id("4@120") == (4, 120, None)
    assert replay.parse_lock_id("4") == (4, 0, None) and replay.parse_lock_id("4@18s") == (4, None, 18.0)
    assert replay.parse_lock_id("only@18s") == ("only", None, 18.0) and replay.parse_lock_id("only@30") == ("only", 30, None)


def test_place_lock_by_overlap():
    tracks = [(100, 100, 200, 300, 7, 0, 0.9), (600, 100, 700, 300, 9, 0, 0.9)]
    assert replay.place_lock((110, 105, 205, 300), tracks)[4] == 7
    assert replay.place_lock((400, 100, 500, 300), tracks) is None              # nothing there: wait, never guess


# ---- full runs: a fake-drone flight from live_follow.py, then replayed (fake detector, real OSNet) ----

@pytest.fixture(scope="module")
def flight(tmp_path_factory):
    out = tmp_path_factory.mktemp("flight")
    cmd = [sys.executable, str(HERE / "live_follow.py"), "--fake", "--fake-detector", "--headless", "--auto-lock",
           "--script", "t@0.5,m@1.5,q@4", "--seconds", "5", "--out", str(out)]
    p = subprocess.run(cmd, capture_output=True, text=True, timeout=120, cwd=HERE)
    assert p.returncode == 0, p.stderr[-2000:]
    return next(p for p in out.iterdir() if p.is_dir())        # the root also holds flight_log.* (11-27)


def run_replay(source, out, *extra):
    cmd = [sys.executable, str(HERE / "replay.py"), "--source", str(source), "--fake-detector", "--out", str(out), *extra]
    return subprocess.run(cmd, capture_output=True, text=True, timeout=300, cwd=HERE)


def _rows(out):
    return list(csv.DictReader(open(out / "commands.csv")))


def test_replay_of_a_flight_runs_the_flight_program(flight, tmp_path):
    p = run_replay(flight, tmp_path)
    assert p.returncode == 0, p.stderr[-2000:]
    assert "replay settings check: PASS" in p.stdout and "KNOWN OFFLINE DEVIATIONS" in p.stdout
    info = json.loads((tmp_path / "replay_info.json").read_text())
    pf = info["preflight"]
    assert pf["passed"] and not pf["off_decisions"]
    assert {s["name"] for s in pf["skipped"]} == {"detector_model", "detector_int8", "detector_precision", "tracker",
                                                  "imgsz", "drone_profile_applied"}
    assert info["tracker"]["file"] == "botsort_tuned.yaml" and info["detector"]["precision"] == "none (--fake-detector)"
    assert {"click_to_lock", "lost_s", "match_sim", "search_deg", "search_both_ways", "search_yaw", "search_s",
            "reid", "gallery_max"} <= set(pf["checked"])
    assert info["offline_deviations"] == replay.OFFLINE_DEVIATIONS
    assert info["lock_source"].startswith("flight log: 1 recorded lock") and info["summary"]["locks_placed"] == 1
    rows = _rows(tmp_path)
    assert all(r["mode"] == r["flight_mode"] for r in rows)                   # the recorded MANUAL / FOLLOW
    fol = [r for r in rows if r["mode"] == "FOLLOW"]
    assert fol and all(r["state"] == "FOLLOWING" and r["target_id"] for r in fol)
    assert any(abs(float(r["yaw"])) > 0 for r in fol)
    assert all(float(r["yaw"]) == 0 and float(r["pitch"]) == 0 for r in rows if r["mode"] == "MANUAL")
    assert not any(r["deviation"] for r in rows)
    assert (tmp_path / "replay.mp4").stat().st_size > 0


def test_replay_mismatch_stops(flight, tmp_path):
    out = tmp_path / "rp"
    p = run_replay(flight, out, "--match-sim", "0.8")
    assert p.returncode != 0 and "STOP: replay would not run what is flown" in p.stderr
    assert "match_sim: decided 0.7, about to run 0.8" in p.stderr
    assert not out.exists()                                                     # stopped before any output


def test_replay_off_decisions_shows_and_saves_the_deviation(flight, tmp_path):
    p = run_replay(flight, tmp_path, "--match-sim", "0.8", "--off-decisions", "--max-frames", "30")
    assert p.returncode == 0, p.stderr[-2000:]
    assert "DEVIATION: this replay does NOT run what is flown" in p.stdout
    assert p.stdout.rstrip().endswith("#" * 78)                                # repeated at the end, not scrolled away
    pf = json.loads((tmp_path / "replay_info.json").read_text())["preflight"]
    assert not pf["passed"] and pf["off_decisions"]
    assert [(x["name"], x["decided"], x["actual"]) for x in pf["deviations"]] == [("match_sim", 0.7, 0.8)]
    rows = _rows(tmp_path)
    assert rows and all("match_sim 0.8 (flown 0.7)" in r["deviation"] for r in rows)


def test_replay_auto_lock_is_a_deviation(flight, tmp_path):
    p = run_replay(flight, tmp_path / "rp", "--auto-lock")
    assert p.returncode != 0 and "click_to_lock: decided True, about to run False" in p.stderr


def test_video_without_a_flight_log_never_locks_by_itself(flight, tmp_path):
    clip = tmp_path / "clip.mp4"
    shutil.copy(flight / "video_000.mp4", clip)
    p = run_replay(clip, tmp_path / "none", "--max-frames", "40")
    assert p.returncode == 0, p.stderr[-2000:]
    rows = _rows(tmp_path / "none")
    assert rows and all(r["target_id"] == "" and r["state"].startswith("NO TARGET") for r in rows)
    assert all(float(r["yaw"]) == 0 and float(r["pitch"]) == 0 for r in rows)
    p = run_replay(clip, tmp_path / "lock", "--max-frames", "40", "--lock-id", "1")
    assert p.returncode == 0, p.stderr[-2000:]
    rows = _rows(tmp_path / "lock")
    assert any(r["state"] == "FOLLOWING" and r["target_id"] == "1" for r in rows)
    assert json.loads((tmp_path / "lock" / "replay_info.json").read_text())["lock_source"] == "--lock-id 1"


# ---- comparison runs (11-27, talk videos): --label and --lock-id only@T ----

def _first_frame(path):
    ok, img = cv2.VideoCapture(str(path)).read()
    assert ok
    return img


def _band_red_minus_blue(img):
    """Row 57 is inside the caption band (y 42-72) that replay draws under the status bar."""
    b, _, r = (int(v) for v in img[57, img.shape[1] - 5])
    return r - b


def test_lock_target_never_chooses_between_people():
    person_ids = {0}
    me, other, car = (100, 100, 150, 300, 4, 0, 0.9), (400, 100, 450, 300, 9, 0, 0.95), (600, 200, 800, 300, 2, 3, 0.8)
    assert replay.lock_target("only", [me, car], person_ids) == (me, [me])        # the only person (cars don't count)
    hit, people = replay.lock_target("only", [me, other, car], person_ids)
    assert hit is None and people == [me, other]                                  # two people: no biggest / nearest
    assert replay.lock_target("only", [car], person_ids) == (None, [])            # nobody yet: wait
    assert replay.lock_target(9, [me, other], person_ids)[0] == other             # TID: that track


def test_label_must_name_every_deviating_value():
    devs = [dict(name="match_sim", decided=0.7, actual=0.79)]                # since 11-29 0.79 is the deviation again
    assert replay.label_problem("cutoff 0.79", devs) is None
    assert "match_sim 0.79" in replay.label_problem("comparison run", devs)
    assert replay.label_problem("anything", []) is None


def test_label_replaces_the_frame_banner_but_keeps_the_deviation(flight, tmp_path):
    lab, ban = tmp_path / "label", tmp_path / "banner"
    p = run_replay(flight, lab, "--match-sim", "0.8", "--off-decisions", "--label", "cutoff 0.8", "--max-frames", "30")
    assert p.returncode == 0, p.stderr[-2000:]
    assert "DEVIATION: this replay does NOT run what is flown" in p.stdout        # console banners unchanged
    assert p.stdout.rstrip().endswith("#" * 78)
    info = json.loads((lab / "replay_info.json").read_text())
    assert info["label"] == "cutoff 0.8" and info["frame_caption"] == "label"
    assert not info["preflight"]["passed"] and info["preflight"]["off_decisions"]
    assert [(x["name"], x["actual"]) for x in info["preflight"]["deviations"]] == [("match_sim", 0.8)]
    assert all("match_sim 0.8 (flown 0.7)" in r["deviation"] for r in _rows(lab))  # still in commands.csv
    assert abs(_band_red_minus_blue(_first_frame(lab / "replay.mp4"))) < 30        # grey caption, not the red banner
    p = run_replay(flight, ban, "--match-sim", "0.8", "--off-decisions", "--max-frames", "30")
    assert p.returncode == 0, p.stderr[-2000:]
    assert _band_red_minus_blue(_first_frame(ban / "replay.mp4")) > 80             # without --label: red banner
    assert json.loads((ban / "replay_info.json").read_text())["frame_caption"] == "deviation banner"


def test_label_that_hides_a_deviation_stops(flight, tmp_path):
    out = tmp_path / "rp"
    p = run_replay(flight, out, "--match-sim", "0.8", "--off-decisions", "--label", "comparison")
    assert p.returncode != 0 and "STOP: --label must name every deviating value" in p.stderr
    assert "match_sim 0.8" in p.stderr and not out.exists()


def test_lock_only_person_at_a_time(flight, tmp_path):
    """--lock-id only@1s on a video with no flight log: nothing before t = 1.0 s, then the one person in view; a label
    with no deviation is just a caption (settings check passes)."""
    clip = tmp_path / "clip.mp4"
    shutil.copy(flight / "video_000.mp4", clip)
    out = tmp_path / "only"
    p = run_replay(clip, out, "--max-frames", "45", "--lock-id", "only@1s", "--label", "cutoff 0.7")
    assert p.returncode == 0, p.stderr[-2000:]
    assert "lock placed: replay track 1 at frame 30 (t 1.0 s) - the only person in view" in p.stdout
    rows = _rows(out)
    assert all(r["target_id"] == "" for r in rows if float(r["t_s"]) < 1.0)
    assert rows[30]["target_id"] == "1" and rows[30]["state"] == "FOLLOWING"
    info = json.loads((out / "replay_info.json").read_text())
    assert info["lock_source"] == "--lock-id only@1s" and info["preflight"]["passed"]
    assert info["lock"] == dict(frame=30, t_s=1.0, track=1, people_in_view=1)
    assert info["label"] == "cutoff 0.7" and info["frame_caption"] == "label" and not info["notes"]


# ---- what a comparison replay measured (11-28, talk videos: every number saved to a file) ----

def _r(frame, t, tid, state="FOLLOWING", ev="following", mode="FOLLOW", sim=None, det=30.0, box=(1, 2, 3, 4)):
    b = dict(zip(("target_x1", "target_y1", "target_x2", "target_y2"), box)) if box else \
        dict(target_x1=None, target_y1=None, target_x2=None, target_y2=None)
    return dict(frame=frame, t_s=t, mode=mode, state=state, target_id=tid, lock_event=ev, best_sim=sim, det_ms=det,
                embed_ms=0.0, **b)


def test_lock_events_segments_and_stats():
    rows = [_r(0, 0.0, None, "NO TARGET (click someone)", "no_target", box=None, det=900.0),
            _r(1, 0.5, 4, ev="following"),                                                   # the lock (a pick)
            _r(2, 1.0, 4, "SEARCHING (hover)", "lost", box=None),
            _r(3, 1.5, 9, ev="reacquired_reid", sim=0.81),                                   # re-ID onto track 9
            _r(4, 2.0, 9), _r(5, 2.5, 9, "LOST -> HOVER", "lost", box=None),
            _r(6, 3.0, 9, "MANUAL", "lost", mode="MANUAL", box=None),                        # MANUAL: not counted
            _r(7, 3.5, None, "NO TARGET (click someone)", "no_target", box=None)]           # N
    ev = replay.lock_events(rows)
    assert [(e["frame"], e["kind"], e["from_id"], e["to_id"], e["sim"]) for e in ev] == [
        (1, "lock", None, 4, None), (3, "re-ID re-lock", 4, 9, 0.81), (7, "cleared", 9, None, None)]
    assert ev[0]["box"] == [1, 2, 3, 4] and ev[2]["box"] is None
    seg = replay.target_segments(rows)
    assert [(s["target_id"], s["start_frame"], s["end_frame"], s["started_by"], s["frames"], s["following_frames"],
             s["following_s"]) for s in seg] == [(4, 1, 2, "lock", 2, 1, 0.5), (9, 3, 6, "re-ID re-lock", 4, 2, 1.0)]
    st = replay.replay_stats(rows, person_ids_seen={4, 9, 11}, track_ids_seen={4, 9, 11, 2})
    assert st["first_lock_frame"] == 1 and st["follow_frames_after_first_lock"] == 6      # frames 1-5 + 7 (FOLLOW)
    assert st["not_following_after_first_lock"] == 3 and st["target_lost_pct"] == 50.0
    assert st["target_ids_used"] == 2 and st["target_ids"] == [4, 9]
    assert st["person_track_ids"] == 3 and st["all_track_ids"] == 4
    assert st["det_ms"]["n"] == 8 and st["det_ms"]["p95"] == 900.0
    assert replay.replay_stats([_r(0, 0.0, None, box=None)])["target_lost_pct"] is None    # never locked: no number
    txt = replay.events_text(ev)
    assert txt.splitlines() == ["0:00.5  LOCK on track 4  (frame 1)",
                                "0:01.5  RE-LOCK by re-ID: track 4 -> 9, score 0.810  (frame 3)",
                                "0:03.5  CLEARED (N), was track 9  (frame 7)"]
    assert set(replay.STATS_DEFINITIONS) >= {"target_lost_pct", "target_ids_used", "person_track_ids", "det_ms"}


def test_replay_saves_its_lock_events_and_numbers(flight, tmp_path):
    p = run_replay(flight, tmp_path)
    assert p.returncode == 0, p.stderr[-2000:]
    info = json.loads((tmp_path / "replay_info.json").read_text())
    s = info["summary"]
    assert s["first_lock_frame"] is not None and s["target_ids_used"] == 1 and s["person_track_ids"] == 1
    assert s["target_lost_pct"] is not None and s["det_ms"]["n"] == s["frames"]
    assert [e["kind"] for e in info["lock_events"]][:1] == ["lock"] and info["lock_events"][0]["box"] is not None
    assert info["target_segments"][0]["started_by"] == "lock" and info["summary_definitions"] == replay.STATS_DEFINITIONS
    assert (tmp_path / "lock_events.txt").read_text().startswith(replay.events_text(info["lock_events"])[:10])
    rows = _rows(tmp_path)
    assert all(r["target_x1"] for r in rows if r["state"] == "FOLLOWING")              # the target box, per frame


# ---- missing input stops (11-28): a replay of 20261025_173229 ended after 3,600 of 4,964 log rows with no warning,
# because frames_from skipped every row whose video file couldn't be read. Now it STOPS, naming the file / row. ----
def _tiny_video(path, n, w=64, h=48):
    vw = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (w, h))
    for i in range(n):
        vw.write(np.full((h, w, 3), (i * 7) % 255, np.uint8))
    vw.release()
    assert cv2.VideoCapture(str(path)).isOpened()


def _log_folder(tmp_path, files):
    """A record.py-style folder: telemetry.csv with one row per frame, video_file / frame_in_file per row.
    files = [(name, rows_in_log, frames_actually_written or None = file not written)]."""
    d = tmp_path / "rec"
    d.mkdir()
    rows, n = [], 0
    for name, n_rows, n_frames in files:
        if n_frames is not None:
            _tiny_video(d / name, n_frames)
        for j in range(n_rows):
            rows.append(dict(frame=n, t_s=round(n / 10, 3), video_file=name, frame_in_file=j, recording=1))
            n += 1
    with open(d / "telemetry.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    return d


def test_frames_from_yields_one_frame_per_log_row(tmp_path):
    d = _log_folder(tmp_path, [("video_000.mp4", 12, 12), ("video_001.mp4", 5, 5)])
    got = [r["frame"] for _, r in replay.frames_from(d)]
    assert got == [str(i) for i in range(17)] and replay.count_frames(d) == 17
    replay.check_log_videos(d)                                                   # nothing to stop on


def test_missing_second_video_stops_with_the_file_name(tmp_path):
    d = _log_folder(tmp_path, [("video_000.mp4", 12, 12), ("video_001.mp4", 5, None)])
    with pytest.raises(SystemExit) as e:
        replay.check_log_videos(d)                                               # before anything runs
    msg = str(e.value)
    assert msg.startswith("STOP: telemetry.csv row 13 of 17 (frame 12) needs video file ")
    assert str(d / "video_001.mp4") in msg and "does not exist" in msg
    assert "5 log rows not replayed (this row onward)" in msg and "--max-frames 12" in msg
    replay.check_log_videos(d, max_rows=12)                                      # --max-frames 12 never needs it
    frames = replay.frames_from(d)
    assert len([next(frames) for _ in range(12)]) == 12
    with pytest.raises(SystemExit) as e2:                                        # and frames_from stops, never skips
        next(frames)
    assert str(e2.value) == msg


def test_unopenable_video_stops(tmp_path):
    d = _log_folder(tmp_path, [("video_000.mp4", 4, 4), ("video_001.mp4", 3, None)])
    (d / "video_001.mp4").write_bytes(b"not a video")
    with pytest.raises(SystemExit) as e:
        list(replay.frames_from(d))
    assert "video_001.mp4" in str(e.value) and "row 5 of 7 (frame 4)" in str(e.value)
    assert "3 log rows not replayed" in str(e.value)


def test_short_video_stops_where_its_frames_run_out(tmp_path):
    d = _log_folder(tmp_path, [("video_000.mp4", 10, 6), ("video_001.mp4", 4, 4)])
    replay.check_log_videos(d)                                                   # it opens: found only while reading
    frames = replay.frames_from(d)
    assert len([next(frames) for _ in range(6)]) == 6
    with pytest.raises(SystemExit) as e:
        next(frames)
    msg = str(e.value)
    assert str(d / "video_000.mp4") in msg and "row 7 of 14 (frame 6)" in msg
    assert "ran out after 6 frames; the log has 10 rows for it" in msg and "8 log rows not replayed" in msg


def test_first_video_missing_has_no_max_frames_hint(tmp_path):
    d = _log_folder(tmp_path, [("video_000.mp4", 3, None)])
    with pytest.raises(SystemExit) as e:
        replay.check_log_videos(d)
    assert "row 1 of 3 (frame 0)" in str(e.value) and "--max-frames" not in str(e.value)


def test_count_frames_counts_csv_rows_not_lines(tmp_path):
    d = _log_folder(tmp_path, [("video_000.mp4", 3, 3)])
    with open(d / "telemetry.csv", "a") as fh:
        fh.write("\n")                                                           # a trailing blank line is no frame
    assert replay.count_frames(d) == 3 == len(list(replay.frames_from(d)))


def test_replay_with_a_missing_video_stops_before_any_output(flight, tmp_path):
    src = tmp_path / "flight"
    shutil.copytree(flight, src)
    (src / "video_000.mp4").unlink()
    out = tmp_path / "rp"
    p = run_replay(src, out)
    assert p.returncode != 0 and "STOP: follow.csv row 1 of " in p.stderr and "video_000.mp4" in p.stderr
    assert "does not exist" in p.stderr and not out.exists()


def test_replay_with_a_short_video_stops_and_says_so(flight, tmp_path):
    src = tmp_path / "flight"
    shutil.copytree(flight, src)
    cap, imgs = cv2.VideoCapture(str(flight / "video_000.mp4")), []
    for _ in range(20):
        imgs.append(cap.read()[1])
    h, w = imgs[0].shape[:2]
    vw = cv2.VideoWriter(str(src / "video_000.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (w, h))
    for im in imgs:
        vw.write(im)
    vw.release()
    n_rows = replay.count_frames(src)
    assert n_rows > 20 and {r["video_file"] for r in csv.DictReader(open(src / "follow.csv"))} == {"video_000.mp4"}
    p = run_replay(src, tmp_path / "rp")
    assert p.returncode != 0
    assert f"STOP: follow.csv row 21 of {n_rows} (frame " in p.stderr and "ran out after 20 frames" in p.stderr
    assert f"{n_rows - 20} log rows not replayed" in p.stderr
    info = json.loads((tmp_path / "rp" / "replay_info.json").read_text())
    assert info["stopped"].startswith("STOP: follow.csv row 21") and info["summary"]["frames"] == 20
    assert len(_rows(tmp_path / "rp")) == 20
