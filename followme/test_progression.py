"""Tests for progression.py (Michael 11-28: the progression video, one flight replayed through each stage of the build).

  * every stage passes replay.py's own settings check: it deviates in exactly its declared settings, with
    --off-decisions, and its --label names every deviating value (and fits on a 1280-wide frame);
  * consecutive stages change one thing at a time (4 -> 5 = the INT8 export with its own cutoffs), and the last stage
    is what flies with no flag at all; a decision change that makes a stage deviate in something else STOPS;
  * no settings of its own; the clip numbers come from the replays' commands.csv;
  * a full run on a fake-drone flight: replays, reuse on a rerun, progression.mp4 + progression.json."""
import csv
import json
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import live_follow as lf  # noqa: E402
import progression as pg  # noqa: E402
import replay  # noqa: E402
from test_live_follow import make_ov_export  # noqa: E402

DEFAULT = pg.stage_by_id(pg.DEFAULT_STAGES)


@pytest.fixture
def int8_reads_like_the_export(tmp_path, monkeypatch):
    """The INT8 weights are not in the repo: read the INT8 stages' precision from a copy of the real export's
    metadata.yaml, as test_replay does; .pt files need no file (FP32)."""
    real = lf.detector_precision
    exp = make_ov_export(tmp_path)

    def fake(model, imgsz=lf.IMGSZ, fake=False):
        return real(exp, imgsz, fake) if str(model).endswith("_openvino_model") else real(model, imgsz, fake)
    monkeypatch.setattr(lf, "detector_precision", fake)


def test_every_stage_passes_replays_check(int8_reads_like_the_export):
    for s in pg.STAGES:
        r = pg.stage_check(s, need_files=False)
        assert {d["name"] for d in r["deviations"]} == s["deviates"], s["id"]
        assert ("--off-decisions" in s["flags"]) == bool(s["deviates"]), s["id"]
        assert replay.label_problem(s["label"], r["deviations"]) is None


def test_the_values_each_stage_runs(int8_reads_like_the_export):
    got = {s["id"]: pg.stage_check(s, need_files=False) for s in pg.STAGES}
    for i in ("1", "2", "2b", "3"):
        assert got[i]["cutoffs"] == (0.25, 0.25) and got[i]["precision"] == "FP32"
        assert got[i]["actual"]["detection_cutoffs"] == "command line: person 0.25, vehicle 0.25"
    assert got["1"]["actual"]["detector_model"] == "yolov8n.pt"
    assert got["2"]["actual"]["detector_model"] == "weights/vd_gray_s42.pt"
    assert got["4"]["cutoffs"] == (0.24, 0.28) and got["4"]["precision"] == "FP32"
    assert got["5"]["cutoffs"] == (0.23, 0.29) and got["5"]["precision"] == "INT8"
    assert all(got[i]["actual"]["tracker"] == "botsort.yaml" for i in ("1", "2", "2b", "3", "4", "5"))
    assert got["6"]["actual"]["tracker"] == "botsort_tuned.yaml" and got["6"]["deviations"] == []
    for g in got.values():                                     # lock-on is the same in every stage
        assert (g["actual"]["reid"], g["actual"]["match_sim"], g["actual"]["reid_margin"]) == ("osnet", 0.79, 0.05)


def test_stages_change_one_thing_at_a_time(int8_reads_like_the_export):
    act = {s["id"]: pg.stage_check(s, need_files=False)["actual"] for s in pg.STAGES}

    def diff(a, b):
        return {k for k in act[a] if act[a][k] != act[b][k]}
    assert diff("1", "2") == diff("2", "3") == diff("2", "2b") == diff("2b", "3") == {"detector_model"}
    assert diff("3", "4") == {"detection_cutoffs"}
    assert diff("4", "5") == {"detector_model", "detector_int8", "detector_precision", "detection_cutoffs"}
    assert diff("5", "6") == {"tracker"}
    assert pg.STAGES[-1]["flags"] == [] and pg.DEFAULT_STAGES == ["1", "2", "3", "4", "5", "6"]


def test_labels_fit_on_the_frame():
    """replay.py draws the label at x 8, font 0 scale 0.7 thickness 2, cut at 150 characters; the ANAFI stream is
    1280x720 (record.py)."""
    for s in pg.STAGES:
        assert len(s["label"]) <= 150
        assert cv2.getTextSize(s["label"], 0, 0.7, 2)[0][0] + 8 <= 1280, s["id"]


def test_a_stage_that_deviates_in_something_else_stops(int8_reads_like_the_export):
    dec = lf.load_decisions()
    dec["match_sim"] = dict(dec["match_sim"], value=0.70)       # e.g. the decision changes after this file was written
    with pytest.raises(SystemExit, match="stage 6 .* deviates .* in \\['match_sim'\\]"):
        pg.stage_check(pg.STAGES[-1], decisions=dec, need_files=False)
    bad = dict(DEFAULT[0], label="stock yolov8n.pt FP32, command line: person 0.25, vehicle 0.25, botsort.yaml")
    with pytest.raises(SystemExit, match="detector_int8 False"):
        pg.stage_check(bad, need_files=False)                  # label lacks 'False'
    with pytest.raises(SystemExit, match="not on disk"):
        pg.stage_check(dict(DEFAULT[0], flags=["--model", "/nope/x.pt", *DEFAULT[0]["flags"][2:]]))


def test_no_settings_of_its_own():
    for name in ("LOST_S", "STALE_S", "MATCH_SIM", "TRACKER", "IMGSZ", "INT8_MODEL", "CUTOFFS_FILE", "MARGIN", "SEARCH_S"):
        assert not hasattr(pg, name)
    flags = {f for s in pg.STAGES for f in s["flags"] if f.startswith("--")}
    assert flags <= {"--model", "--conf-person", "--conf-vehicle", "--tracker", "--off-decisions"}


def test_frames_before_and_clip_picks():
    rows = [dict(t_s=str(i / 10)) for i in range(50)]          # 0.0 .. 4.9 s
    assert pg.frames_before(rows, 2.0) == 20 and pg.frames_before(rows, 99) == 0
    assert pg.clip_picks(rows, 1.0, 1.5, 20) == [10, 10, 11, 11, 12, 12, 13, 13, 14, 14]


def test_clip_metrics():
    def r(t, tid="", box="", ev="", ms="10"):
        return dict(t_s=str(t), target_id=tid, target_x1=box, lock_event=ev, det_ms=ms)
    rows = [r(0), r(1, "3", "5"), r(2, "3"), r(3, "7", "5", "reacquired_reid", "30"), r(4, "7", "5", ms="20")]
    c = pg.clip_metrics(rows, 0.5, 4.5)
    assert c["frames"] == 4 and c["frames_after_first_lock"] == 4 and c["target_box_pct"] == 75.0
    assert c["target_ids"] == 2 and c["relocks"] == 1
    assert pg.clip_metrics(rows[:1], 0, 9)["target_box_pct"] is None


def _write_flight(d, people_at):
    d.mkdir()
    with open(d / "follow.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["frame", "t_s", "mode", "state", "target_id", "lock_event"])
        w.writeheader()
        for f in range(200):
            w.writerow(dict(frame=f, t_s=f / 10, mode="FOLLOW", state="FOLLOWING" if f >= 30 else "no_target",
                            target_id=1 if f >= 30 else "", lock_event="first_lock" if f == 30 else "following"))
    with open(d / "boxes.jsonl", "w") as fh:
        for f in range(200):
            bx = [[100, 100, 150, 250, 1, 0, 0.9]] + ([[300, 100, 350, 250, 2, 0, 0.8]] if f / 10 in people_at else [])
            fh.write(json.dumps(dict(frame=f, boxes=bx, names={0: "person", 1: "car"} if f == 0 else None)) + "\n")


def test_timeline_suggests_the_two_people_moment(tmp_path):
    _write_flight(tmp_path / "f", people_at={12.0, 12.5})
    bins, sug = pg.timeline(tmp_path / "f")
    assert sug["first_lock_t_s"] == 3.0 and sug["recorded_locks"] == 1
    assert sug["start"] == 5.0 and "2+ people" in sug["why"]              # bin 10-15 s, from 5 s before
    assert bins[2]["people"] == 2 and set(bins[0]["target_h"]) == {150} and bins[1]["people"] == 1
    _write_flight(tmp_path / "g", people_at=set())
    assert pg.timeline(tmp_path / "g")[1]["start"] == 3.0                # nobody else: from the first lock


# ---- a full run on a fake-drone flight (fake detector, real OSNet) ----

TEST_STAGES = [
    dict(id="a", slug="flies", title="what flies (fake detector)", change="test", flags=["--fake-detector"],
         label="flies", deviates=set()),
    dict(id="b", slug="sim08", title="match_sim 0.8", change="test",
         flags=["--fake-detector", "--match-sim", "0.8", "--off-decisions"], label="re-lock 0.8", deviates={"match_sim"}),
]


@pytest.fixture(scope="module")
def flight(tmp_path_factory):
    out = tmp_path_factory.mktemp("flight")
    cmd = [sys.executable, str(HERE / "live_follow.py"), "--fake", "--fake-detector", "--headless", "--auto-lock",
           "--script", "t@0.5,m@1.5,q@4", "--seconds", "5", "--out", str(out)]
    p = subprocess.run(cmd, capture_output=True, text=True, timeout=120, cwd=HERE)
    assert p.returncode == 0, p.stderr[-2000:]
    return next(p for p in out.iterdir() if p.is_dir())


def test_full_run_renders_and_reuses(flight, tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(pg, "STAGES", TEST_STAGES)
    argv = ["--source", str(flight), "--start", "1.0", "--duration", "1.5", "--stages", "a,b", "--out", str(tmp_path),
            "--encoder", "opencv", "--card-s", "0.2", "--summary-s", "0.2", "--fps", "10"]
    doc = pg.main(argv)
    rows = pg.flight_rows(flight)
    assert doc["max_frames"] == pg.frames_before(rows, 2.5) > 0
    for s in TEST_STAGES:
        d = pg.stage_dir(tmp_path, s)
        info = json.loads((d / "replay_info.json").read_text())
        assert info["label"] == s["label"] and info["summary"]["frames"] == doc["max_frames"]
        assert {x["name"] for x in info["preflight"]["deviations"]} == s["deviates"]
    a, b = doc["stages"]
    assert a["deviations"] == [] and b["deviations"] == [("match_sim", 0.8)]
    assert a["clip"]["frames"] > 0 and a["replay_summary"]["locks_placed"] == 1
    cap = cv2.VideoCapture(doc["video"]["out"])
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    ok, img = cap.read()
    cap.release()
    assert ok and n == doc["video"]["frames"] == 2 * (2 + 15) + 2       # cards 0.2 s + clip 1.5 s at 10 fps, summary
    assert img.shape[0] == doc["video"]["size"][1]
    saved = json.loads((tmp_path / "progression.json").read_text())
    assert saved["clip"]["start"] == 1.0 and saved["clip_definitions"] == pg.CLIP_DEFINITIONS
    capsys.readouterr()
    pg.main(argv)                                                         # same command: nothing replayed again
    assert capsys.readouterr().out.count("reusing") == 2
    pg.main(argv[:-2] + ["--fps", "10", "--start", "0.5"])                # an earlier window is covered too
    assert capsys.readouterr().out.count("reusing") == 2


def test_render_only_without_replays_stops(flight, tmp_path, monkeypatch):
    monkeypatch.setattr(pg, "STAGES", TEST_STAGES)
    with pytest.raises(SystemExit, match="no finished replay"):
        pg.main(["--source", str(flight), "--start", "1", "--stages", "a", "--out", str(tmp_path), "--render-only"])


def test_card_and_caption_text_fit():
    rec = dict(id="2b", title=pg.STAGES[2]["title"], detector="FP32 PyTorch, imgsz 640",
               cutoffs=dict(person=0.25, vehicle=0.25), tracker="botsort.yaml",
               clip=dict(target_box_pct=12.3, target_ids=3, relocks=2, det_ms_median=46.0))
    for k, line in enumerate(pg.caption_lines(3, 7, rec)):
        assert cv2.getTextSize(line, 0, 0.85 if k == 0 else 0.6, 2 if k == 0 else 1)[0][0] + 12 <= 1280, line
    for s in pg.STAGES:
        assert cv2.getTextSize(s["change"], 0, 0.7, 1)[0][0] <= 1260 and cv2.getTextSize(s["title"], 0, 0.7, 1)[0][0] <= 1260
    assert isinstance(pg.card(1280, 816, ["x", "y"]), np.ndarray)
