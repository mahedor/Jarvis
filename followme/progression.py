#!/usr/bin/env python3
"""The progression video (Michael 11-28, for the talk): the SAME flight replayed through each stage of the build, from
where it started to what flies, one stage after another on the same moment, each captioned with what changed and what
that replay measured.

  python progression.py --source ~/follow_logs/20261128_190000_droneA --timeline          # what happens when (no model)
  python progression.py --source ~/follow_logs/20261128_190000_droneA --start 62 --out ~/talk_videos/progression

Stages (STAGES; default 1-6, `--stages 1,2,2b,3,4,5,6` adds 2b):
  1  stock yolov8n.pt (COCO), cutoff 0.25, stock botsort.yaml        where it started
  2  weights/vd_gray_s42.pt (VisDrone only), 0.25, botsort.yaml       forgetting: close-range people missed
  2b weights/vd_coco_m_s42.pt (VisDrone + 6.5k COCO), 0.25            (optional) COCO mixed back in
  3  weights/vd_mav_cl_s42.pt (VisDrone + MAVREC + 13k COCO), 0.25    the flight model at the old default cutoff
  4  same .pt at its F1-max cutoffs (results/followme_cutoffs_balanced.json)
  5  the INT8 export at its own cutoffs (results/followme_cutoffs_balanced_int8.json), stock botsort.yaml
  6  + botsort_tuned.yaml = exactly what flies (no flags, no deviation)

No settings of its own: every stage is replay.py (so live_follow's detector, tracker, OSNet lock-on at the decided
match_sim and margin, search, click-to-lock) with a few flags. Stages 1-5 are decisions deviations: replay.py runs them
only with --off-decisions and a --label naming every deviating value (replay.label_problem), and before ANY replay
runs, every selected stage is checked the same way here (same functions: resolve_detection, detector_precision,
running_settings, check_decisions, label_problem). A stage that deviates in anything but its declared settings
(`deviates`) STOPS, so the video can't silently show something else after a decision changes. Lock-on and OSNet are the
same in every stage; the lock is the flight's recorded click (boxes.jsonl) unless --lock-id is given.

Each replay runs from the flight's first frame to the end of the clip window (--max-frames), so lock-on and its re-ID
gallery build up as in the flight; replay outputs land in <out>/stage_<id>_<slug>/ and are reused on a rerun when the
command matches and they cover the window (--force reruns). Then progression.mp4: per stage a title card (--card-s)
and the clip [start, start + duration) of that stage's replay.mp4 at the flight's own clock (t_s), with a caption bar
(stage, what runs, what it measured in this clip); a summary card at the end. progression.json holds every number the
captions show, with definitions (CLIP_DEFINITIONS), and each replay's own summary (replay_info.json).
Encoder: ffmpeg (H.264) if on PATH, else OpenCV mp4v (side_by_side.pick_encoder).
"""
import argparse
import bisect
import csv
import json
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import live_follow as lf  # noqa: E402
import replay  # noqa: E402
import side_by_side as sbs  # noqa: E402

_CUT025 = ["--conf-person", "0.25", "--conf-vehicle", "0.25"]   # live_follow's default cutoff until 11-26 (every class)
_CMD025 = "command line: person 0.25, vehicle 0.25"             # running_settings' reading of those two flags

# id, slug, title (caption), change (title card), replay.py flags, --label (must name every deviating value; it is
# stamped on every frame of that replay.mp4), deviates: the decisions this stage is SUPPOSED to differ in.
STAGES = [
    dict(id="1", slug="stock_yolov8n", title="Stock YOLOv8n (COCO), cutoff 0.25",
         change="Where it started: the off-the-shelf detector, stock tracker settings",
         flags=["--model", str(HERE / "yolov8n.pt"), *_CUT025, "--tracker", "botsort.yaml", "--off-decisions"],
         label=f"stock yolov8n.pt FP32, INT8 False, {_CMD025}, botsort.yaml",
         deviates={"detector_model", "detector_int8", "detector_precision", "detection_cutoffs", "tracker"}),
    dict(id="2", slug="visdrone_only", title="Fine-tuned on VisDrone only, cutoff 0.25",
         change="Trained on drone footage only: it forgets what close-range people look like",
         flags=["--model", str(HERE / "weights" / "vd_gray_s42.pt"), *_CUT025, "--tracker", "botsort.yaml",
                "--off-decisions"],
         label=f"weights/vd_gray_s42.pt FP32, INT8 False, {_CMD025}, botsort.yaml",
         deviates={"detector_model", "detector_int8", "detector_precision", "detection_cutoffs", "tracker"}),
    dict(id="2b", slug="visdrone_coco_m", title="VisDrone + 6.5k COCO images, cutoff 0.25",
         change="COCO mixed back into training to stop the forgetting",
         flags=["--model", str(HERE / "weights" / "vd_coco_m_s42.pt"), *_CUT025, "--tracker", "botsort.yaml",
                "--off-decisions"],
         label=f"weights/vd_coco_m_s42.pt FP32, INT8 False, {_CMD025}, botsort.yaml",
         deviates={"detector_model", "detector_int8", "detector_precision", "detection_cutoffs", "tracker"}),
    dict(id="3", slug="flight_model_025", title="Flight model: VisDrone + MAVREC + 13k COCO, cutoff 0.25",
         change="The model that flies (full precision), still at the old default cutoff 0.25",
         flags=["--model", str(HERE / "weights" / "vd_mav_cl_s42.pt"), *_CUT025, "--tracker", "botsort.yaml",
                "--off-decisions"],
         label=f"weights/vd_mav_cl_s42.pt FP32, INT8 False, {_CMD025}, botsort.yaml",
         deviates={"detector_model", "detector_int8", "detector_precision", "detection_cutoffs", "tracker"}),
    dict(id="4", slug="f1max_cutoffs", title="Same model at its F1-max cutoffs",
         change="Per-class cutoffs from the F1-max sweep instead of 0.25",
         flags=["--model", str(HERE / "weights" / "vd_mav_cl_s42.pt"), "--tracker", "botsort.yaml", "--off-decisions"],
         label="weights/vd_mav_cl_s42.pt FP32, INT8 False, results/followme_cutoffs_balanced.json, botsort.yaml",
         deviates={"detector_model", "detector_int8", "detector_precision", "detection_cutoffs", "tracker"}),
    dict(id="5", slug="int8", title="INT8 OpenVINO export at its own cutoffs",
         change="Quantized to INT8 for speed, cutoffs re-swept on the INT8 export",
         flags=["--tracker", "botsort.yaml", "--off-decisions"],
         label="INT8 export at its own cutoffs, stock tracker botsort.yaml",
         deviates={"tracker"}),
    dict(id="6", slug="tuned_tracker", title="+ tuned tracker: what flies",
         change="Five BoT-SORT settings tuned (botsort_tuned.yaml): exactly what flies today",
         flags=[], label="what flies: INT8, own cutoffs, botsort_tuned.yaml", deviates=set()),
]
DEFAULT_STAGES = ["1", "2", "3", "4", "5", "6"]
DEFAULT_DURATION = 25.0
WARMUP_ROWS = replay.STATS_WARMUP_FRAMES       # det_ms without the first rows (model load), as replay does
CAP_H = 96                                      # caption bar above each replay frame
CLIP_DEFINITIONS = {
    "target_box_pct": "of the clip's frames at or after the replay's first lock, % in which the locked target has a "
                      "box (commands.csv target_x1 set); None = no lock by the end of the clip",
    "target_ids": "distinct track IDs the lock was on during the clip",
    "relocks": "re-ID re-locks during the clip (commands.csv lock_event reacquired_reid)",
    "det_ms_median": "median model.track ms per frame during the clip (commands.csv det_ms; this computer), leaving out "
                     f"the replay's first {WARMUP_ROWS} frames",
    "replay_summary": "copied from the stage's replay_info.json summary: the whole replay (flight start to clip end); "
                      "definitions in its summary_definitions",
}


def stage_by_id(ids):
    known = {s["id"]: s for s in STAGES}
    bad = [i for i in ids if i not in known]
    if bad:
        raise SystemExit(f"STOP: unknown stage(s) {', '.join(bad)}; known: {', '.join(known)}")
    return [known[i] for i in ids]


def stage_args(stage, source="x", extra=()):
    return replay.build_parser().parse_args(["--source", str(source), *stage["flags"], *extra, "--label", stage["label"]])


def stage_check(stage, decisions=None, precision=None, need_files=True):
    """The check replay.py runs before anything (same functions), without loading a model. -> dict(deviations, cutoffs,
    precision). STOPS if a model file is missing, the stage deviates in anything but stage['deviates'], it deviates
    without --off-decisions, or its label doesn't name every deviating value. precision: for tests (the INT8 weights
    are not in the repo); None = read from the model files, as replay does."""
    a = stage_args(stage)
    if need_files and not a.fake_detector and not Path(a.model).exists():
        raise SystemExit(f"STOP: stage {stage['id']} needs {a.model}, which is not on disk "
                         f"(see README 'Progression video (Nov 28)' for where the weights come from)")
    cut_p, cut_v, _ = lf.resolve_cutoffs(a.model, a.conf_person, a.conf_vehicle)
    prec = precision or lf.detector_precision(a.model, a.imgsz, fake=a.fake_detector)["precision"]
    actual = lf.running_settings(a, drone_profile_applied=False, cutoffs=(cut_p, cut_v), precision=prec)
    modes = {"replay"} | ({"--fake-detector"} if a.fake_detector else set())          # as replay.main
    res = lf.check_decisions(actual, decisions or lf.load_decisions(), modes)
    names = {d["name"] for d in res["deviations"]}
    if names != stage["deviates"]:
        raise SystemExit(f"STOP: stage {stage['id']} ({stage['title']}) deviates from flight_decisions.json in "
                         f"{sorted(names) or 'nothing'}, but is defined to deviate in {sorted(stage['deviates']) or 'nothing'}: "
                         + "; ".join(f"{d['name']} decided {d['decided']!r}, runs {d['actual']!r}" for d in res["deviations"]))
    if names and not a.off_decisions:
        raise SystemExit(f"STOP: stage {stage['id']} deviates ({sorted(names)}) without --off-decisions")
    prob = replay.label_problem(a.label, res["deviations"])
    if prob:
        raise SystemExit(f"STOP: stage {stage['id']}: {prob}")
    return dict(deviations=res["deviations"], cutoffs=(cut_p, cut_v), precision=prec, actual=actual)


# ---- the flight: rows, timeline, clip window ----

def flight_rows(source):
    p = Path(source).expanduser()
    if not (p / "follow.csv").is_file():
        raise SystemExit(f"STOP: {p} is not a live_follow.py flight folder (no follow.csv)")
    with open(p / "follow.csv", newline="") as fh:
        return list(csv.DictReader(fh))


def frames_before(rows, t_end):
    """Number of follow.csv rows with t_s < t_end = replay's --max-frames for a clip ending at t_end (0 = all rows)."""
    ts = [float(r["t_s"]) for r in rows]
    n = bisect.bisect_left(ts, t_end)
    return 0 if n >= len(rows) else n


def read_boxes(source):
    """boxes.jsonl -> ({frame: boxes}, names) or (None, None) (flights before 11-22)."""
    p = Path(source).expanduser() / "boxes.jsonl"
    if not p.is_file():
        return None, None
    boxes, names = {}, None
    for line in p.read_text().splitlines():
        if line.strip():
            b = json.loads(line)
            boxes[int(b["frame"])] = b["boxes"]
            if b.get("names"):
                names = {int(k): v for k, v in b["names"].items()}
    return boxes, names


def timeline(source, bin_s=5.0):
    """What the FLIGHT saw and did, per bin_s seconds (its own boxes.jsonl / follow.csv, no model): people in view,
    the target's box height, mode / state, operator locks (clicks), N, re-ID re-locks. -> (bins, suggestion)."""
    rows = flight_rows(source)
    boxes, names = read_boxes(source)
    person = {k for k, v in (names or {}).items() if str(v).lower() in replay.PERSON_NAMES}
    locks = replay.recorded_locks(rows) or []
    lock_frames = {f: (k, tid) for f, k, tid in locks}
    bins, cur = [], None
    for r in rows:
        t, f = float(r["t_s"]), int(r["frame"])
        k = int(t // bin_s)
        if cur is None or cur["k"] != k:
            cur = dict(k=k, t0=k * bin_s, t1=(k + 1) * bin_s, people=0, target_h=[], modes={}, states={}, events=[])
            bins.append(cur)
        bx = boxes.get(f, []) if boxes else []
        cur["people"] = max(cur["people"], sum(1 for b in bx if b[5] in person))
        tid = r.get("target_id") or ""
        th = [b[3] - b[1] for b in bx if tid and str(b[4]) == tid]
        if th:
            cur["target_h"].append(th[0])
        cur["modes"][r.get("mode", "")] = cur["modes"].get(r.get("mode", ""), 0) + 1
        cur["states"][r.get("state", "")] = cur["states"].get(r.get("state", ""), 0) + 1
        if f in lock_frames:
            kind, ltid = lock_frames[f]
            cur["events"].append(f"{t:.1f}s {'click on ' + ltid if kind == 'pick' else 'N (new lock)'}")
        if r.get("lock_event") == "reacquired_reid":
            cur["events"].append(f"{t:.1f}s re-ID re-lock -> {tid}")
    first_lock = next((float(r["t_s"]) for r in rows if (r.get("target_id") or "")), None)
    two = next((b for b in bins if b["people"] >= 2 and first_lock is not None and b["t1"] > first_lock), None)
    if two is not None:
        start = max(two["t0"] - 5.0, first_lock, 0.0)
        why = f"first {bin_s:g} s bin after the first lock with 2+ people in the flight's boxes ({two['t0']:g}-{two['t1']:g} s), from 5 s before"
    elif first_lock is not None:
        start, why = first_lock, "no bin with 2+ people after the first lock: from the first lock"
    else:
        start, why = None, "the flight never locked a target: pass --start (and --lock-id)"
    return bins, dict(start=None if start is None else round(start, 1), why=why, first_lock_t_s=first_lock,
                      boxes_jsonl=boxes is not None, recorded_locks=len(locks))


def print_timeline(source, bin_s=5.0):
    bins, sug = timeline(source, bin_s)
    print(f"{source}: {sum(sum(b['modes'].values()) for b in bins)} frames, {bins[-1]['t1'] if bins else 0:g} s"
          + ("" if sug["boxes_jsonl"] else "  (no boxes.jsonl: people / target height unknown, the recorded click can't be "
                                           "placed; use --lock-id)"))
    print(f"{'seconds':>11}  {'people':>6}  {'target h px':>11}  {'mode':<8} {'state':<12} events")
    for b in bins:
        h = sorted(b["target_h"])
        mode = max(b["modes"], key=b["modes"].get)
        state = max(b["states"], key=b["states"].get)
        print(f"{b['t0']:>5g}-{b['t1']:<5g}  {b['people']:>6}  {(f'{h[len(h) // 2]:.0f}' if h else '-'):>11}  "
              f"{mode:<8} {state:<12} {'; '.join(b['events'])}")
    print(f"suggested --start: {sug['start']}  ({sug['why']}); --duration default {DEFAULT_DURATION:g} s")
    return sug


# ---- running the stages (each one replay.py) ----

def replay_cmd(stage, source, out_dir, max_frames=0, lock_id=""):
    cmd = [sys.executable, str(HERE / "replay.py"), "--source", str(source), *stage["flags"], "--label", stage["label"],
           "--out", str(out_dir)]
    if lock_id:
        cmd += ["--lock-id", lock_id]
    return cmd + (["--max-frames", str(max_frames)] if max_frames else [])


def stage_dir(out, stage):
    return Path(out).expanduser() / f"stage_{stage['id']}_{stage['slug']}"


def reusable(d, base_cmd, max_frames):
    """A finished replay in d with the same command (bar --max-frames) that covers at least max_frames (0 = all)."""
    rec, info = d / "progression_stage.json", d / "replay_info.json"
    if not (rec.is_file() and info.is_file() and (d / "replay.mp4").is_file() and (d / "commands.csv").is_file()):
        return False
    r, i = json.loads(rec.read_text()), json.loads(info.read_text())
    if r.get("base_cmd") != base_cmd[1:] or i.get("stopped") or "summary" not in i:   # [1:]: any python
        return False
    have = r.get("max_frames", -1)
    return have == 0 or (max_frames != 0 and have >= max_frames)


def run_stages(stages, source, out, max_frames=0, lock_id="", force=False):
    for s in stages:
        d = stage_dir(out, s)
        cmd = replay_cmd(s, source, d, max_frames, lock_id)
        base = replay_cmd(s, source, d, 0, lock_id)
        if not force and reusable(d, base, max_frames):
            print(f"stage {s['id']}: reusing {d} (same command, covers the clip; --force reruns)")
            continue
        print(f"\n=== stage {s['id']}: {s['title']} ===\n  " + " ".join(cmd[1:]))
        p = subprocess.run(cmd, cwd=HERE)
        if p.returncode != 0:
            raise SystemExit(f"STOP: stage {s['id']}'s replay failed (exit {p.returncode}, see above). Nothing after it ran.")
        (d / "progression_stage.json").write_text(json.dumps(dict(base_cmd=base[1:], max_frames=max_frames), indent=1))


# ---- what each stage measured in the clip ----

def _rows(d):
    with open(d / "commands.csv", newline="") as fh:
        return list(csv.DictReader(fh))


def clip_metrics(rows, start, end):
    """CLIP_DEFINITIONS, from a replay's commands.csv rows."""
    first = next((i for i, r in enumerate(rows) if not replay._no_target(r["target_id"])), None)
    idx = [i for i, r in enumerate(rows) if start <= float(r["t_s"]) < end]
    after = [i for i in idx if first is not None and i >= first]
    seen = sum(1 for i in after if rows[i].get("target_x1") not in (None, ""))
    ids = []
    for i in idx:
        t = rows[i]["target_id"]
        if not replay._no_target(t) and t not in ids:
            ids.append(t)
    det = sorted(float(rows[i]["det_ms"]) for i in idx if i >= WARMUP_ROWS and rows[i].get("det_ms") not in (None, ""))
    return dict(frames=len(idx), frames_after_first_lock=len(after),
                target_box_pct=round(100.0 * seen / len(after), 1) if after else None,
                target_ids=len(ids), relocks=sum(1 for i in idx if rows[i].get("lock_event") == "reacquired_reid"),
                det_ms_median=round(det[len(det) // 2], 1) if det else None)


def stage_record(stage, d, start, end, until=None):
    """until: the clip's last time the replay must reach (min(end, the flight's last t_s)); STOPS if it doesn't."""
    if not (d / "replay_info.json").is_file() or not (d / "commands.csv").is_file():
        raise SystemExit(f"STOP: stage {stage['id']}: no finished replay in {d} (run without --render-only)")
    info = json.loads((d / "replay_info.json").read_text())
    if info.get("stopped"):
        raise SystemExit(f"STOP: stage {stage['id']}'s replay stopped early: {info['stopped']}")
    rows = _rows(d)
    if until is not None and (not rows or float(rows[-1]["t_s"]) < until - 1.0):
        raise SystemExit(f"STOP: stage {stage['id']}'s replay in {d} ends at t {rows[-1]['t_s'] if rows else '?'} s, "
                         f"before the clip ends ({until:g} s): rerun without --render-only")
    s = info.get("summary", {})
    keep = ("frames", "target_lost_pct", "target_ids_used", "person_track_ids", "reid_relocks", "locks_placed",
            "first_lock_t_s", "det_ms_after_warmup")
    return dict(id=stage["id"], title=stage["title"], change=stage["change"], label=stage["label"],
                replay_dir=str(d), flags=stage["flags"],
                deviations=[(x["name"], x["actual"]) for x in info["preflight"]["deviations"]],
                detector=info.get("detector", {}).get("summary"), cutoffs=info.get("cutoffs"),
                tracker=info.get("tracker", {}).get("file"), reid=info.get("reid"),
                lock_source=info.get("lock_source"), lock=info.get("lock"),
                clip=clip_metrics(rows, start, end), replay_summary={k: s.get(k) for k in keep})


def caption_lines(i, n, rec):
    c, cut = rec["clip"], rec["cutoffs"] or {}
    seen = ("no lock yet" if c["target_box_pct"] is None else f"target boxed {c['target_box_pct']:.0f}% of the clip")
    det = "" if c["det_ms_median"] is None else f"  |  detector {c['det_ms_median']:.0f} ms/frame"
    return [f"Stage {rec['id']} ({i}/{n}): {rec['title']}",
            f"{rec['detector']}  |  cutoffs {cut.get('person', '?')} / {cut.get('vehicle', '?')}  |  tracker {rec['tracker']}",
            f"{seen}  |  {c['target_ids']} target ID{'s' if c['target_ids'] != 1 else ''}  |  "
            f"{c['relocks']} re-ID re-lock{'s' if c['relocks'] != 1 else ''}{det}"]


# ---- the video ----

def _bar(W, lines, h=CAP_H):
    bar = np.full((h, W, 3), 25, np.uint8)
    for k, (txt, sc, th) in enumerate(zip(lines, (0.85, 0.6, 0.6), (2, 1, 1))):
        cv2.putText(bar, txt, (12, 30 + 30 * k), 0, sc, (255, 255, 255) if k != 2 else (120, 255, 120), th)
    return bar


def card(W, H, lines, big=0):
    img = np.zeros((H, W, 3), np.uint8)
    y = H // 2 - 24 * len(lines)
    for k, txt in enumerate(lines):
        sc, th = (1.2, 2) if k == big else (0.7, 1)
        (tw, _), _ = cv2.getTextSize(txt, 0, sc, th)
        cv2.putText(img, txt, (max((W - tw) // 2, 10), y), 0, sc, (255, 255, 255), th)
        y += 56 if k == big else 36
    return img


def summary_card(W, H, records):
    """The last card: one row per stage, title on the left, the clip's numbers in a column on the right."""
    img = np.zeros((H, W, 3), np.uint8)
    head = "What each stage measured in this clip"
    (tw, _), _ = cv2.getTextSize(head, 0, 1.0, 2)
    y = max(H // 2 - 34 * len(records) // 2 - 40, 50)
    cv2.putText(img, head, ((W - tw) // 2, y), 0, 1.0, (255, 255, 255), 2)
    x0, x1 = 40, W // 2 + 60
    for rec in records:
        y += 40
        c = rec["clip"]
        nums = (("no lock" if c["target_box_pct"] is None else f"target boxed {c['target_box_pct']:.0f}%")
                + f"   IDs {c['target_ids']}   re-locks {c['relocks']}"
                + ("" if c["det_ms_median"] is None else f"   detector {c['det_ms_median']:.0f} ms"))
        title = rec["title"]
        while cv2.getTextSize(f"{rec['id']}  {title}", 0, 0.6, 1)[0][0] > x1 - x0 - 20 and len(title) > 10:
            title = title[:-2]
        if title != rec["title"]:
            title = title.rstrip(" ,:") + "..."
        cv2.putText(img, f"{rec['id']}  {title}", (x0, y), 0, 0.6, (255, 255, 255), 1)
        cv2.putText(img, nums, (x1, y), 0, 0.6, (120, 255, 120), 1)
    return img


def clip_picks(rows, start, end, fps):
    """Output frame k (time start + k / fps on the flight's t_s clock) shows replay row picks[k]: the latest row at or
    before that time, as side_by_side does. Rows must cover the window."""
    ts = [float(r["t_s"]) for r in rows]
    n = max(int((end - start) * fps + 1e-9), 0)
    out = []
    for k in range(n):
        j = bisect.bisect_right(ts, start + k / fps + 1e-6) - 1
        out.append(max(j, 0))
    return out


def render(records, out_mp4, start, end, fps=30.0, card_s=2.0, summary_s=6.0, encoder="auto", height=720):
    first = Path(records[0]["replay_dir"]) / "replay.mp4"
    cap = cv2.VideoCapture(str(first))
    w0, h0 = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()
    if not w0 or not h0:
        raise SystemExit(f"STOP: can't read {first}")
    fh = min(height, h0) // 2 * 2
    W = int(round(w0 * fh / h0)) // 2 * 2
    H = fh + CAP_H
    enc = sbs.pick_encoder(encoder)
    out_mp4 = Path(out_mp4)
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    if enc == "ffmpeg":
        proc = subprocess.Popen(sbs.ffmpeg_cmd(out_mp4, W, H, fps), stdin=subprocess.PIPE)
        write = lambda img: proc.stdin.write(img.tobytes())  # noqa: E731
    else:
        vw = cv2.VideoWriter(str(out_mp4), cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H))
        write = vw.write
    frames = 0
    try:
        for i, rec in enumerate(records, 1):
            d = Path(rec["replay_dir"])
            rows = _rows(d)
            if float(rows[-1]["t_s"]) < start:
                raise SystemExit(f"STOP: stage {rec['id']}'s replay ends at t {rows[-1]['t_s']} s, before the clip starts")
            lines = caption_lines(i, len(records), rec)
            for _ in range(int(card_s * fps)):
                write(card(W, H, [f"Stage {rec['id']}", rec["title"], rec["change"]], big=0)); frames += 1
            bar = _bar(W, lines)
            rd = sbs.Reader()
            try:
                for j in clip_picks(rows, start, end, fps):
                    img = rd.get(d / "replay.mp4", j)
                    if img is None:
                        raise SystemExit(f"STOP: {d / 'replay.mp4'} has no frame {j}")
                    write(np.vstack([bar, cv2.resize(img, (W, fh))])); frames += 1
            finally:
                rd.close()
        summ = summary_card(W, H, records)
        for _ in range(int(summary_s * fps)):
            write(summ); frames += 1
    finally:
        if enc == "ffmpeg":
            proc.stdin.close()
            if proc.wait() != 0:
                raise SystemExit("STOP: ffmpeg failed (see above); retry with --encoder opencv")
        else:
            vw.release()
    return dict(out=str(out_mp4), frames=frames, seconds=round(frames / fps, 1), size=[W, H], encoder=enc)


def main(argv=None):
    ap = argparse.ArgumentParser(description="The progression video: one flight replayed through each stage of the build.")
    ap.add_argument("--source", required=True, help="a live_follow.py flight folder (follow.csv, video_*.mp4, boxes.jsonl)")
    ap.add_argument("--out", default=None, help="output folder (default: <source>/progression)")
    ap.add_argument("--timeline", action="store_true", help="print what happens when in the flight (no model) and stop")
    ap.add_argument("--start", type=float, default=None, help="clip start, flight seconds (t_s); default: --timeline's suggestion")
    ap.add_argument("--duration", type=float, default=DEFAULT_DURATION, help="clip length per stage, seconds")
    ap.add_argument("--stages", default=",".join(DEFAULT_STAGES), help="comma list of stage ids (" + ", ".join(s["id"] for s in STAGES) + ")")
    ap.add_argument("--lock-id", default="", help="passed to every replay (default: the flight's recorded click)")
    ap.add_argument("--check", action="store_true", help="only check every stage (weights on disk, labels, deviations)")
    ap.add_argument("--render-only", action="store_true", help="don't run replays: render from the stage folders in --out")
    ap.add_argument("--force", action="store_true", help="rerun every stage's replay even if a matching one is there")
    ap.add_argument("--card-s", type=float, default=2.0, help="title card before each stage, seconds (0 = none)")
    ap.add_argument("--summary-s", type=float, default=6.0, help="summary card at the end, seconds (0 = none)")
    ap.add_argument("--fps", type=float, default=30.0)
    ap.add_argument("--encoder", choices=["auto", "ffmpeg", "opencv"], default="auto")
    args = ap.parse_args(argv)
    src = Path(args.source).expanduser()
    stages = stage_by_id([x.strip() for x in args.stages.split(",") if x.strip()])
    if args.timeline:
        print_timeline(src)
        return None
    for s in stages:                                 # every stage checked before any replay runs
        r = stage_check(s)
        print(f"stage {s['id']} check OK: " + (", ".join(f"{n} {v!r}" for n, v in
                                                          ((d["name"], d["actual"]) for d in r["deviations"]))
                                                or "no deviation (what flies)"))
    if args.check:
        return None
    rows = flight_rows(src)
    sug = None
    if args.start is None:
        _, sug = timeline(src)
        if sug["start"] is None:
            raise SystemExit(f"STOP: no --start and no suggestion ({sug['why']})")
        args.start = sug["start"]
        print(f"--start {args.start} ({sug['why']})")
    end = args.start + args.duration
    last_t = float(rows[-1]["t_s"])
    if args.start >= last_t:
        raise SystemExit(f"STOP: --start {args.start} is after the flight's last frame (t {last_t} s)")
    max_frames = frames_before(rows, end)
    out = Path(args.out).expanduser() if args.out else src / "progression"
    print(f"clip: t {args.start:g}-{min(end, last_t):g} s; each replay runs "
          f"{max_frames or len(rows)} of {len(rows)} frames (from the flight's start)")
    if not args.render_only:
        run_stages(stages, src, out, max_frames, args.lock_id, args.force)
    records = [stage_record(s, stage_dir(out, s), args.start, end, min(end, last_t)) for s in stages]
    for rec in records:
        if not rec["replay_summary"].get("locks_placed"):
            print(f"NOTE: stage {rec['id']}: no lock was placed ({rec['lock_source']}); its clip shows no target")
    vid = render(records, out / "progression.mp4", args.start, min(end, last_t + 1e-3), args.fps, args.card_s,
                 args.summary_s, args.encoder)
    doc = dict(program="progression.py", source=str(src), clip=dict(start=args.start, end=round(min(end, last_t), 3),
               duration=args.duration, suggestion=sug), max_frames=max_frames, lock_id=args.lock_id or None,
               stages=records, clip_definitions=CLIP_DEFINITIONS, video=vid)
    (out / "progression.json").write_text(json.dumps(doc, indent=1, default=str))
    print(f"\nsaved {vid['out']} ({vid['seconds']} s, {vid['size'][0]}x{vid['size'][1]}, {vid['encoder']}) + "
          f"{out / 'progression.json'}")
    for rec in records:
        print("  " + " | ".join(caption_lines(0, 0, rec)[1:]) + f"   <- stage {rec['id']}")
    return doc


if __name__ == "__main__":
    main()
