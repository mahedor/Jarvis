#!/usr/bin/env python3
"""LIVE follow-me on the ANAFI:  video -> detector + tracker -> controller -> drone, with you as the safety pilot.

Run in WSL (Olympe env + ultralytics):
  python live_follow.py                                          # real drone (INT8 detector + OSNet re-ID; stops if either is missing)
  python live_follow.py --fake --fake-detector --seconds 20      # no drone, no model: tests the loop + safety logic

Pre-flight self-check (11-26): before anything flies, the settings about to run (detector, INT8, precision read from
the model files, cutoffs source, tracker, input size, re-ID, match_sim, re-lock margin, drone profile, click-to-lock,
search) are compared with flight_decisions.json.
Any difference STOPS the program unless --off-decisions is passed; the result (pass, or the deliberate deviations) goes
into drone.json. --fake-detector skips the detector, precision, tracker and input-size checks, --fake skips the
drone-profile and click-to-lock checks. drone.json also records `detector` (precision, backend, input shape and the
export's own record: metadata.yaml, FakeQuantize layers, calibration) and `tracker` (the yaml's settings).

It starts in MANUAL (same keys as record.py). Follow mode only runs when YOU turn it on, and any movement key
takes control back instantly.
  T takeoff   L land   Q quit (lands first)   SPACE hover + MANUAL
  W/S A/D R/F Z/C (or arrows) fly by hand -> always switches to MANUAL
  CLICK a box to lock onto it (person or vehicle); nothing locks without a click (11-20).
  M  toggle FOLLOW. Lock-on + re-ID also run in MANUAL: the clicked target and its re-ID gallery carry over when
     FOLLOW turns on.   N  new lock (forget target + gallery)
  1/2/3 manual speed 20/35/50 %    G/B gimbal up/down 5 deg
  Two drones (lookhere.py, 11-22; needs --share-file or --mqtt):
  P  (overseer) point mode: the next click shares that ground spot instead of locking a box
  V  (worker) LOOK at the shared spot: hover in place, turn + tilt the camera only
  O  (overseer) share the TRACKED target: while the clicked/followed person is in view, their ground spot is
     re-shared twice a second, so a worker in LOOK (V) keeps turning to watch them (11-22)
  X  (worker) GO to the shared spot: turn to face it, fly slowly, stop lookhere.STOP_M short, keep height
     Any movement key, SPACE or L takes back control (MANUAL).

Safety rules in FOLLOW (all of them make the drone HOVER, i.e. send zero sticks):
  - target lost for more than LOST_S seconds           - detections older than STALE_S (detector stalled)
  - no video for more than 1 s (also drops to MANUAL)  - battery below --min-battery (also drops to MANUAL)
  - forward/back and yaw are capped at --max-speed %;  height is never changed (gaz = 0)
Every frame + command is logged to ~/follow_logs/<timestamp>_<drone>/ (kept out of the repo and OneDrive): clean video
chunks, overlay_*.mp4 (the on-screen view with boxes, exactly as shown live), follow.csv, boxes.jsonl, drone.json,
detector.csv (11-27: one row per detector cycle: box age, detector period, model.track and tracker.update times; see
CYCLE_COLS; follow.csv's det_n / track_ms say which cycle each frame row used).
Detection runs in a background thread on the newest frame, so keys and stick commands never wait for the model.

Comparison flights (11-27, for flight_vs_bench.py): --tracker bytetrack_tuned.yaml / botsort_reid_cmc_tuned.yaml fly a
tuned bench setup instead of the decided botsort_tuned.yaml. Only with --off-decisions AND --label naming the file
(e.g. --label "comparison bytetrack_tuned.yaml"); the label and the bench row go into drone.json and the flight log.
"""
import argparse
import csv
import json
import os
import sys
import threading
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

import record                       # connect_real / connect_fake (Olympe I/O, tested 2026-10-25)
import replay                       # Controller, draw, box_at (shared drawing/controller pieces). replay.py's own
                                    # program imports THIS module for every decided setting (11-26: one source)
import geo                          # one-drone map position: target box -> metres N/E of takeoff (2026-11-08)
import lockon                       # lock-on: gallery of re-ID vectors, verified re-acquisition (2026-11-10)
import lookhere                     # two drones: share a clicked ground spot, look at it / go there (2026-11-22)

HOLD = 0.3
STALE_S = 0.6
LOST_S = 1.0        # Michael 11-26: "We can keep the 1 second spin": hover LOST_S after the target is lost, then start
                    # the spin search. Unchanged since the first commit (ce5675a); in flight_decisions.json as lost_s.
SPEEDS = {ord("1"): 20, ord("2"): 35, ord("3"): 50}
ARROWS = {65362: "up", 65364: "down", 65361: "yaw_l", 65363: "yaw_r"}
MOVES = {"w": dict(pitch=1), "s": dict(pitch=-1), "a": dict(roll=-1), "d": dict(roll=1),
         "r": dict(gaz=1), "f": dict(gaz=-1), "z": dict(yaw=-1), "c": dict(yaw=1)}
ARROW_MOVES = {"up": dict(gaz=1), "down": dict(gaz=-1), "yaw_l": dict(yaw=-1), "yaw_r": dict(yaw=1)}
GIMBAL_PERIOD_S = 0.3
GIMBAL_MIN, GIMBAL_MAX = -90.0, 0.0


# One row per detector cycle in <run>/detector.csv (11-27, for flight_vs_bench.py: how laptop bench timings translate to
# flight). Timing only: nothing here changes what the detector, tracker or follow logic do. All in ms except t_s.
#   det_n       cycle number (1 = first result); follow.csv's det_n says which cycle's boxes each frame row used
#   t_s         when the result was published, seconds on follow.csv's t_s clock
#   box_age_ms  frame arrival -> result published (how old the boxes are when the loop first sees them)
#   cycle_ms    previous result -> this result (the detector's period; 1000 / cycle_ms = detector FPS)
#   busy_ms     this cycle's work: model.track + re-ID embedding (= det_ms + embed_ms + bookkeeping)
#   idle_ms     previous result -> this cycle started (waiting for a new frame)
#   queue_ms    frame arrival -> this cycle started
#   det_ms      model.track wall time (pre-process + inference + NMS + tracker), as follow.csv's det_ms
#   pre_ms / infer_ms / post_ms   Ultralytics' own split of that (results.speed; the tracker is NOT in post_ms)
#   track_ms    tracker.update alone (camera-motion compensation and any tracker re-ID inside), the same call
#               time_trackers.py times on the laptop bench. Empty on cycle 1 (the tracker is created inside it).
#   embed_ms    lock-on's OSNet embedding of the crops it asked for (0 when it asked for none)
#   n_boxes     boxes kept after the per-class cutoffs
DETECTOR_CSV = "detector.csv"
CYCLE_COLS = ("det_n", "t_s", "box_age_ms", "cycle_ms", "busy_ms", "idle_ms", "queue_ms", "det_ms", "pre_ms",
              "infer_ms", "post_ms", "track_ms", "embed_ms", "n_boxes")


def _r(v, nd=2):
    return None if v is None else round(float(v), nd)


class Detector(threading.Thread):
    """Runs model.track on the newest frame it is given; publishes (tracks, names, frame_time, ms) and, per cycle, a
    timing record (CYCLE_COLS; pop_cycles() hands them to the main loop, which writes detector.csv)."""
    def __init__(self, model_path, tracker, imgsz, cutoffs, fake=False, embedder=None, want_fn=None):
        super().__init__(daemon=True)
        self.fake = fake
        self.embedder, self.want_fn = embedder, want_fn     # re-ID: only the crops lock-on asks for (usually 0-1)
        self.vecs, self.embed_ms = {}, 0.0
        self.lock, self.new = threading.Lock(), threading.Event()
        self.frame = self.frame_t = None
        self.result = ([], {0: "person"}, 0.0, 0.0)
        self.stop_flag = False
        self.n_cycles, self.cycle, self.cycles = 0, None, []   # timing records (11-27): current one + not yet written
        self.timing = {}                                      # the last process() call's split (pre/infer/post/track)
        self._track_ms = None                                 # set by the timed tracker.update wrapper
        self.tracker_info = None                              # what Ultralytics actually built (type, re-ID encoder)
        self.person_cut, self.vehicle_cut = cutoffs
        if not fake:
            from ultralytics import YOLO
            self.model = YOLO(model_path)
            self.names = self.model.names
            # the model keeps everything above the lower cutoff; keep_box then applies each class's own cutoff
            self.args = dict(persist=True, tracker=tracker, imgsz=imgsz, conf=min(cutoffs), verbose=False)
        else:
            self.names = {0: "person"}

    def submit(self, frame, t):
        with self.lock:
            self.frame, self.frame_t = frame, t
        self.new.set()

    def latest(self):
        with self.lock:
            return self.result

    def _fake_tracks(self, img):
        # finds the orange ball record.FakeDrone draws and calls it person #1
        m = cv2.inRange(img, (0, 150, 200), (60, 255, 255))
        ys, xs = np.nonzero(m)
        if len(xs) == 0:
            return []
        x1, x2, y1, y2 = xs.min(), xs.max(), ys.min(), ys.max()
        return [(float(x1), float(y1 - 60), float(x2), float(y2 + 60), 1, 0, 0.9)]

    def process(self, img, t):
        """One detector pass: track + per-class cutoffs, then re-ID vectors for the crops lock-on asks for.
        -> (tracks, det_ms, vecs, embed_ms). The live thread calls this on the newest frame; replay.py calls it on
        every recorded frame, so both run exactly this code."""
        t0 = time.time()
        self._track_ms = None
        speed = {}
        if self.fake:
            tracks = self._fake_tracks(img)
        else:
            r = self.model.track(img, **self.args)[0]
            speed = getattr(r, "speed", None) or {}
            tracks = []
            if r.boxes is not None and r.boxes.id is not None:
                for b, tid, cls, cf in zip(r.boxes.xyxy.cpu().numpy(), r.boxes.id.cpu().numpy().astype(int),
                                           r.boxes.cls.cpu().numpy().astype(int), r.boxes.conf.cpu().numpy()):
                    if keep_box(self.names.get(int(cls), ""), float(cf), self.person_cut, self.vehicle_cut):
                        tracks.append((*b.tolist(), int(tid), int(cls), float(cf)))
        det_ms = (time.time() - t0) * 1000
        self.timing = dict(pre_ms=speed.get("preprocess"), infer_ms=speed.get("inference"),
                           post_ms=speed.get("postprocess"), track_ms=self._track_ms)
        if not self.fake:
            self._time_tracker()                         # after det_ms: its own (tiny) cost is never in the timing
        vecs, t1 = {}, time.time()
        if self.embedder is not None and self.want_fn is not None and tracks:
            ids = set(self.want_fn(tracks, t, img.shape[1], img.shape[0]))
            sel = [tr for tr in tracks if tr[4] in ids]
            if sel:
                try:
                    V = self.embedder(img, [tr[:4] for tr in sel])
                    vecs = {tr[4]: V[i] for i, tr in enumerate(sel)}
                except Exception as ex:                  # noqa: BLE001 - re-ID must never kill the detector
                    print("re-ID embed failed:", ex)
        return tracks, det_ms, vecs, (time.time() - t1) * 1000

    def _time_tracker(self):
        """Wrap the tracker Ultralytics built inside model.track so each update() call is timed (self._track_ms).
        The wrapper only measures and passes every argument and the result through: the tracker behaves the same.
        Installed once, after the call that created the tracker (persist=True keeps that tracker for the run)."""
        trks = getattr(getattr(self.model, "predictor", None), "trackers", None)
        if not trks or getattr(trks[0], "_followme_timed", False):
            return
        trk, orig = trks[0], trks[0].update

        def timed_update(*a, **k):
            t0 = time.perf_counter()
            try:
                return orig(*a, **k)
            finally:
                self._track_ms = (time.perf_counter() - t0) * 1000
        trk.update, trk._followme_timed = timed_update, True
        enc, targs = getattr(trk, "encoder", None), getattr(trk, "args", None)
        self.tracker_info = dict(tracker_class=type(trk).__name__,
                                 with_reid=bool(getattr(targs, "with_reid", False)),
                                 reid_model=str(getattr(targs, "model", None)) if getattr(targs, "with_reid", False) else None,
                                 reid_encoder=type(enc).__name__ if enc is not None else None,
                                 reid_device=str(getattr(enc, "device", getattr(targs, "device", None))) if enc is not None else None,
                                 gmc_method=getattr(targs, "gmc_method", None))

    def run(self):
        prev_end = None
        while not self.stop_flag:
            if not self.new.wait(0.2):
                continue
            self.new.clear()
            with self.lock:
                img, t = self.frame, self.frame_t
            t_start = time.time()
            tracks, det_ms, vecs, embed_ms = self.process(img, t)
            t_end = time.time()
            cyc = dict(det_n=self.n_cycles + 1, t_end=t_end, box_age_ms=(t_end - t) * 1000,
                       cycle_ms=None if prev_end is None else (t_end - prev_end) * 1000, busy_ms=(t_end - t_start) * 1000,
                       idle_ms=None if prev_end is None else (t_start - prev_end) * 1000, queue_ms=(t_start - t) * 1000,
                       det_ms=det_ms, **self.timing, embed_ms=embed_ms, n_boxes=len(tracks))
            prev_end = t_end
            with self.lock:
                self.result = (tracks, self.names, t, det_ms)
                self.vecs, self.embed_ms = vecs, embed_ms
                self.n_cycles, self.cycle = cyc["det_n"], cyc
                self.cycles.append(cyc)

    def latest_full(self):
        """latest() plus the timing record of that same result (one lock, so the two always belong together)."""
        with self.lock:
            return (*self.result, self.cycle)

    def pop_cycles(self):
        """Timing records published since the last call (the main loop writes them to detector.csv)."""
        with self.lock:
            out, self.cycles = self.cycles, []
        return out

    def latest_vecs(self):
        with self.lock:
            return self.vecs, self.embed_ms


SEARCH_YAW = 25.0   # % of max yaw while searching. Michael 2026-11-29 13:09 PST: "let's spin slower"; ~13:25 PST he
                    # chose "25% (~21 deg/s)" (the option: "Half speed: ~17 s per turn, ~3-3.7 s in view. Both turns ~34 s,
                    # so the 40 s search timeout goes to 60 s."). Was 50.0 (Michael 2026-11-14: "yaw pretty quickly...
                    # a 360 relatively quickly"), measured ~43 deg/s in the Nov 22 and Nov 28 telemetry, ~1.4-1.85 s
                    # in view per pass; OSNet scored his spinning views 0.57-0.71 vs 0.80-0.84 still (11-28 flight).
                    # UNTESTED: that yaw scales linearly with % (~21 deg/s is 43 / 2, not measured) and that turning
                    # slower raises his scores; nothing has flown at 25% yet. In flight_decisions.json as search_yaw.
                    # Still: yaw only (roll = pitch = gaz = 0, "it SHOULDN'T change its coordinates", 11-14), NOT
                    # capped by --max-speed (that cap is for following, which moves the drone; this only spins it)
SEARCH_DEG = 360.0  # one full turn per direction, measured from drone_yaw_deg telemetry
SEARCH_BOTH = True  # Michael 2026-11-14: spin one way (toward the side last seen), then the other way, then hover
SEARCH_S = 60.0     # safety timeout for the whole search if telemetry is missing or turns are slow; then hover.
                    # Michael 2026-11-29 ~13:25 PST, with the slower spin: "the 40 s search timeout goes to 60 s" (both
                    # turns ~34 s at ~21 deg/s, if linear; at 40 s the timeout was ~2x the ~17 s two turns took at 50%).
                    # Was 40.0. In flight_decisions.json as search_s.
                    # Counts SPINNING time only (11-28): the deadline moves out by the time spent in stop-and-look pauses
# No RETRY_S wait while spinning (Michael 2026-11-28 16:35 PST: "let's also drop the 2-second wait for spins"): during
# the spin search a refused track is looked at again every lockon.RECHECK_S (0.3 s) for as long as it is in view, not
# every RETRY_S (2.0 s); following / hovering keep RETRY_S. In flight_decisions.json as retry_during_search = false.
RETRY_DURING_SEARCH = False
# Stop-and-look (Michael approved 2026-11-28 16:29 PST, after the 11-28 flight: OSNet scored him 0.57-0.71 on every
# spinning pass, below the then match_sim 0.79, and 0.80-0.84 from still views; every re-lock came in the post-spin hover).
# NOT the default (Michael 16:35 PST): an opt-in comparison mode, --search-mode pause, a decisions deviation that needs
# --off-decisions and a --label naming it (search_mode_problem). The default is the plain two-way spin.
SEARCH_MODES = ("spin", "pause")
SEARCH_MODE = "spin"   # in flight_decisions.json as search_mode
# --search-mode pause: when a usable candidate (lockon.search_candidates: a clean person box, not already refused) comes into view while
# spinning, stop (yaw 0, nothing else changes), wait SEARCH_SETTLE_S, let lock-on take CHECKS_PER_TRACK fresh looks,
# and resume the spin when it re-locks (-> FOLLOW), refuses, the track leaves view, or SEARCH_PAUSE_S runs out.
# One pause per track id per search. Both values chosen 11-28, not measured:
SEARCH_PAUSE_S = 2.0   # chosen 11-28, not measured: settle 0.5 + 3 looks >= RECHECK_S 0.3 apart (~1.1 s) + detector
                       # and result latency, with margin; short enough that a refused stranger costs little
SEARCH_SETTLE_S = 0.5  # chosen 11-28, not measured: no look until this long after the stop command, so the looks are
                       # of a still (decelerated) view, not the spinning one that scored low


class FollowLogic:
    """Decides the stick command in FOLLOW mode. Pure logic (no I/O) so the safety rules can be tested.

    Target choice and re-acquisition live in lockon.TargetLock (2026-11-10): a lost target is only re-locked onto a
    person whose re-ID vector matches the target's gallery; without a gallery it stays lost (no nearest-box guess).
    Lost for < lost_s: hover (the tracker often gets them back under the same ID). Then spin IN PLACE toward the side
    they were last seen, at search_yaw (SEARCH_YAW 25%, slower since Michael 2026-11-29), for one full 360 (or search_s
    at most), re-ID checking everyone who comes into view (Michael 2026-11-14). Then hover until picked again. Only yaw changes while searching: no roll/pitch/gaz.
    While spinning (and paused), lock-on looks at refused tracks every RECHECK_S, without the RETRY_S wait
    (retry_during_search False, Michael 11-28). Stop-and-look (--search-mode pause, opt-in; search_pause_s > 0): a
    usable candidate appearing mid-spin stops the spin (yaw 0) for up to search_pause_s so lock-on looks at it from a
    still view; see SEARCH_PAUSE_S. turned_deg keeps counting real (telemetry) rotation, also while paused; search_s
    counts spinning time only.
    """
    def __init__(self, person_ids, max_speed, lost_s=LOST_S, stale_s=STALE_S, search_s=SEARCH_S,
                 search_yaw=SEARCH_YAW, match_sim=lockon.MATCH_SIM, search_deg=SEARCH_DEG, search_both=SEARCH_BOTH,
                 auto_lock=False, search_pause_s=0.0, search_settle_s=SEARCH_SETTLE_S,
                 retry_during_search=RETRY_DURING_SEARCH):
        self.ctrl = replay.Controller()
        self.person_ids, self.max_speed, self.lost_s, self.stale_s = person_ids, max_speed, lost_s, stale_s
        self.search_s, self.search_yaw, self.search_deg, self.search_both = search_s, search_yaw, search_deg, search_both
        self.search_pause_s, self.search_settle_s = search_pause_s, search_settle_s   # pause_s 0 = no stop-and-look
        self.retry_during_search = retry_during_search
        self._in_spin = False
        self._yaw_prev, self.turned_deg = None, 0.0
        self._new_search()
        self.lock = lockon.TargetLock(person_ids, match_sim=match_sim, auto_lock=auto_lock)
        self.last_seen = None
        self.event = ""
        self._fed_det_t = None

    # the rest of live_follow (drawing, logging) reads these
    target_id = property(lambda self: self.lock.target_id)
    picked_by = property(lambda self: self.lock.picked_by)
    last_box = property(lambda self: self.lock.last_box)

    def _new_search(self):
        """Forget the stop-and-look bookkeeping of the current search (target found, FOLLOW resumed, reset)."""
        self.pause = None              # dict(tid, t0) while stopped to look at a candidate
        self.paused_ids = set()        # track ids already paused for in this search (one pause each)
        self.paused_s = 0.0            # time spent in finished pauses this search (search_s excludes it)
        self.pause_end = None          # (tid, why, seconds, end time) of the last pause, shown for 1 s

    def reset(self):
        self.ctrl = replay.Controller(); self.lock.reset(); self.last_seen = None; self.event = ""; self._fed_det_t = None
        self._new_search()

    def pick(self, tid, tracks=None, now=None):
        """now: the clock the rest of the logic runs on (wall clock live; the recorded time in replay.py)."""
        self.lock.pick(tid, tracks, by="you"); self.last_seen = time.time() if now is None else now

    def resume(self, now=None):
        """FOLLOW switched on: fresh controller and search, but KEEP the target + re-ID gallery built so far
        (Michael 2026-11-20: lock-on should already know you before follow mode starts)."""
        self.ctrl = replay.Controller(); self._yaw_prev, self.turned_deg = None, 0.0
        self._new_search()
        if self.lock.target_id is not None and self.lock.lost_since is None:
            self.last_seen = time.time() if now is None else now

    def observe(self, tracks, det_t, now, W, H, vecs=None):
        """MANUAL mode: run lock-on (choose the target, build the gallery, re-lock) but send no commands."""
        self._in_spin = False
        self.lock.retry_wait = True                    # not spinning: refused tracks wait RETRY_S as before
        if det_t is None or now - det_t > self.stale_s:
            return ""
        if det_t == self._fed_det_t:
            vecs = {}
        self._fed_det_t = det_t
        tgt, self.event = self.lock.update(tracks, vecs or {}, det_t, W, H)
        if tgt is not None:
            self.last_seen = now
        return self.event

    def wants_embedding(self, tracks, now, W=None, H=None):
        return self.lock.wants_embedding(tracks, now, W, H)

    def step(self, tracks, det_t, now, W, H, tel, vecs=None):
        """Returns (pcmd dict, info dict). Hover = all zeros. vecs = {track_id: re-ID vector} from the detector.
        After deciding, tells lock-on whether the spin search is running (no RETRY_S wait then, unless
        retry_during_search); the detector thread's next wants_embedding call uses it."""
        self._in_spin = False
        out = self._step(tracks, det_t, now, W, H, tel, vecs)
        self.lock.retry_wait = self.retry_during_search or not self._in_spin
        return out

    def _step(self, tracks, det_t, now, W, H, tel, vecs=None):
        hover = dict(roll=0, pitch=0, yaw=0, gaz=0)
        if det_t is None or now - det_t > self.stale_s:
            return hover, dict(state="STALE -> HOVER", gimbal_delta=0.0, dist=None, method="stale", event="")
        if det_t == self._fed_det_t:                    # the loop runs faster than the detector: use each
            vecs = {}                                  # frame's re-ID vectors once, not every loop iteration
        self._fed_det_t = det_t
        tgt, self.event = self.lock.update(tracks, vecs or {}, det_t, W, H)
        if tgt is None and self.lock.target_id is None:
            return hover, dict(state="NO TARGET (click someone)", gimbal_delta=0.0, dist=None, method="no_target",
                               event=self.event)
        if tgt is None:
            gone = 0.0 if self.last_seen is None else now - self.last_seen
            if self.last_seen is None or gone <= self.lost_s:
                return hover, dict(state="SEARCHING (hover)", gimbal_delta=0.0, dist=None, method="searching",
                                   event=self.event)
            cur = tel.get("drone_yaw_deg") if tel else None
            if cur is not None:                            # accumulate how far we've actually turned
                if self._yaw_prev is not None:
                    self.turned_deg += abs((cur - self._yaw_prev + 180.0) % 360.0 - 180.0)
                self._yaw_prev = cur
            total = self.search_deg * (2 if self.search_both else 1)
            if self.pause is not None:                     # stopped to look: hover until re-lock / refusal / gone / hold
                info = self._pause_step(tracks, now, W, H, tel)
                if info is not None:
                    self._in_spin = True
                    return hover, info
            spun = gone - self.paused_s                    # search_s counts spinning time only
            if spun <= self.lost_s + self.search_s and self.search_yaw > 0 and self.turned_deg < total:
                self._in_spin = True
                self.ctrl.step(None, W, H, tel)
                cand = self._pause_candidate(tracks, W, H)
                if cand is not None:                       # a usable candidate mid-spin: stop and look (11-28)
                    self.pause = dict(tid=cand[4], t0=now)
                    self.paused_ids.add(cand[4])
                    self.lock.fresh_look(cand[4], now + self.search_settle_s)
                    return hover, self._pause_info(cand, 0.0, W, H, tel)
                first = self.lock.last_side(W)                 # first turn: toward where the target was last seen
                direction = first if self.turned_deg < self.search_deg else -first   # second turn: the other way
                yaw = direction * min(self.search_yaw, 100.0)
                state = f"SEARCH (spinning {self.turned_deg:.0f}/{total:.0f} deg)"
                if self.pause_end is not None and now - self.pause_end[3] < 1.0:   # why the last pause ended
                    state = state[:-1] + f"; id {self.pause_end[0]} {self.pause_end[1]} after {self.pause_end[2]:.1f} s)"
                return dict(roll=0, pitch=0, yaw=yaw, gaz=0), dict(state=state,
                                                                   gimbal_delta=0.0, dist=None, method="searching",
                                                                   event=self.event)
            self.ctrl.step(None, W, H, tel)
            return hover, dict(state="LOST -> HOVER", gimbal_delta=0.0, dist=None, method="lost", event=self.event)
        self.last_seen = now
        self._yaw_prev, self.turned_deg = None, 0.0        # found: the next loss starts a fresh 360
        self._new_search()
        c = self.ctrl.step(tgt[:4], W, H, tel)
        cap = lambda v: float(np.clip(v, -self.max_speed, self.max_speed))
        cmd = dict(roll=0, pitch=cap(c["pitch"]), yaw=cap(c["yaw"]), gaz=0)
        return cmd, dict(state="FOLLOWING", gimbal_delta=c["gimbal_delta"], dist=c["dist"], method=c["method"],
                         event=self.event)

    # -- stop-and-look during the spin search (11-28) ---------------------
    def _pause_candidate(self, tracks, W, H):
        """The candidate worth stopping for: a clean person box lock-on would look at, not paused for yet in this
        search, not already refused (its quick looks used up). Biggest box first. None -> keep spinning."""
        if self.search_pause_s <= 0:
            return None
        c = [t for t in self.lock.search_candidates(tracks, W, H)
             if t[4] not in self.paused_ids and not self.lock.refused(t[4])]
        return max(c, key=lambda t: (t[2] - t[0]) * (t[3] - t[1])) if c else None

    def _pause_info(self, cand, el, W, H, tel):
        """Hover info for a pause on `cand`. Michael 11-28 16:39 PST: tilt the gimbal to centre the candidate
        vertically, exactly as FOLLOW does (replay.Controller's gimbal_delta from the vertical offset; live_follow's
        main loop sends it through the same FOLLOW gimbal path). Its yaw / pitch are not used: the sticks stay 0.
        When the pause ends without a re-lock the gimbal is left where it is (the spin's ctrl.step(None) sends no
        tilt), so the camera stays at the height people were last seen at; a re-lock continues from it in FOLLOW."""
        c = self.ctrl.step(cand[:4], W, H, tel)
        return dict(state=f"SEARCH (paused: checking id {cand[4]}, {el:.1f}/{self.search_pause_s:.1f} s)",
                    gimbal_delta=c["gimbal_delta"], dist=None, method="searching", event=self.event)

    def _pause_step(self, tracks, now, W, H, tel):
        """While paused: the hover info, or None once the pause is over (the caller then spins on). A re-lock never
        gets here: lock.update returned the target and step() went to FOLLOWING."""
        tid, el = self.pause["tid"], now - self.pause["t0"]
        cand = next((t for t in tracks if t[4] == tid and t[5] in self.person_ids), None)
        why = ("left view" if cand is None else
               "refused" if self.lock.refused(tid) else
               "not matched in time" if el >= self.search_pause_s else None)
        if why is None:
            return self._pause_info(cand, el, W, H, tel)
        self.paused_s += el
        self.pause, self.pause_end = None, (tid, why, el, now)
        return None


HERE = Path(__file__).resolve().parent
REPO = HERE.parent
INT8_SUFFIX = "_int8_openvino_model"
INT8_MODEL = HERE / "weights" / ("vd_mav_cl_s42" + INT8_SUFFIX)   # live detector (Michael 11-22)

# Detection cutoffs per model, from the F1-max sweep (thresholds_balanced.py, Colab): confidence swept 0.05-0.95 in
# 0.01 steps, IoU >= 0.5, equal-weight average of F1 on VisDrone val, MAVREC val (aerial) and a COCO holdout; one
# cutoff for people, one for all vehicle classes. Michael 11-26: fly at these instead of the old single --conf 0.25
# (Ultralytics' default, never chosen for this model). The numbers are READ from the sweep's own output, committed
# byte-exact from Drive; test_cutoffs_evidence.py recomputes them from the full curves so the two can't drift.
#   .pt models  -> CUTOFFS_FILE      (Oct 28-29 sweep; curves in results/followme_thresholds_balanced.json)
#   INT8 export -> CUTOFFS_FILE_INT8 (11-26 sweep of the INT8 export itself, same method, static 384x640 input;
#                                     curves in results/followme_thresholds_balanced_int8.json). Michael 11-26: fly
#                                     the measured INT8 cutoffs (0.23 / 0.29), not the .pt's (0.24 / 0.28). The Oct 29
#                                     note "INT8 kept the same best cutoffs" was wrong.
# Exact entry names only: <name> or <name>.pt in the .pt file, <name>_int8 in the INT8 file. An INT8 model NEVER
# falls back to its .pt entry. Missing file or entry -> stop, unless --conf-person and --conf-vehicle are both given.
CUTOFFS_FILE = REPO / "results" / "followme_cutoffs_balanced.json"
CUTOFFS_FILE_INT8 = REPO / "results" / "followme_cutoffs_balanced_int8.json"
# Tracker: Ultralytics BoT-SORT (camera-motion compensation on, tracker re-ID off) won the tracker benchmark at its
# default settings (results/followme_tracker_scores.jsonl; Michael 11-26: keep it). Michael 11-27: fly five of its
# settings tuned by the 11-27 sweep (results/followme_tracker_settings_sweep*.json*): botsort_tuned.yaml in this folder =
# Ultralytics' botsort.yaml with only those five changed. Its values must equal the decision record
# (results/followme_tracker_settings_choice.json) or the program stops; plain "botsort.yaml" is Ultralytics' stock file.
TRACKER = "botsort_tuned.yaml"
TRACKER_CHOICE_FILE = REPO / "results" / "followme_tracker_settings_choice.json"
# Comparison trackers (Michael 11-28: fly the fastest and slowest bench setups next to the one that flies, to learn how
# laptop bench timings translate to flight). NOT decided: flying one is a deviation (--off-decisions) and needs a --label
# naming the file. Each yaml = the installed Ultralytics stock file of its tracker + the grid's switches + that row's
# chosen.settings_changed in the tuning summary, exactly time_trackers.py's construction; resolve_tracker STOPS if a
# file differs. file in followme/ -> its row label in the summary (and in the bench JSON time_trackers.py writes).
TUNING_SUMMARY_FILE = REPO / "results" / "followme_tracker_tuning_all_summary.json"
COMPARISON_TRACKERS = {"bytetrack_tuned.yaml": "bytetrack", "botsort_reid_cmc_tuned.yaml": "botsort|reid+|gmc+"}
FLIES_BENCH_ROW = "BoT-SORT + CMC (flies)"     # time_trackers.FLIES_LABEL: the bench row of botsort_tuned.yaml
IMGSZ = 640                 # detector input size: trained, F1-swept and benchmarked at 640; Michael 11-26: keep it.
DECISIONS_FILE = HERE / "flight_decisions.json"
NR = "not recorded"         # what the model files say nothing about (never guessed)


def _rel(p, base=REPO):
    p = Path(p).resolve()
    return p.relative_to(base).as_posix() if p.is_relative_to(base) else str(p)


def load_cutoffs(path=CUTOFFS_FILE):
    """{model_key: {"person": cut, "vehicle": cut, ...}} from the F1-max sweep's cutoffs file; missing -> stop."""
    p = Path(path)
    if not p.is_file():
        sys.exit(f"STOP: F1-max cutoffs file not found: {p}\n"
                 f"  It is committed in results/; restore it, or pass --conf-person and --conf-vehicle on purpose.")
    return json.loads(p.read_text())


def is_int8(model_path):
    return Path(str(model_path)).name.endswith(INT8_SUFFIX)


def cutoffs_file_for(model_path):
    """The evidence file this model's cutoffs come from: the INT8 sweep for an INT8 export, else the .pt sweep."""
    return CUTOFFS_FILE_INT8 if is_int8(model_path) else CUTOFFS_FILE


def cutoff_key(model_path, table):
    """This model's entry in its cutoffs file, by exact name; None if absent. No prefix guessing, no fallback:
    <name>_int8_openvino_model -> "<name>_int8" only; anything else -> "<name>" or "<name>.pt"."""
    stem = Path(str(model_path)).name
    if is_int8(stem):
        key = stem[:-len(INT8_SUFFIX)] + "_int8"
        return key if key in table else None
    return next((k for k in table if stem in (k, k + ".pt")), None)


def resolve_cutoffs(model_path, conf_person=None, conf_vehicle=None, path=None):
    """-> (person, vehicle, source). Explicit values win; else the model's entry in its own cutoffs file
    (cutoffs_file_for; `path` overrides the file, for tests); else stop."""
    if conf_person is not None and conf_vehicle is not None:
        return conf_person, conf_vehicle, "set on the command line"
    path = cutoffs_file_for(model_path) if path is None else path
    table = load_cutoffs(path)
    key = cutoff_key(model_path, table)
    if key is None:
        name = Path(str(model_path)).name
        why = (f" (looked for entry {name[:-len(INT8_SUFFIX)]}_int8; an INT8 model never uses its .pt entry)"
               if is_int8(name) else "")
        sys.exit(f"STOP: no F1-max cutoffs for {name} in {_rel(path)}{why}. "
                 f"Pass --conf-person and --conf-vehicle on purpose.")
    src = f"F1-max sweep for {key}, {_rel(path)}"
    if conf_person is not None or conf_vehicle is not None:
        src += " (one value overridden on the command line)"
    return (conf_person if conf_person is not None else table[key]["person"],
            conf_vehicle if conf_vehicle is not None else table[key]["vehicle"], src)


def load_tracker_choice(path=TRACKER_CHOICE_FILE):
    p = Path(path)
    if not p.is_file():
        sys.exit(f"STOP: tracker settings decision record not found: {p}\n  It is committed in results/; restore it.")
    return json.loads(p.read_text())


def stock_tracker_yaml(tracker_type):
    """The installed Ultralytics' own cfg/trackers/<type>.yaml, as a dict (what make_tracker / model.track start from)."""
    import ultralytics
    import yaml
    return yaml.safe_load((Path(ultralytics.__file__).parent / "cfg" / "trackers" / f"{tracker_type}.yaml")
                          .read_text(encoding="utf-8"))


def comparison_expected(name, summary_path=TUNING_SUMMARY_FILE):
    """What comparison yaml `name` must hold -> (bench row label, full config): the stock yaml of its tracker + the
    grid's switches (time_trackers.parse_label) + the row's chosen.settings_changed (time_trackers.load_summary), i.e.
    exactly what time_trackers.time_setup builds for that row (minus its device pin and the encoder's local path)."""
    import time_trackers as tt
    label = COMPARISON_TRACKERS[name]
    summary, _ = tt.load_summary(summary_path)
    tracker, _, _, ov = tt.parse_label(label)
    cfg = stock_tracker_yaml(tracker)
    cfg.update(ov)
    cfg.update(summary["per_setup"][label]["chosen"]["settings_changed"])
    return label, cfg


def find_reid_encoder(model, dirs=None):
    """The tracker re-ID encoder file on disk, or None. An absolute path must exist; a bare name (yolo26n-cls.pt) is
    looked up where time_trackers.reid_weights looks: followme/weights/, the current folder, Ultralytics' weights_dir.
    Never downloaded here: in the field the laptop is on the drone's Wi-Fi."""
    p = Path(str(model)).expanduser()
    if p.is_absolute():
        return p if p.is_file() else None
    if dirs is None:
        dirs = [HERE / "weights", HERE, Path.cwd()]
        try:
            from ultralytics.utils import SETTINGS
            dirs.append(Path(SETTINGS["weights_dir"]))
        except Exception:                                    # noqa: BLE001
            pass
    return next((Path(d) / p for d in dirs if (Path(d) / p).is_file()), None)


def _with_local_reid(trk, f):
    """A yaml with tracker re-ID on a crop encoder: STOP unless the encoder is on disk; then hand Ultralytics a copy of
    the yaml with its absolute path (written to the temp folder; the committed file is unchanged)."""
    import tempfile
    import yaml
    cfg = trk["settings"]
    enc = find_reid_encoder(cfg["model"])
    if enc is None:
        sys.exit(f"STOP: {f.name} needs the tracker re-ID encoder {cfg['model']}, not found in {HERE / 'weights'}, "
                 f"{Path.cwd()} or Ultralytics' weights folder. Get it at home (internet): cd {HERE} && python -c "
                 f"\"from ultralytics import YOLO; YOLO('weights/{Path(str(cfg['model'])).name}')\"")
    eff = dict(cfg, model=str(enc.resolve()))
    fd, tmp = tempfile.mkstemp(prefix=f"followme_{f.stem}_", suffix=".yaml")
    with os.fdopen(fd, "w", encoding="utf-8") as fh:
        fh.write(f"# effective copy of {f} written by live_follow.resolve_tracker: re-ID model -> its local path\n")
        yaml.safe_dump(eff, fh, sort_keys=False)
    return dict(trk, path=tmp, settings=eff, reid_encoder=str(enc.resolve()))


def resolve_tracker(name, choice_path=TRACKER_CHOICE_FILE, summary_path=TUNING_SUMMARY_FILE):
    """--tracker -> {path: what Ultralytics gets, label: what the decisions check and drone.json see, settings,
    bench_setup: its row in time_trackers.py's bench JSON (files in followme/ only)}.
    A file in followme/ (or an existing path) is used as a file; the decided botsort_tuned.yaml must hold exactly the
    values of its decision record, else STOP; a comparison yaml (COMPARISON_TRACKERS) must equal its construction from
    the tuning summary, else STOP. A yaml with tracker re-ID on a crop encoder STOPS if the encoder is not on disk. Any
    other name is an Ultralytics built-in tracker file (botsort.yaml = stock settings), which the decisions check
    reports as a deviation. Missing botsort_tuned.yaml -> STOP."""
    p = Path(str(name))
    for f in ([p] if p.is_absolute() else [HERE / p] if str(name) == TRACKER else [HERE / p, p]):
        if f.is_file():
            import yaml
            cfg = yaml.safe_load(f.read_text(encoding="utf-8")) or {}
            bench = None
            if f.resolve() == (HERE / TRACKER).resolve():
                chosen = load_tracker_choice(choice_path)["chosen"]
                diff = [f"{k}: file {cfg.get(k)!r}, record {v!r}" for k, v in chosen.items() if cfg.get(k) != v]
                if diff:
                    sys.exit(f"STOP: {TRACKER} differs from its decision record {_rel(choice_path)}:\n  "
                             + "\n  ".join(diff) + "\n  Restore the file, or fly other values from another file "
                             "with --tracker <file> --off-decisions.")
                bench = FLIES_BENCH_ROW
            elif f.name in COMPARISON_TRACKERS and f.resolve().parent == HERE.resolve():
                bench, want = comparison_expected(f.name, summary_path)
                diff = [f"{k}: file {cfg.get(k, '<missing>')!r}, built {want.get(k, '<missing>')!r}"
                        for k in sorted(set(cfg) | set(want)) if cfg.get(k, "<missing>") != want.get(k, "<missing>")]
                if diff:
                    sys.exit(f"STOP: {f.name} differs from its construction (stock {want.get('tracker_type')}.yaml + "
                             f"the {bench!r} row of {_rel(summary_path)}, as time_trackers.py builds it):\n  "
                             + "\n  ".join(diff) + "\n  Restore the file.")
            trk = dict(path=str(f.resolve()), label=_rel(f, HERE), settings=cfg, bench_setup=bench)
            if cfg.get("with_reid") and str(cfg.get("model", "auto")) != "auto":
                trk = _with_local_reid(trk, f)
            return trk
    if str(name) == TRACKER:
        sys.exit(f"STOP: tracker settings file not found: {HERE / TRACKER}. It is committed in followme/; restore it.")
    return dict(path=str(name), label=str(name), settings=None)


def search_mode_problem(args):
    """Stop-and-look flies only as a labelled comparison run, like a comparison tracker (Michael 11-28 16:35 PST: fly
    the no-wait default first, maybe the pause variant later). -> None if OK, else why not."""
    if args.search_mode != SEARCH_MODE and not (args.off_decisions and args.label):
        return (f"--search-mode {args.search_mode} is a comparison mode (not decided; the default is the plain two-way "
                f"spin). Add --off-decisions --label \"comparison search-mode {args.search_mode}\".")
    return None


def comparison_problem(trk, label):
    """A comparison tracker flies only as a labelled comparison flight. -> None if OK, else why not."""
    if Path(trk["label"]).name in COMPARISON_TRACKERS and not label:
        return (f"{trk['label']} is a comparison tracker (not decided): it flies only as a labelled comparison flight. "
                f"Add --off-decisions --label \"comparison {trk['label']}\".")
    return None


def _ov_xml_facts(xml_path):
    """The OpenVINO IR itself: input shape, number of FakeQuantize layers (what INT8 quantization inserts), and the
    NNCF quantization parameters it saved in rt_info. -> (shape or None, count, dict or NR)."""
    import xml.etree.ElementTree as ET
    root = ET.parse(xml_path).getroot()
    shape = next((ly.find("data").get("shape") for ly in root.iter("layer")
                  if ly.get("type") == "Parameter" and ly.find("data") is not None), None)
    fq = sum(1 for ly in root.iter("layer") if ly.get("type") == "FakeQuantize")
    nncf = root.find("rt_info/nncf")
    q = nncf.find("quantization") if nncf is not None else None
    if q is None:
        return shape, fq, NR
    nn = {c.tag: c.get("value") for c in q if c.get("value") is not None}
    if nncf.find("version") is not None:
        nn["nncf_version"] = nncf.find("version").get("value")
    return shape, fq, nn


_QUANTIZE = {"8": "INT8", "int8": "INT8", "16": "FP16", "fp16": "FP16", "32": "FP32", "fp32": "FP32", "none": "FP32"}


def _openvino_precision(d):
    meta_p, xmls = d / "metadata.yaml", sorted(d.glob("*.xml"))
    meta = {}
    if meta_p.is_file():
        import yaml
        meta = yaml.safe_load(meta_p.read_text(encoding="utf-8")) or {}
    a = meta.get("args") if isinstance(meta.get("args"), dict) else {}
    shape, fq, nn = _ov_xml_facts(xmls[0]) if len(xmls) == 1 else (None, NR, NR)
    xml_name = xmls[0].name if len(xmls) == 1 else NR
    # the export's own record first (Ultralytics metadata.yaml: args.int8 / args.half up to 8.4.x, args.quantize later)
    if "quantize" in a:
        prec = _QUANTIZE.get(str(a["quantize"]).lower(), NR)
        src = f"metadata.yaml args.quantize = {a['quantize']!r}"
    elif a.get("int8") is True:
        prec, src = "INT8", "metadata.yaml args.int8 = true"
    elif a.get("half") is True:
        prec, src = "FP16", "metadata.yaml args.half = true"
    elif a.get("int8") is False and a.get("half") is False:
        prec, src = "FP32", "metadata.yaml args.int8 = false, args.half = false"
    elif isinstance(fq, int) and fq > 0:
        prec, src = "INT8", f"{xml_name}: {fq} FakeQuantize layers (metadata.yaml records no precision)"
    else:
        prec, src = NR, "neither metadata.yaml nor the model .xml records it"
    if isinstance(fq, int):                                  # the model file must agree with the record
        if "FakeQuantize" not in src:
            src += f"; {xml_name}: {fq} FakeQuantize layers"
        if (prec == "INT8") != (fq > 0) and prec != NR:
            prec = f"conflict ({src})"
    dims = [x.strip() for x in shape.split(",")] if shape else []
    if a.get("dynamic") is True or (dims and not all(x.isdigit() for x in dims)):
        inp = "dynamic input" + (f" {shape}" if shape else "")
    elif len(dims) == 4:
        inp = f"static {dims[2]}x{dims[3]}"
    elif a.get("dynamic") is False and isinstance(meta.get("imgsz"), list) and len(meta["imgsz"]) == 2:
        inp = f"static {meta['imgsz'][0]}x{meta['imgsz'][1]} (metadata.yaml imgsz)"
    else:
        inp = "input shape " + NR
    export = dict(folder=d.name, metadata_yaml="metadata.yaml" if meta_p.is_file() else NR, model_xml=xml_name,
                  ultralytics_version=meta.get("version", NR), export_date=str(meta.get("date", NR)),
                  args=a or NR, imgsz=meta.get("imgsz", NR), input_shape=shape or NR, fake_quantize_layers=fq,
                  calibration=dict(data=a.get("data", NR), fraction=a.get("fraction", NR), nncf=nn))
    return dict(precision=prec, backend="OpenVINO", input=inp, summary=f"{prec} OpenVINO, {inp}", source=src,
                export=export)


def detector_precision(model_path, imgsz=IMGSZ, fake=False):
    """The precision the detector runs at, read from the model itself (Michael 11-27: quantization must be impossible
    to miss). OpenVINO export folder -> metadata.yaml + the .xml; .pt -> FP32 PyTorch (live_follow passes no half /
    quantize to model.track, and Ultralytics computes a .pt in FP32 unless asked). Anything not recorded says so."""
    if fake:
        return dict(precision="none (--fake-detector)", backend="none", input="none",
                    summary="fake detector (tracks the fake video's ball), no model", source="--fake-detector")
    p = Path(str(model_path))
    if p.name.endswith("_openvino_model"):
        if p.is_dir():
            return _openvino_precision(p)
        return dict(precision=NR, backend="OpenVINO", input=NR, summary=f"{NR} (OpenVINO folder not found)",
                    source=f"{p} not found")
    if p.suffix == ".pt":
        return dict(precision="FP32", backend="PyTorch", input=f"imgsz {imgsz} (--imgsz; a .pt has no fixed input shape)",
                    summary=f"FP32 PyTorch, imgsz {imgsz}",
                    source="a .pt runs in FP32: live_follow passes no half / quantize to model.track")
    return dict(precision=NR, backend=f"unknown ({p.suffix or p.name})", input=NR,
                summary=f"{NR} precision, unknown backend ({p.name})", source=f"no reader for {p.name}")


def precision_lines(rec, model_path):
    """The startup banner lines for the detector (live_follow and replay print the same)."""
    lines = [f"detector: {rec['summary']}  ({_rel(model_path, HERE)})"
             + ("" if rec["precision"] in ("INT8", "none (--fake-detector)") else "   <-- NOT the INT8 model (decided 11-22)")]
    if rec.get("precision") != "none (--fake-detector)":
        lines.append(f"  precision from: {rec['source']}")
    ex = rec.get("export")
    if ex:
        c = ex["calibration"]
        nn = c["nncf"]
        nn_txt = (f"NNCF {nn.get('nncf_version', NR)} preset {nn.get('preset', NR)}, subset_size {nn.get('subset_size', NR)}"
                  if isinstance(nn, dict) else f"NNCF parameters {NR}")
        lines.append(f"  export: Ultralytics {ex['ultralytics_version']} ({ex['export_date'][:10]}), input {ex['input_shape']}; "
                     f"calibration: data {c['data']} (fraction {c['fraction']}), {nn_txt}")
    return lines


TRACKER_KEYS = ("track_high_thresh", "new_track_thresh", "track_low_thresh", "match_thresh", "track_buffer", "fuse_score")


def tracker_line(trk):
    """The startup banner line for the tracker (live_follow and replay)."""
    s = trk["settings"]
    if not s:
        return f"tracker: {trk['label']} (Ultralytics built-in file, its stock settings)"
    line = (f"tracker: {trk['label']} ({s.get('tracker_type')}: " + ", ".join(f"{k} {s.get(k)}" for k in TRACKER_KEYS)
            + (f"; gmc {s.get('gmc_method')}" if "gmc_method" in s else "; no camera-motion compensation")
            + f", re-ID {'on' if s.get('with_reid') else 'off'})")
    if trk.get("reid_encoder"):
        line += f"  re-ID encoder {trk['reid_encoder']}"
    if Path(trk["label"]).name in COMPARISON_TRACKERS:
        line += f"   <-- COMPARISON tracker (bench row {trk.get('bench_setup')!r}), not the decided {TRACKER}"
    return line


def load_decisions(path=DECISIONS_FILE):
    p = Path(path)
    if not p.is_file():
        sys.exit(f"STOP: {p} not found: the pre-flight check has nothing to compare against.")
    return json.loads(p.read_text())["decisions"]


def check_decisions(actual, decisions, modes):
    """Compare what is about to run with flight_decisions.json.
    actual: {decision name: running value}; modes: active test-mode flags, e.g. {"--fake-detector"}.
    A decision is skipped only if one of its skip_with flags is active. A decision live_follow has no reading for
    counts as a deviation (never silently passes).
    -> {"passed": bool, "deviations": [{name, decided, actual, source}], "skipped": [{name, because}], "checked": [...]}"""
    res = dict(passed=True, deviations=[], skipped=[], checked=[])
    for name, d in decisions.items():
        because = [f for f in d.get("skip_with", []) if f in modes]
        if because:
            res["skipped"].append(dict(name=name, because=because))
            continue
        res["checked"].append(name)
        got = actual.get(name, "<no reading in live_follow.py>")
        if got != d["value"]:
            res["deviations"].append(dict(name=name, decided=d["value"], actual=got, source=d["source"]))
    res["passed"] = not res["deviations"]
    return res


def enforce_decisions(result, off_decisions, program="live_follow"):
    """Stop on any deviation unless --off-decisions; -> the record saved in drone.json (live) or replay_info.json.
    program="replay": same check, worded for replay.py (Michael 11-26: replay always matches what we fly unless he
    says otherwise, and any deviation must be brought to his attention -> a banner, not a one-line note)."""
    tag = "replay settings check" if program == "replay" else "pre-flight check"
    if result["passed"]:
        print(f"{tag}: PASS ({len(result['checked'])} decisions"
              + (f"; skipped in this mode: {', '.join(s['name'] for s in result['skipped'])})" if result["skipped"] else ")"))
        return dict(result, off_decisions=off_decisions)
    lines = "\n".join(f"  {x['name']}: decided {x['decided']!r}, about to run {x['actual']!r}" for x in result["deviations"])
    if program == "replay":
        if not off_decisions:
            sys.exit(f"STOP: replay would not run what is flown ({_rel(DECISIONS_FILE)}):\n{lines}\n"
                     f"  Fix it, or pass --off-decisions to replay these deviations on purpose (they are printed, saved "
                     f"in replay_info.json and stamped on every frame of replay.mp4).")
        bar = "#" * 78
        print(f"{bar}\nDEVIATION: this replay does NOT run what is flown (--off-decisions)\n{lines}\n"
              f"  Its commands are not what the drone would do. Saved in replay_info.json and on every frame.\n{bar}")
        return dict(result, off_decisions=True)
    if not off_decisions:
        sys.exit(f"STOP: not flying what was decided ({_rel(DECISIONS_FILE)}):\n{lines}\n"
                 f"  Fix it, or pass --off-decisions to fly these deviations on purpose (they are logged in drone.json).")
    print(f"pre-flight check: DELIBERATE DEVIATIONS (--off-decisions), logged in drone.json:\n{lines}")
    return dict(result, off_decisions=True)


def profile_ok(note):
    """record.apply_profile's answer -> was drone_profile.json really applied? (missing file or a failed setting = no)"""
    return not str(note).startswith("no drone_profile") and "FAILED" not in str(note)


def keep_box(cls_name, conf, person_cut, vehicle_cut):
    """Per-class cutoff: people use the person cutoff, every other class the vehicle cutoff."""
    return conf >= (person_cut if str(cls_name).lower() in replay.PERSON_NAMES else vehicle_cut)


# ---- the flight settings, ONE definition shared by live_follow.py and replay.py (11-26) ----
# Michael 11-26: "replay always matches whatever we're flying, unless I state explicitly otherwise". replay.py builds
# its parser with add_flight_args, its FollowLogic with make_follow_logic, its detector with resolve_detection +
# Detector, and its settings check with running_settings + check_decisions + enforce_decisions. A setting defined
# only in replay.py would be a second source; test_replay.py fails if one appears.

def add_flight_args(ap):
    """Every flag that changes what the detector / lock-on / follow logic does. Both programs call this."""
    ap.add_argument("--model", default=str(INT8_MODEL),
                    help="detector (default: the INT8 OpenVINO model, ~3x faster than .pt; Michael 11-22). No silent "
                         "fallback: if it's missing the program stops. Pass a .pt here only on purpose.")
    ap.add_argument("--tracker", default=TRACKER,
                    help="tracker settings: a yaml in followme/ or a path, else an Ultralytics built-in name (default "
                         "botsort_tuned.yaml, Michael 11-27; botsort.yaml = Ultralytics' stock settings, a deviation)")
    ap.add_argument("--imgsz", type=int, default=IMGSZ)
    ap.add_argument("--conf-person", type=float, default=None,
                    help="person cutoff (default: this model's F1-max from its sweep file: results/followme_cutoffs_balanced_int8.json "
                         "for an INT8 export, results/followme_cutoffs_balanced.json for a .pt)")
    ap.add_argument("--conf-vehicle", type=float, default=None,
                    help="vehicle cutoff (default: same file as --conf-person)")
    ap.add_argument("--max-speed", type=float, default=20.0, help="cap on FOLLOW yaw and forward/back, %% of max")
    ap.add_argument("--follow-dist", type=float, default=replay.FOLLOW_DIST_M, help="metres to keep from the target")
    ap.add_argument("--reid", default="osnet", choices=["osnet", "hist", "none"],
                    help="lock-on appearance model: osnet (default; stops if boxmot/OSNet can't load), hist = colour "
                         "histogram baseline (tests only), none = no re-ID (a lost target is never re-acquired)")
    ap.add_argument("--match-sim", type=float, default=lockon.MATCH_SIM, help="re-ID similarity needed to re-lock (default: results/followme_reid_cutoff.json, 0.70, Michael 2026-11-29; 0.79 on 11-28, 0.70 before)")
    ap.add_argument("--search-s", type=float, default=SEARCH_S, help="max seconds spinning to find a lost target (0 = just hover; default 60, Michael 2026-11-29; 40 before)")
    ap.add_argument("--search-yaw", type=float, default=SEARCH_YAW, help="%% yaw while spinning in place to search (default 25, ~21 deg/s if linear, Michael 2026-11-29: "
                         "\"let's spin slower\"; 50 = ~43 deg/s measured, before)")
    ap.add_argument("--search-deg", type=float, default=SEARCH_DEG, help="degrees per spin direction (360 = one full turn)")
    ap.add_argument("--search-one-way", action="store_true", help="only spin one way (default: one way, then the other)")
    ap.add_argument("--search-mode", default=SEARCH_MODE, choices=SEARCH_MODES,
                    help="spin (default, decided): plain two-way spin. pause: stop-and-look comparison mode (11-28, not "
                         "decided): stop spinning for each new usable person and re-ID them from a still view; needs "
                         "--off-decisions and a --label naming it, e.g. --label 'comparison search-mode pause'")
    ap.add_argument("--fake-detector", action="store_true", help="no model (tracks the fake video's ball)")
    ap.add_argument("--auto-lock", action="store_true",
                    help="lock onto the biggest person without a click (fake-drone tests only; default: click to lock)")
    ap.add_argument("--off-decisions", action="store_true",
                    help="run even though settings differ from flight_decisions.json (on purpose; the deviations are "
                         "logged: drone.json live, replay_info.json + a banner in replay)")
    return ap


def build_parser():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ip", default="192.168.42.1")
    add_flight_args(ap)
    ap.add_argument("--min-battery", type=float, default=25.0)
    ap.add_argument("--calib", default="", help="camera_calib.json from calibrate_camera.py (default: next to this file)")
    ap.add_argument("--out", default=str(Path.home() / "follow_logs"))   # outside the repo/OneDrive: 300+ MB per flight
    ap.add_argument("--fps", type=float, default=30.0)
    ap.add_argument("--fake", action="store_true", help="no drone (synthetic video)")
    ap.add_argument("--fake-stall", type=float, nargs=2, default=(0, 0))
    ap.add_argument("--headless", action="store_true", help="(testing) no window; --script drives the keys")
    ap.add_argument("--script", default="", help="(testing) 't@1,m@2,w@5,m@6,q@9' = key@seconds")
    ap.add_argument("--seconds", type=float, default=0)
    ap.add_argument("--name", default="", help="this drone's name in shared messages (default: its nickname, droneA / droneB)")
    ap.add_argument("--listen", default="", help="name of the drone whose clicked spots this one follows (worker)")
    ap.add_argument("--share-file", default="", help="JSON file used to share clicked spots (both programs on ONE laptop)")
    ap.add_argument("--mqtt", default="", help="MQTT broker host used to share clicked spots (TWO laptops)")
    ap.add_argument("--no-overlay-video", action="store_true",
                    help="don't also record the on-screen view (boxes + labels exactly as shown live) to overlay_*.mp4")
    ap.add_argument("--no-profile", action="store_true", help="don't push drone_profile.json to the drone on connect")
    ap.add_argument("--label", default="",
                    help="marks a deliberate comparison flight (11-27), e.g. 'comparison bytetrack_tuned.yaml'; saved in "
                         "drone.json and the flight log. Needed to fly a comparison tracker; with --off-decisions it must "
                         "name every deviating value (as replay.py's --label)")
    return ap


def resolve_detection(args):
    """Detector must exist (no silent fallback to the .pt, Michael 11-22); cutoffs from the F1-max file.
    -> (person cutoff, vehicle cutoff, source)."""
    if not args.fake_detector and not Path(args.model).exists():
        sys.exit(f"STOP: detector not found: {args.model}\n"
                 f"  Put vd_mav_cl_s42_int8_openvino_model/ in followme/weights/, or pass --model on purpose.")
    return resolve_cutoffs(args.model, args.conf_person, args.conf_vehicle)


def follow_kwargs(args):
    """The FollowLogic settings both programs run with (also the readings the decisions check compares)."""
    return dict(max_speed=args.max_speed, lost_s=LOST_S, stale_s=STALE_S, search_s=args.search_s,
                search_yaw=args.search_yaw, search_deg=args.search_deg, search_both=not args.search_one_way,
                match_sim=args.match_sim, auto_lock=args.auto_lock,
                search_pause_s=SEARCH_PAUSE_S if args.search_mode == "pause" else 0.0,
                retry_during_search=RETRY_DURING_SEARCH)


def make_follow_logic(person_ids, args):
    replay.FOLLOW_DIST_M = args.follow_dist          # the controller reads its follow distance from replay.py
    return FollowLogic(person_ids, **follow_kwargs(args))


def running_settings(args, drone_profile_applied, cutoffs=(None, None), precision=None):
    """{decision name: the value about to run}, for check_decisions. Same function for live and replay.
    cutoffs: the resolved (person, vehicle) pair, used only to describe hand-set cutoffs.
    precision: detector_precision()'s answer if already read (else it is read here from the model files)."""
    fk = follow_kwargs(args)
    cut_p, cut_v = cutoffs
    if precision is None:
        precision = detector_precision(args.model, args.imgsz, fake=args.fake_detector)["precision"]
    return dict(detector_model=_rel(args.model, HERE), detector_int8=is_int8(args.model), detector_precision=precision,
                detection_cutoffs=(_rel(cutoffs_file_for(args.model)) if args.conf_person is None and args.conf_vehicle is None
                                   else f"command line: person {cut_p}, vehicle {cut_v}"),
                tracker=resolve_tracker(args.tracker)["label"], imgsz=args.imgsz, reid=args.reid, match_sim=fk["match_sim"],
                reid_margin=lockon.MARGIN,           # no flag: FollowLogic's TargetLock always runs lockon.MARGIN
                drone_profile_applied=drone_profile_applied, click_to_lock=not fk["auto_lock"],
                search_deg=fk["search_deg"], search_both_ways=fk["search_both"], lost_s=fk["lost_s"],
                search_yaw=fk["search_yaw"], search_s=fk["search_s"],
                search_mode="pause" if fk["search_pause_s"] > 0 else "spin",
                retry_during_search=fk["retry_during_search"])


def draw_follow(img, tracks, names, logic, cmd, info, mode, fps, tel, n, total=0):
    """The on-screen view: boxes, status bar, commands (live window, overlay video and replay.mp4 all use this)."""
    H = img.shape[0]
    c = dict(yaw=cmd["yaw"], pitch=cmd["pitch"], gimbal_delta=0.0, dist=info.get("dist") or 0.0,
             method=info.get("method") if mode == "FOLLOW" and info["state"] == "FOLLOWING" else "searching")
    vis = replay.draw(img.copy(), tracks, names, logic.target_id, c, fps, tel, n, total, logic.picked_by,
                      target_track=logic.lock.target_track(tracks))
    col = (0, 255, 0) if mode == "FOLLOW" and info["state"] == "FOLLOWING" else (0, 200, 255) if mode == "FOLLOW" else (200, 200, 200)
    cv2.putText(vis, f"{mode}: {info['state']}   (M follow on/off, N new lock, SPACE hover, L land)", (10, H - 45), 0, 0.8, col, 2)
    return vis


def main():
    args = build_parser().parse_args()
    cut_p, cut_v, cut_src = resolve_detection(args)
    prec = detector_precision(args.model, args.imgsz, fake=args.fake_detector)   # read from the model files (11-27)
    trk = resolve_tracker(args.tracker)
    if comparison_problem(trk, args.label):              # before connecting: nothing to close yet
        sys.exit(f"STOP: {comparison_problem(trk, args.label)}")
    if search_mode_problem(args):
        sys.exit(f"STOP: {search_mode_problem(args)}")
    if args.search_mode == "pause":
        print(f"SEARCH MODE: stop-and-look (comparison): pause up to {SEARCH_PAUSE_S:.1f} s per new person, "
              f"first look {SEARCH_SETTLE_S:.1f} s after stopping")
    lookgo, point_mode, shared_px = lookhere.LookGo(), False, None
    share_target, last_share_t, last_rx_print = False, 0.0, 0.0

    d = record.connect_fake(tuple(args.fake_stall)) if args.fake else record.connect_real(args.ip)
    ident = d["identity"]() if "identity" in d else {}
    for line in precision_lines(prec, args.model):
        print(line)
    print(f"cutoffs: person >= {cut_p:.2f}, vehicle >= {cut_v:.2f}  ({cut_src})")
    print(tracker_line(trk))
    print(f"drone: {ident.get('drone_nickname')} ({ident.get('drone_product_name')}, firmware {ident.get('drone_firmware')})")
    nick = ident.get("drone_nickname")
    args.name = args.name or (nick if nick not in (None, "unknown", "fake") else
                              "droneA" if args.fake else f"unknown_{args.ip.replace('.', '_')}")   # never guess a drone (11-22)
    link = (lookhere.TargetLink(args.share_file or None, args.mqtt or None, drone=args.name,
                                listen_to=args.listen or ("droneA" if args.name != "droneA" else "droneB"))
            if (args.share_file or args.mqtt) else None)
    profile_note = "not applied (--no-profile)" if args.no_profile else "not applied (fake drone)"
    if not args.no_profile and "apply_profile" in d:
        try:
            profile_note = d["apply_profile"]()                # same max tilt / rotation / climb on both drones (11-22)
            print("settings:", profile_note)
        except Exception as e:                                 # no silent fallback (Michael 11-22)
            sys.exit(f"STOP: could not apply drone_profile.json ({e}). Fix it, or pass --no-profile on purpose.")
    embedder, reid_note = lockon.make_embedder(args.reid)
    print(reid_note)
    # ---- pre-flight self-check: what is about to run vs. what was decided (replaces reading the printout) ----
    modes = {f for f, on in (("--fake", args.fake), ("--fake-detector", args.fake_detector)) if on}
    actual = running_settings(args, "apply_profile" in d and not args.no_profile and profile_ok(profile_note),
                              (cut_p, cut_v), precision=prec["precision"])
    try:
        preflight = enforce_decisions(check_decisions(actual, load_decisions(), modes), args.off_decisions)
        if args.label and replay.label_problem(args.label, preflight["deviations"]):
            sys.exit(f"STOP: {replay.label_problem(args.label, preflight['deviations'])}")
    except SystemExit:
        d["close"]()                                           # still on the ground: disconnect cleanly, then stop
        raise
    det = Detector(args.model, trk["path"], args.imgsz, (cut_p, cut_v), fake=args.fake_detector, embedder=embedder)
    person_ids = {k for k, v in det.names.items() if str(v).lower() in replay.PERSON_NAMES}
    logic = make_follow_logic(person_ids, args)
    det.want_fn = lambda tr, t, W, H: logic.wants_embedding(tr, t, W, H)   # lock-on runs in MANUAL too (11-20)
    calib = geo.load_calib(args.calib or None)
    mapf = geo.MapFrame(calib)
    print('map position:', 'camera_calib.json' if calib else f'ASSUMED FOV {geo.HFOV_DEG}x{geo.VFOV_DEG} deg (run calibrate_camera.py)')
    det.start()

    out = Path(args.out) / f'{datetime.now().strftime("%Y%m%d_%H%M%S")}_{args.name}'   # which drone, and two programs never share a folder
    out.mkdir(parents=True, exist_ok=True)
    log_f = open(out / "follow.csv", "w", newline=""); log_w = None
    box_f = open(out / "boxes.jsonl", "w")    # every box the program saw, per frame: replays show exactly what it saw (11-22)
    comparison = (dict(label=args.label, tracker=trk["label"], bench_setup=trk.get("bench_setup"),
                       note="comparison flight (--label): flown to compare with the laptop bench, see flight_vs_bench.py")
                  if args.label else None)
    if comparison:
        print(f"COMPARISON FLIGHT: {args.label!r} (tracker {trk['label']}, bench row {trk.get('bench_setup')!r})")
    drone_info = dict(ident, name=args.name, ip=args.ip, model=str(args.model),
                      conf_person=cut_p, conf_vehicle=cut_v, conf_source=cut_src,
                      reid=reid_note, profile=profile_note, running=actual,
                      preflight=preflight, detector=prec,
                      tracker=dict(file=trk["label"], settings=trk["settings"], bench_setup=trk.get("bench_setup"),
                                   reid_encoder=trk.get("reid_encoder")),
                      label=args.label or None, comparison=comparison)
    (out / "drone.json").write_text(json.dumps(drone_info, indent=1, default=str))
    det_f = open(out / DETECTOR_CSV, "w", newline="")        # one row per detector cycle (11-27)
    det_w = csv.DictWriter(det_f, fieldnames=list(CYCLE_COLS), extrasaction="ignore"); det_w.writeheader()

    def write_cycles():
        cs = det.pop_cycles()
        for c in cs:
            det_w.writerow({k: (round(c["t_end"] - t0, 3) if k == "t_s" else c[k] if k in ("det_n", "n_boxes")
                                else _r(c.get(k))) for k in CYCLE_COLS})
        if cs:
            det_f.flush()
    writer, chunk, chunk_frames = None, 0, 0
    script = sorted((float(s.split("@")[1]), s.split("@")[0]) for s in args.script.split(",") if "@" in s)
    mode, speed, gimbal_pitch, flying = "MANUAL", 20, 0.0, False
    held, last_key_t, last_gimbal_t = None, 0.0, 0.0
    img, last_frame_t, t0, n = None, time.time(), time.time(), 0
    click = {"pt": None}
    if not args.headless:
        cv2.namedWindow("follow", cv2.WINDOW_NORMAL)
        cv2.setMouseCallback("follow", lambda ev, x, y, fl, p: click.__setitem__("pt", (x, y)) if ev == cv2.EVENT_LBUTTONDOWN else None)
    print(f"Logging to {out}. MANUAL mode. T = takeoff, M = follow on/off, SPACE = hover, L = land, Q = quit.")
    info = dict(state="MANUAL")
    # per-step timing of the main loop (ms). The row for a frame carries this iteration's wait/record times and the
    # PREVIOUS iteration's draw/show/key times (the row is written before this iteration draws).
    tm = dict(wait_ms=0.0, rec_ms=0.0, draw_ms=0.0, show_ms=0.0, key_ms=0.0, ov_ms=0.0, loops_since_frame=0)
    ov_writer, ov_chunk = None, -1          # the live on-screen view, chunked in step with video_*.mp4 (11-22)
    pc = time.perf_counter
    try:
        while True:
            _a = pc()
            new = d["next_frame"](timeout=0.03)                       # never block
            tm["wait_ms"] = (pc() - _a) * 1000
            tm["loops_since_frame"] += 1
            now = time.time(); t = now - t0
            if new is not None:
                img, last_frame_t = new, now
                det.submit(new, now)
            elif img is None:
                img = np.zeros((720, 1280, 3), np.uint8)
            H, W = img.shape[:2]
            video_ok = now - last_frame_t < 1.0
            tel = d["telemetry"]()
            tracks, names, det_t, det_ms, cyc = det.latest_full()
            vecs, embed_ms = det.latest_vecs()
            write_cycles()
            if det.tracker_info and "tracker_runtime" not in drone_info:   # what Ultralytics built, once known
                drone_info["tracker_runtime"] = det.tracker_info
                (out / "drone.json").write_text(json.dumps(drone_info, indent=1, default=str))

            # ---- keys (window or test script) ----
            ch, k = "", -1
            if script and t >= script[0][0]:
                ch = script.pop(0)[1]
            elif not args.headless:
                _a = pc()
                k = cv2.waitKeyEx(1)
                tm["key_ms"] = (pc() - _a) * 1000
                if k != -1:
                    kc = k & 0xFF if k < 256 else k
                    ch = chr(kc).lower() if kc < 256 else ""
            if ch == "q":
                break
            if ch == "t":
                d["takeoff"](); flying = True
            elif ch == "l":
                mode = "MANUAL"; lookgo.stop(); d["pcmd"](); d["land"](); flying = False
            elif ch == " ":
                mode, held = "MANUAL", None; lookgo.stop()
            elif ch == "p":
                point_mode = not point_mode and link is not None
                print("POINT mode: click a spot to share it" if point_mode else
                      ("point mode off" if link else "no --share-file / --mqtt: nothing to share with"))
            elif ch == "o":
                share_target = not share_target and link is not None
                print("SHARING the tracked target's ground spot (2/s)" if share_target else
                      ("stopped sharing the target" if link else "no --share-file / --mqtt: nothing to share with"))
            elif ch in ("v", "x"):
                if lookgo.start("look" if ch == "v" else "go"):
                    mode, held = "LOOKGO", None; print("LOOK at shared spot" if ch == "v" else "GO to shared spot")
                else:
                    print("no shared spot yet (press P on the overseer and click the ground)")
            elif ch == "m" and mode == "MANUAL" and tel.get("battery_pct") is not None and tel["battery_pct"] < args.min_battery:
                print(f"battery {tel['battery_pct']}% < {args.min_battery:.0f}%: FOLLOW refused - land and swap the battery")
            elif ch == "m":
                mode = "FOLLOW" if mode == "MANUAL" else "MANUAL"; held = None
                if mode == "FOLLOW":
                    logic.resume()                     # keeps the target + gallery collected in MANUAL
                print("mode", mode, f"(target {logic.target_id}, gallery {len(logic.lock.gallery)})")
            elif ch == "n":
                logic.reset(); print("NEW LOCK: target + gallery cleared (next = biggest person, or click a box)")
            elif ch == "g":
                gimbal_pitch = min(GIMBAL_MAX, gimbal_pitch + 5); d["gimbal"](gimbal_pitch)
            elif ch == "b":
                gimbal_pitch = max(GIMBAL_MIN, gimbal_pitch - 5); d["gimbal"](gimbal_pitch)
            elif k in SPEEDS:
                speed = SPEEDS[k]
            else:
                mv = MOVES.get(ch) or (ARROW_MOVES.get(ARROWS.get(k)) if k in ARROWS else None)
                if mv:
                    if mode in ("FOLLOW", "LOOKGO"):
                        print("manual key -> MANUAL")
                    mode = "MANUAL"; lookgo.stop(); held = {a: v * speed for a, v in mv.items()}; last_key_t = now
            if click["pt"] is not None:
                if point_mode:
                    g = lookhere.click_to_gps(*click["pt"], W, H, tel, calib)
                    if g is None:
                        print("can't place that spot (no GPS fix / heading, or clicked above the horizon)")
                    else:
                        link.publish(*g); shared_px = click["pt"]; point_mode = False
                        print(f"shared spot {g[0]:.6f}, {g[1]:.6f}")
                else:
                    hit = replay.box_at(tracks, *click["pt"])
                    if hit is not None:
                        logic.pick(hit[4], tracks)
                click["pt"] = None
            if share_target and logic.target_id is not None and now - last_share_t > 0.5:
                seen = logic.lock.target_track(tracks)               # not a car that inherited the target's ID
                if seen is not None and seen[3] < H - 3:             # feet visible: the box bottom is on the ground
                    g = lookhere.click_to_gps((seen[0] + seen[2]) / 2, seen[3], W, H, tel, calib)
                    if g is not None:
                        link.publish(*g); last_share_t = now
            if link is not None:
                got = link.poll()
                if got is not None:
                    lookgo.set_target(*got, now)
                    if now - last_rx_print > 10:
                        print(f"received spot {got[0]:.6f}, {got[1]:.6f}: V = look, X = go"); last_rx_print = now

            # ---- safety drops out of FOLLOW ----
            bat = tel.get("battery_pct")
            if mode in ("FOLLOW", "LOOKGO") and not video_ok:
                mode = "MANUAL"; lookgo.stop(); print("NO VIDEO -> MANUAL (hover)")
            if mode in ("FOLLOW", "LOOKGO") and bat is not None and bat < args.min_battery:
                mode = "MANUAL"; lookgo.stop(); print(f"battery {bat}% -> MANUAL (hover)")

            # ---- command ----
            if mode == "FOLLOW":
                cmd, info = logic.step(tracks, det_t, now, W, H, tel, vecs)
                if info["gimbal_delta"] and now - last_gimbal_t > GIMBAL_PERIOD_S:
                    gp = tel.get("gimbal_pitch_deg")
                    base = gp if gp is not None else gimbal_pitch
                    gimbal_pitch = float(np.clip(base + info["gimbal_delta"], GIMBAL_MIN, GIMBAL_MAX))
                    d["gimbal"](gimbal_pitch); last_gimbal_t = now
            elif mode == "LOOKGO":
                cmd, gp, lg = lookgo.step(tel, now)
                if gp is not None and abs(gp - gimbal_pitch) > 1.0 and now - last_gimbal_t > GIMBAL_PERIOD_S:
                    gimbal_pitch = float(np.clip(gp, GIMBAL_MIN, GIMBAL_MAX)); d["gimbal"](gimbal_pitch); last_gimbal_t = now
                ev = logic.observe(tracks, det_t, now, W, H, vecs)
                info = dict(state=lg["state"], dist=lg.get("dist"), method="lookgo", event=lg.get("event") or ev, lg=lg)
                if lookgo.mode is None:
                    mode = "MANUAL"
            else:
                if held and now - last_key_t > HOLD:
                    held = None
                cmd = dict(roll=0, pitch=0, yaw=0, gaz=0, **{}) if not held else {**dict(roll=0, pitch=0, yaw=0, gaz=0), **held}
                ev = logic.observe(tracks, det_t, now, W, H, vecs)
                info = dict(state="MANUAL", dist=None, method="manual", event=ev)
            d["pcmd"](**cmd)

            # ---- log + record ----
            if new is not None:
                if writer is None or chunk_frames >= int(60 * args.fps):
                    if writer: writer.release()
                    name = f"video_{chunk:03d}.mp4"; chunk += 1; chunk_frames = 0
                    writer = cv2.VideoWriter(str(out / name), cv2.VideoWriter_fourcc(*"mp4v"), args.fps, (W, H))
                _a = pc()
                writer.write(img); chunk_frames += 1
                tm["rec_ms"] = (pc() - _a) * 1000
                row = dict(frame=n, t_s=round(t, 3), video_file=name, frame_in_file=chunk_frames - 1, mode=mode,
                           state=info["state"], target_id=logic.target_id,
                           dist_m=info.get("dist"), method=info.get("method"), roll=cmd["roll"], pitch=round(cmd["pitch"], 1),
                           yaw=round(cmd["yaw"], 1), gaz=cmd["gaz"], gimbal_cmd=round(gimbal_pitch, 1),
                           det_age_ms=None if det_t is None else round((now - det_t) * 1000), det_ms=round(det_ms, 1),
                           n_tracks=len(tracks), lock_event=info.get("event", ""),
                           gallery_n=len(logic.lock.gallery), n_embedded=len(vecs), embed_ms=round(embed_ms, 1),
                           det_n=cyc["det_n"] if cyc else None,
                           track_ms=_r(cyc.get("track_ms")) if cyc else None,
                           lg_state=info.get("lg", {}).get("state", ""), lg_bearing=info.get("lg", {}).get("bearing"),
                           lg_yaw_err=info.get("lg", {}).get("yaw_err"),
                           shared_lat=lookgo.target[0] if lookgo.target else None,
                           shared_lon=lookgo.target[1] if lookgo.target else None,
                           best_sim=(logic.lock.last_sim if info.get("event") == "reacquired_reid" else
                                     logic.lock.best_checked_sim()),
                           drone=args.name, **{k: round(v, 1) for k, v in tm.items()}, **tel,
                           **mapf.update(logic.last_box if mode == "FOLLOW" and info["state"] == "FOLLOWING" else None,
                                         W, H, tel))
                tm["loops_since_frame"] = 0
                if log_w is None:
                    log_w = csv.DictWriter(log_f, fieldnames=list(row)); log_w.writeheader()
                log_w.writerow(row); log_f.flush()
                box_f.write(__import__("json").dumps(dict(
                    frame=n, video_file=name, frame_in_file=chunk_frames - 1, target_id=logic.target_id,
                    boxes=[[round(float(v), 1) for v in t[:4]] + [int(t[4]), int(t[5]), round(float(t[6]), 3)] for t in tracks],
                    names={int(k): v for k, v in names.items()} if n == 0 else None)) + "\n")
                n += 1

            # ---- display ----
            if not args.headless:
                _a = pc()
                vis = draw_follow(img, tracks, names, logic, cmd, info, mode, 1000 / max(det_ms, 1), tel, n)
                if share_target:
                    cv2.putText(vis, "SHARING TARGET with the other drone (O to stop)", (10, 150), 0, 0.8, (255, 0, 255), 2)
                if point_mode:
                    cv2.putText(vis, "POINT MODE: click the ground spot to share (P to cancel)", (10, 80), 0, 0.9, (255, 0, 255), 2)
                if shared_px is not None:
                    cv2.drawMarker(vis, shared_px, (255, 0, 255), cv2.MARKER_CROSS, 40, 3)
                if lookgo.target and link is not None:
                    cv2.putText(vis, f"shared spot ready: V look, X go  {info.get('lg', {}).get('dist', '')}", (10, 115), 0, 0.7, (255, 0, 255), 2)
                if not video_ok:
                    cv2.putText(vis, "NO VIDEO - L = land, SPACE = hover", (30, H // 2), 0, 1.0, (0, 0, 255), 3)
                if bat is not None and bat < args.min_battery:
                    cv2.putText(vis, f"BATTERY {bat}% < {args.min_battery:.0f}%: FOLLOW/LOOK/GO OFF - land (L)", (30, 160), 0, 1.0, (0, 0, 255), 3)
                tm["draw_ms"] = (pc() - _a) * 1000
                _a = pc()
                cv2.imshow("follow", vis)
                tm["show_ms"] = (pc() - _a) * 1000
                if new is not None and not args.no_overlay_video:
                    _a = pc()
                    if ov_chunk != chunk:                    # new video chunk started -> new overlay chunk
                        if ov_writer: ov_writer.release()
                        ov_chunk = chunk
                        ov_writer = cv2.VideoWriter(str(out / f"overlay_{chunk - 1:03d}.mp4"), cv2.VideoWriter_fourcc(*"mp4v"),
                                                    args.fps, (vis.shape[1], vis.shape[0]))
                    ov_writer.write(vis)
                    tm["ov_ms"] = (pc() - _a) * 1000
            if args.seconds and t > args.seconds:
                break
    finally:
        det.stop_flag = True
        det.join(timeout=3)              # let a running YOLO call finish: killing it mid-call aborts Python at exit
        try:
            d["pcmd"]()
        except Exception:
            pass
        if writer: writer.release()
        if ov_writer: ov_writer.release()
        try:
            write_cycles()                   # the cycles published after the last loop iteration
        except Exception:                    # noqa: BLE001 - never break the shutdown path
            pass
        log_f.close(); box_f.close(); det_f.close()
        if flying:
            print("Landing..."); d["land"]()
        d["close"]()
        if not args.headless:
            cv2.destroyAllWindows()
        print(f"Saved {n} frames + follow.csv to {out}")
        try:                             # flight log (11-27): logs closed, drone down; a failure only warns
            import flight_log
            flight_log.update(out.parent, quiet=True)
            print(f"flight log updated: {out.parent / flight_log.MD_NAME}")
        except Exception as e:           # noqa: BLE001 - never break the shutdown path
            print(f"WARNING: flight log not updated ({e!r}); later: python flight_log.py --root {out.parent}")


if __name__ == "__main__":
    main()
