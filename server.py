#!/usr/bin/env python3
"""Wires the HD map, GlobalPath resolver, HLVTD TCP bridge and controller
together, and serves a live debug-visualization webpage.

Usage:
    python3 server.py [--xodr PATH] [--route PATH] [--host 127.0.0.1] [--port 9910] [--http-port 8765]

Then open http://127.0.0.1:8765/ in a browser while VTD (00_HL_VTD setup,
scenario running) is up.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import math
import sys
import threading
import time
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Deque, Tuple
from urllib.parse import urlparse, parse_qs

from odr_map import OdrMap, EGO_WIDTH_M, relevant_static_objects, object_clearance
from route_loader import build_global_path_with_maneuvers, load_route_csv, curve_speed_limits, apply_zone_lead_in, fill_zone_gaps, derate_steep_descents, apply_zone_proximity
from hlvtd_client import HlvtdClient, TL_STATE_NAMES
from controller import (GlobalPathController, step as controller_step, LOOKAHEAD_MIN,
                        STALL_REPLAN_S,
                         DEFAULT_TARGET_SPEED_MPS, SPEED_ZONE_MPS,
                         MAX_GRADE_FOR_CONTROL, SPEED_OVER_GAIN)

# How close a light has to get before the decision that it governs our lane
# is locked in for the rest of the approach. Matches the controller's own
# braking distance: inside it, releasing the brake is no longer recoverable.
TL_COMMIT_M = 80.0

STATIC_DIR = Path(__file__).parent / "static"

MANUAL_STEER_RAD = 0.35   # matches controller.py's STEER_MAX_RAD
MANUAL_ACCEL_MAX = 2.5
MANUAL_ACCEL_MIN = -6.0   # matches controller.py's ACCEL_MIN
MANUAL_BRAKE = -5.0       # dead-man's-switch auto-brake, distinct from a deliberate S-key stop
MANUAL_INPUT_TIMEOUT_S = 0.5  # dead-man's switch: brake if the browser stops posting


class ManualControl:
    """Mode flag + latest WASD control, shared between the HTTP handler
    (writes, from the browser) and control_loop (reads, every tick)."""

    def __init__(self):
        self._lock = threading.Lock()
        self.mode = "auto"
        self._steer = 0.0
        self._accel = 0.0
        self._turn = 0
        self._last_input_t = 0.0

    def set_mode(self, mode: str) -> None:
        with self._lock:
            self.mode = mode
            self._steer = self._accel = 0.0
            self._turn = 0

    def get_mode(self) -> str:
        with self._lock:
            return self.mode

    def set_input(self, steer: float, accel: float, turn: int) -> None:
        with self._lock:
            self._steer, self._accel, self._turn = steer, accel, turn
            self._last_input_t = time.time()

    def get_input(self) -> tuple:
        with self._lock:
            if time.time() - self._last_input_t > MANUAL_INPUT_TIMEOUT_S:
                return 0.0, MANUAL_BRAKE, 0  # browser went quiet -- brake, don't coast forever
            return self._steer, self._accel, self._turn


class SharedState:
    def __init__(self):
        self.lock = threading.Lock()
        self.snapshot = {
            "connected": False,
            # connected says the TCP socket is up; live says frames are
            # still ARRIVING on it. A stopped simulator leaves the first
            # true and the second false, which is what the viewer needs to
            # distinguish "idle" from "hung".
            "live": False,
            "frameAgeS": None,
            "mode": "auto",
            "ego": None,
            "objects": [],
            "trafficLight": None,
            "control": {"steering": 0.0, "targetAccel": 0.0, "turnSignal": 0},
            "debug": {"activeEvent": "NONE", "targetSpeedMps": 0.0, "lookaheadPt": None,
                      "nearestObjectDist": None, "pathProgressIdx": 0},
            "t": 0.0,
        }

    def update(self, **kwargs):
        with self.lock:
            self.snapshot.update(kwargs)

    def get(self):
        with self.lock:
            return json.loads(json.dumps(self.snapshot))


class EgoSpeedEstimator:
    """Ego speed from position, clocked by SIMULATION STEPS rather than by
    packet arrival time.

    The wire protocol carries neither an ego speed field nor a simulation
    timestamp, so speed has to come from differentiating position. Positions
    are exact (straight from the sim); arrival times are not. On the phone
    hotspot this runs over (90-168ms RTT, 38ms jitter) a stall backs packets
    up and TCP then delivers the backlog in a burst, so two frames one sim
    step apart can arrive under a millisecond apart. The previous estimator
    divided displacement by that arrival gap and read 3 to 171 km/h while
    the car was actually doing ~26, with a 0.7/0.3 EMA far too weak to
    suppress a 6x spike.

    The fix is to stop treating arrival time as elapsed time. Each packet is
    one simulation step, so Frame.seq differences ARE elapsed sim time, in
    steps -- exact regardless of how the packets bunched up in transit. Only
    the step's duration has to come from the clock, and that is measured
    over a long horizon (CALIB_S) where jitter is a rounding error rather
    than over the few milliseconds separating two frames.

    Distance is summed step-by-step over the window rather than taken as the
    first-to-last displacement, so a curve inside the window doesn't read
    short. Callers that poll latest_frame skip frames during a burst, which
    is fine: seq accounts for the skipped steps.

    This matters beyond the speed readout -- pure pursuit scales its
    lookahead distance by speed, so a noisy estimate makes the steering
    target jitter every tick, and traffic-light braking uses v^2, which
    squares the error.
    """

    WINDOW_STEPS = 20        # ~0.33s at a 60Hz sim
    CALIB_S = 5.0            # horizon for measuring the sim step duration
    # A step implying this speed is a teleport (VTD forced respawn), not
    # motion -- carrying it into the window would poison the estimate, so
    # drop the history and restart from the new position.
    RESPAWN_JUMP_MPS = 100.0
    FALLBACK_PERIOD_S = 1.0 / 60.0

    def __init__(self):
        self._samples: Deque[Tuple[int, float, float]] = deque()  # (seq, x, y)
        self._calib: Deque[Tuple[int, float]] = deque()           # (seq, t_recv)
        self._speed = 0.0

    @property
    def speed(self) -> float:
        return self._speed

    def step_period(self) -> float:
        """Seconds per simulation step, averaged over CALIB_S of arrivals."""
        if len(self._calib) < 2:
            return self.FALLBACK_PERIOD_S
        (s0, t0), (s1, t1) = self._calib[0], self._calib[-1]
        if s1 <= s0 or t1 <= t0:
            return self.FALLBACK_PERIOD_S
        return (t1 - t0) / (s1 - s0)

    def update(self, seq: int, t: float, x: float, y: float) -> float:
        s = self._samples
        if s and seq <= s[-1][0]:
            return self._speed  # same frame, or a reconnect reset the counter
        period = self.step_period()
        if s:
            pseq, px, py = s[-1]
            sim_dt = (seq - pseq) * period
            if sim_dt > 0 and math.hypot(x - px, y - py) / sim_dt > self.RESPAWN_JUMP_MPS:
                s.clear()
                self._speed = 0.0

        self._calib.append((seq, t))
        while len(self._calib) > 2 and t - self._calib[0][1] > self.CALIB_S:
            self._calib.popleft()

        s.append((seq, x, y))
        while len(s) > 2 and seq - s[0][0] > self.WINDOW_STEPS:
            s.popleft()
        steps = seq - s[0][0]
        if len(s) < 2 or steps <= 0:
            return self._speed
        dist = sum(math.hypot(s[i][1] - s[i - 1][1], s[i][2] - s[i - 1][2])
                   for i in range(1, len(s)))
        self._speed = dist / (steps * period)
        return self._speed


# How old the newest frame may be before the viewer should stop presenting
# its numbers as current. The wire has no timestamp, so this is wall-clock
# arrival time. Without it a stopped simulator left the last frame on
# screen indefinitely and the viewer looked frozen rather than idle --
# indistinguishable from a controller that had hung.
FRAME_STALE_S = 0.5


def _with_freshness(snapshot: dict) -> dict:
    """Stamp how old the snapshot is, AT THE MOMENT IT IS ASKED FOR.

    This cannot be done where the snapshot is published. The control loop
    only publishes when a NEW frame arrives, so a staleness computed there
    is 0 by construction and stays 0 forever once frames stop -- which is
    exactly when it needed to say something. Measured against the frame's
    own arrival time instead, and evaluated per request, it reports the
    truth whether or not the loop is still running: this was caught with
    VTD paused, where the viewer read "live, age 0.00s" beside an ego whose
    coordinates had not changed in six seconds."""
    t = snapshot.get("t") or 0.0
    age = max(0.0, time.time() - t) if t else None
    snapshot["live"] = bool(t) and age is not None and age < FRAME_STALE_S
    snapshot["frameAgeS"] = round(age, 2) if age is not None else None
    return snapshot


def control_loop(client: HlvtdClient, gpc: GlobalPathController, state: SharedState, stop_evt: threading.Event,
                  m: OdrMap, manual: ManualControl, waypoints=None):
    last_frame_id = None
    speed_est = EgoSpeedEstimator()
    est_speed = 0.0
    prev_mode = "auto"
    from signal_source import SignalFeed, RouteSignals
    route_signals = RouteSignals(m, gpc, SignalFeed(client.host, stop_evt, m.signal_types))
    while not stop_evt.is_set():
        frame = client.latest_frame
        if frame is None:
            state.update(connected=client.connected)
            time.sleep(0.02)
            continue
        if frame is last_frame_id:
            time.sleep(0.005)
            continue
        last_frame_id = frame

        est_speed = speed_est.update(frame.seq, frame.t_recv, frame.ego.x, frame.ego.y)

        mode = manual.get_mode()
        if mode == "auto" and prev_mode == "manual":
            # "turning autonomous mode on" should feel like restarting the
            # controller -- resync the path-tracking cursor to wherever the
            # car actually is now, instead of the narrow incremental search
            # scrambling to find it again (see GlobalPathController.resync).
            gpc.resync(frame.ego.x, frame.ego.y, frame.ego.heading)
        prev_mode = mode

        dbg_extra = {}
        signal_info = {}
        if mode == "manual":
            steer, accel, turn_signal = manual.get_input()
            _tl_rejected_m = None
            _tl_ours = None
            # Manual driving ignores gpc's own steering output, but the
            # lookahead marker is a pure debug visualization -- blanking it
            # here (the previous behavior) made it vanish from the viewer
            # for as long as manual mode was active, which read as a
            # mystery disappearance rather than the mode switch it actually
            # was. Compute it anyway, purely for display.
            _lp, _idx = gpc._lookahead_point(frame.ego.x, frame.ego.y, LOOKAHEAD_MIN, frame.ego.heading)
            dbg_active_event, dbg_target_speed, dbg_lookahead, dbg_nearest, dbg_idx = (
                "MANUAL", 0.0, _lp, None, _idx)
        else:
            # brake for the actual stop line when the map has one nearby; the
            # signal head itself is often mounted off to the side / overhead
            frame, signal_info = route_signals.select(frame)
            tl_stop = signal_info.get("signalStopPoint") or m.controller_stop_xy(frame.traffic_light.id)
            tl_pos = tl_stop or m.controller_xy(frame.traffic_light.id)
            # VTD names whichever signal it considers nearest, which on a
            # multi-head mast is often a dedicated turn head that does not
            # govern our lane. The xodr's <validity> says which lanes each
            # head applies to (148 signals carry one); drop the light when
            # it demonstrably is not ours. A signal with no declaration is
            # kept -- there is nothing to contradict the simulator with.
            _idx_now = gpc._closest_idx(frame.ego.x, frame.ego.y, frame.ego.heading)
            tl_wrong_lane = not signal_info.get("signalStopPoint") and not m.controller_allows_lane(
                frame.traffic_light.id, gpc.road_at(_idx_now), gpc.lane_at(_idx_now))
            # Do not change our mind about a light we are already stopping
            # for. The verdict depends on gpc.lane_at(), which depends on the
            # tracking cursor, so a single bad tick used to drop the light
            # outright -- tl_pos None means the override returns no speed cap
            # at all, i.e. full release of the brake in front of a red light,
            # which rule 7 scores as a major. Once a light has governed us
            # inside the braking distance, it keeps governing us until we are
            # past it or it turns green.
            _tl_id = frame.traffic_light.id
            _near = tl_pos is not None and math.hypot(
                tl_pos[0] - frame.ego.x, tl_pos[1] - frame.ego.y) < TL_COMMIT_M
            if getattr(gpc, "tl_committed_id", None) != _tl_id:
                gpc.tl_committed_id = None
            if not tl_wrong_lane and _near:
                gpc.tl_committed_id = _tl_id
            elif tl_wrong_lane and gpc.tl_committed_id == _tl_id:
                tl_wrong_lane = False          # committed: hold the decision
            # Keep what was thrown away, for the record. A rejected head is
            # invisible to the controller by design, but "which head, how far,
            # and which one should have been ours" is the difference between a
            # correct rejection and a red about to be run.
            _tl_rejected_m = None
            _tl_ours = None
            if tl_wrong_lane:
                if tl_pos is not None:
                    _tl_rejected_m = math.hypot(tl_pos[0] - frame.ego.x,
                                                tl_pos[1] - frame.ego.y)
                _tl_ours = m.controllers_for_lane(gpc.road_at(_idx_now),
                                                  gpc.lane_at(_idx_now))
                tl_pos = None
            steer, accel, turn_signal, dbg = controller_step(gpc, frame, est_speed, tl_pos)
            # stuck long enough that the plan, not the gap, is the problem
            # Replanning is OFF.
            #
            # It threw away most of the route. _remaining_waypoints picks the
            # nearest waypoint by straight-line distance, and this route
            # crosses itself in twenty places -- at road 2810 the nearest one
            # was near the FINISH, so a 59-waypoint, 12,349-point route was
            # rebuilt as 3 waypoints and 1,098 points and the car set off for
            # the end of the lap. It fired twice before anyone noticed.
            #
            # The idea is sound and the user asked for it; the waypoint
            # selection is what is wrong. It has to work off progress along
            # the route -- the path index we are already tracking -- not off
            # distance, which cannot tell two crossings of the same junction
            # apart. Until that is written and tested, this stays off: a car
            # waiting behind an obstacle is a bad lap, and a car driving a
            # different route is not a lap at all.
            if False and (getattr(dbg, "stalled_s", 0.0) >= STALL_REPLAN_S
                          and not _replan_busy[0] and waypoints):
                _replan_busy[0] = True
                threading.Thread(
                    target=replan_from_here,
                    args=(m, gpc, waypoints, frame.ego.x, frame.ego.y),
                    daemon=True).start()
            dbg_active_event, dbg_target_speed, dbg_lookahead, dbg_nearest, dbg_idx = (
                dbg.active_event, dbg.target_speed_mps, dbg.lookahead_pt, dbg.nearest_object_dist,
                dbg.path_progress_idx)
            # Everything the tick decided FROM, so the viewer can show the
            # reasoning on the map instead of just the resulting numbers.
            dbg_extra = {
                "tlStopPt": list(dbg.tl_stop_pt) if dbg.tl_stop_pt else None,
                "tlDistM": dbg.tl_dist_m,
                "tlReason": dbg.tl_reason,
                # whether that stop point is a real painted stop line or
                # just the signal head itself (the cruder fallback)
                "tlIsStopLine": tl_stop is not None and not tl_wrong_lane,
                # the light VTD named governs other lanes only, per its
                # <validity> -- distinct from a light the map could not
                # place at all, which would be a real defect
                "overtaking": dbg.overtaking,
                "laneCount": gpc.lane_count_at(dbg.path_progress_idx),
                "leadGapM": dbg.lead_gap_m,
                "leadSpeedMps": dbg.lead_speed_mps,
                "tlWrongLane": tl_wrong_lane,
                # how far the rejected head was, and which controller the map
                # says governs the lane we are actually in
                "tlRejectedDistM": _tl_rejected_m,
                "tlNamedController": (frame.traffic_light.id
                                      if tl_wrong_lane else None),
                "tlOurController": _tl_ours,
                "tlEgoLane": gpc.lane_at(_idx_now),
                # Where the car is in the map's own terms, for the viewer's
                # ego readout. "which road, which lane" is the first question
                # asked of every screenshot and every report, and it was the
                # one thing the API could not answer without re-deriving the
                # tracking cursor client-side.
                "egoRoad": gpc.road_at(_idx_now),
                "egoLane": gpc.lane_at(_idx_now),
                # the limit this stretch is held to (the planner's own value,
                # which already carries the rule-1 margin)
                "pathLimitMps": gpc.target_speed_at(dbg.path_progress_idx),
                # how far the car is from the line it is meant to be on --
                # the single number that says "something is wrong here"
                "pathVersion": PATH_VERSION[0],
                "offPathM": _off_path_m(gpc, frame.ego.x, frame.ego.y,
                                        dbg.path_progress_idx),
                "localPath": [[round(p[0], 2), round(p[1], 2)] for p in (dbg.local_path or [])],
                "localWorstClearanceM": dbg.local_worst_clearance_m,
                "localPlanReason": dbg.local_plan_reason,
                "localConflictDistanceM": dbg.local_conflict_distance_m,
                "turnSignalState": dbg.turn_signal_debug.state,
                "turnSignalDistM": dbg.turn_signal_debug.candidate_distance_m,
                "turnSignalCancelElapsedS": dbg.turn_signal_debug.cancel_elapsed_s,
                "turnSignalCompletionAligned": dbg.turn_signal_debug.completion_aligned,
                "gradePct": dbg.grade * 100.0,
                "gravityAccelMps2": dbg.gravity_accel_mps2,
            }
        dbg_extra.update(signal_info)
        dbg_extra["accelCandidatesMps2"] = getattr(gpc, "accel_candidates", {})
        dbg_extra["wideSearch"] = getattr(gpc, "wide_search_debug", {})
        dbg_extra["overtakeGate"] = getattr(gpc, "overtake_gate", {})
        dbg_extra["localPathRejected"] = getattr(gpc, "local_path_rejected", False)
        dbg_extra["globalTargetSpeedMps"] = getattr(gpc, "global_speed_cap", None)
        cap = getattr(gpc, 'local_speed_cap', float('inf'))
        dbg_extra['localCurveSpeedCapMps'] = cap if math.isfinite(cap) else None
        dbg_extra['committedLaneOffsetM'] = getattr(gpc, '_committed_shift', None)
        client.set_control(steer, accel, turn_signal)

        state.update(
            frameSeq=frame.seq,
            connected=client.connected,
            mode=mode,
            ego={"x": frame.ego.x, "y": frame.ego.y, "z": frame.ego.z,
                 "heading": frame.ego.heading, "pitch": frame.ego.pitch, "roll": frame.ego.roll,
                 "speedEst": est_speed},
            objects=[{"id": o.id, "x": o.x, "y": o.y, "heading": o.heading, "speed": o.speed,
                      "length": o.length, "width": o.width, "height": o.height, "kind": o.kind_guess}
                     for o in frame.objects],
            trafficLight={"id": frame.traffic_light.id, "state": frame.traffic_light.state,
                          "stateName": frame.traffic_light.state_name},
            control={"steering": steer, "targetAccel": accel, "turnSignal": turn_signal},
            debug={"activeEvent": dbg_active_event, "targetSpeedMps": dbg_target_speed,
                   "lookaheadPt": dbg_lookahead, "nearestObjectDist": dbg_nearest,
                   "pathProgressIdx": dbg_idx, **dbg_extra},
            t=time.time(),
        )


def build_roadnetwork_json(m: OdrMap) -> dict:
    roads = []
    lane_marks = []
    lane_polys = []
    for rid, road in m.roads.items():
        mid_x, mid_y, _ = road.xy_hdg(road.length / 2.0)
        # "roads" is now just for the id-label anchor point -- the fill
        # itself comes from lane_polys (see sample_lane_polygons), which
        # colors real driving pavement separately from border/sidewalk/
        # parking/none instead of one flat ribbon for the whole road width.
        # Junction connector roads (499 of 651, median length 33m vs. 69m
        # for real roads) are skipped here -- labeling every one of them
        # buried every junction in overlapping id text.
        if road.junction == "-1":
            roads.append({"id": rid, "labelXY": [round(mid_x, 2), round(mid_y, 2)]})
        junction = road.junction != "-1"
        # step=2.0, matching the lane MARKS' own sampling density -- the old
        # max(step, road.length/3) here (barely 3-4 points for a long curved
        # road) was inherited from sample_road_polygon's coarse whole-road
        # background ribbon and never updated when that got replaced by
        # per-lane polygons. Verified: it made a smoothly curving road's
        # fill look like straight-edged parallelogram segments even though
        # the yellow centerline (sampled at 2.0 the whole time) curved fine
        # right on top of it -- the fill just wasn't sampled finely enough
        # to bend with the road.
        # The map carries painted 30 AND 50 markings (RM_517_<n>.flt), so a
        # single "is this a 30 zone" boolean cannot tint them apart. Send
        # the posted number itself and let the viewer pick the colour.
        posted_kmh = round(m.road_speed_limits[rid] * 3.6) if rid in m.road_speed_limits else None
        for lp in m.sample_lane_polygons(rid, step=2.0):
            lane_polys.append({
                "a": [[round(p[0], 2), round(p[1], 2)] for p in lp["a"]],
                "b": [[round(p[0], 2), round(p[1], 2)] for p in lp["b"]],
                "type": lp["type"], "junction": junction, "postedKmh": posted_kmh,
            })
        for b in m.sample_lane_boundaries(rid, step=2.0):
            lane_marks.append({
                "pts": [[round(p[0], 2), round(p[1], 2)] for p in b["pts"]],
                "type": b["type"], "color": b["color"],
            })
    return {"roads": roads, "laneMarks": lane_marks, "lanePolygons": lane_polys}


def find_object_conflicts(dense_path, hazards, ego_half_width: float = EGO_WIDTH_M / 2.0, margin: float = 0.3) -> list:
    """Flag GlobalPath points that come within an unsafe distance of a real
    static object (see odr_map.relevant_static_objects for what counts and
    why). `hazards` is expected pre-filtered the same way route_loader.
    build_global_path builds it for nudge_path_from_objects -- this should
    normally come back empty, since that's the correction for whatever
    this would otherwise find; it exists to make "the correction actually
    worked" visible and provable instead of assumed. Uses the same
    clearance model (object_clearance) as that correction, so the two
    can't drift apart."""
    conflicts = []
    # bucket into a coarse grid so this stays a startup-only cost even with
    # thousands of hazards, instead of len(path) * len(hazards)
    cell = 15.0
    grid = {}
    for o in hazards:
        key = (int(o["x"] // cell), int(o["y"] // cell))
        grid.setdefault(key, []).append(o)
    for idx, (x, y, _h) in enumerate(dense_path):
        cx, cy = int(x // cell), int(y // cell)
        best = None
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                for o in grid.get((cx + dx, cy + dy), []):
                    clearance, _ux, _uy = object_clearance(x, y, o, ego_half_width, margin)
                    if clearance < 0 and (best is None or clearance < best[0]):
                        best = (clearance, o)
        if best is not None:
            clearance, o = best
            conflicts.append({"idx": idx, "x": round(x, 2), "y": round(y, 2),
                               "objType": o["type"], "objSubtype": o["subtype"],
                               "clearanceM": round(clearance, 2)})
    return conflicts


def find_path_kinks(dense_path, angle_threshold_deg: float = 20.0, min_seg_dist: float = 0.5) -> list:
    """Flag point-to-point turn angles sharper than a normal curve at this
    sampling density should produce -- the same diagnostic used by hand
    during this session's debugging, now baked into the viewer so a kink
    shows up as a marker (with its own turn angle) instead of needing a
    fresh screenshot + a REPL session to even locate it. min_seg_dist
    filters out the harmless near-duplicate points that sit at mechanism-A
    blend-window boundaries (see sample_lane_route) and lane-section seams
    -- a short "stub" secant is disproportionately
    sensitive to angle, reading as a sharp kink even though the point itself
    only moved a few tens of cm. Verified after the chained_lane_id routing
    fix (see odr_map.Road.chained_lane_id) surfaced 4 more of exactly this
    stub pattern on road 429 (now correctly executing the planned lane
    change through the same s~92 defect area it used to silently skip):
    every flagged point vanishes by min_seg_dist=0.5, and the count falls
    off gradually on the way there (8 at 0.2, 6 at 0.3, 2 at 0.4) with no
    cliff -- i.e. no separate population of genuinely-large, real kinks
    hiding behind the stubs, just the same artifact at varying sizes."""
    kinks = []
    for i in range(1, len(dense_path) - 1):
        x0, y0, _ = dense_path[i - 1]
        x1, y1, _ = dense_path[i]
        x2, y2, _ = dense_path[i + 1]
        d1 = math.hypot(x1 - x0, y1 - y0)
        d2 = math.hypot(x2 - x1, y2 - y1)
        if d1 < min_seg_dist or d2 < min_seg_dist:
            continue
        a1 = math.atan2(y1 - y0, x1 - x0)
        a2 = math.atan2(y2 - y1, x2 - x1)
        da = abs(math.atan2(math.sin(a2 - a1), math.cos(a2 - a1)))
        deg = math.degrees(da)
        if deg > angle_threshold_deg:
            kinks.append({"idx": i, "x": round(x1, 2), "y": round(y1, 2), "angleDeg": round(deg, 1)})
    return kinks


# The violation list, read straight from what the monitoring agents wrote.
#
# Not a second set of measurements: every item is already implemented, and
# validated, in the agent that owns it. Two implementations of "did we cross
# the centre line" would be two things to keep honest, and the one on screen
# would be the one nobody checked.
#
# No total is computed. Section boundaries decide the score and the notice
# hands them over with the route on the day; a number invented now would look
# authoritative and be wrong. What this answers is the question that actually
# helps: which item, where, and what was the car doing at the time.
AGENT_DIR = os.environ.get("HLVTD_AGENT_DIR", "/tmp/hlvtd_agents")


def _incident_for(idx):
    """The recorder's saved window covering this path index, if it kept one."""
    d = os.path.join(AGENT_DIR, "incidents")
    if idx is None or not os.path.isdir(d):
        return None
    want = "idx%s.jsonl" % idx
    best = None
    try:
        for f in os.listdir(d):
            if f.endswith(want):
                return f
            m = re.search(r"idx(\d+)\.jsonl$", f)
            if m and abs(int(m.group(1)) - int(idx)) <= 8:
                best = f
    except (OSError, ValueError):
        return None
    return best


def build_verdicts() -> dict:
    from scoring_report import result
    r = result()
    for event in r["events"]:
        event["incident"] = _incident_for(event.get("idx"))
    r["coverage"] = {"3": "threshold_unconfirmed", "15": "sections_excluded",
                     "2": "mapped_zone_approximation", "13": "physical_boundary_observer"}
    return r


def make_handler(state: SharedState, roadnetwork_json: bytes, path_json: bytes, signals_json: bytes,
                  objects_json: bytes, stoplines_json: bytes, waypoints_json: bytes,
                  manual: ManualControl, m: OdrMap):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            pass  # quiet

        def _send_json(self, payload: bytes):
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(payload)

        def do_GET(self):
            if self.path == "/" or self.path == "/index.html":
                html = (STATIC_DIR / "viewer.html").read_bytes()
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(html)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(html)
            elif self.path == "/api/roadnetwork":
                self._send_json(roadnetwork_json)
            elif self.path == "/api/path":
                self._send_json(path_json)
            elif self.path == "/api/arrows":
                self._send_json(json.dumps({"arrows": m.arrow_markings}).encode("utf-8"))
            elif self.path == "/api/signals":
                self._send_json(signals_json)
            elif self.path == "/api/objects":
                self._send_json(objects_json)
            elif self.path == "/api/verdicts":
                self._send_json(json.dumps(build_verdicts()).encode("utf-8"))
            elif self.path.startswith("/api/incident"):
                qs = parse_qs(urlparse(self.path).query)
                name = (qs.get("f") or [""])[0]
                fp = os.path.join(AGENT_DIR, "incidents", os.path.basename(name))
                if name and os.path.exists(fp):
                    self._send_json(open(fp, "rb").read())
                else:
                    self.send_response(404)
                    self.end_headers()
            elif self.path.startswith("/api/road"):
                # Look a road up by its number.
                #
                # Road ids appear in every diagnostic -- "road 2809 needs lane
                # 4", "off the driving lanes at road 815" -- and finding one on
                # the map meant hunting. This answers with where it is and what
                # it is made of, so the viewer can jump straight there.
                qs = parse_qs(urlparse(self.path).query)
                rid = (qs.get("id") or [""])[0].strip()
                road = m.roads.get(rid)
                if not rid or road is None:
                    self._send_json(json.dumps(
                        {"error": "no road %r" % rid}).encode("utf-8"))
                else:
                    pts = []
                    n = max(2, int(road.length / 5.0))
                    for k in range(n + 1):
                        try:
                            x, y, _h = road.xy_hdg(road.length * k / n)
                            pts.append([round(x, 2), round(y, 2)])
                        except Exception:
                            pass
                    secs = []
                    for k, sec in enumerate(road.lane_sections):
                        lanes = {}
                        for lid, ln in sec.lanes.items():
                            if lid == 0:
                                continue
                            lanes[str(lid)] = {
                                "type": ln.type,
                                "w": round(ln.width_at(0.0), 2),
                                "pred": ln.pred_id, "succ": ln.succ_id}
                        secs.append({"i": k, "s": round(sec.s, 1), "lanes": lanes})
                    mid = pts[len(pts) // 2] if pts else [0, 0]
                    self._send_json(json.dumps({
                        "id": rid,
                        "length": round(road.length, 1),
                        "junction": str(getattr(road, "junction", "-1")),
                        "centre": mid,
                        "points": pts,
                        "sections": secs,
                        "driving": sorted(
                            (l for l in road.all_driving_lane_ids()),
                            key=lambda v: (v > 0, abs(v))),
                    }).encode("utf-8"))
            elif self.path == "/api/waypoints":
                self._send_json(waypoints_json)
            elif self.path == "/api/stoplines":
                self._send_json(stoplines_json)
            elif self.path == "/api/state":
                self._send_json(json.dumps(_with_freshness(state.get())).encode("utf-8"))
            elif self.path.startswith("/api/nearest"):
                qs = parse_qs(urlparse(self.path).query)
                try:
                    x = float(qs["x"][0])
                    y = float(qs["y"][0])
                except (KeyError, ValueError, IndexError):
                    self.send_response(400)
                    self.end_headers()
                    return
                rid, s, dist = m.nearest_road_s(x, y)
                self._send_json(json.dumps({"roadId": rid, "s": round(s, 1), "dist": round(dist, 2)}).encode("utf-8"))
            else:
                self.send_response(404)
                self.end_headers()

        def do_POST(self):
            length = int(self.headers.get("Content-Length", 0))
            raw = self.rfile.read(length) if length else b"{}"
            try:
                body = json.loads(raw or b"{}")
            except json.JSONDecodeError:
                body = {}

            if self.path == "/api/mode":
                mode = body.get("mode")
                if mode not in ("auto", "manual"):
                    self.send_response(400)
                    self.end_headers()
                    return
                manual.set_mode(mode)
                self._send_json(json.dumps({"mode": mode}).encode("utf-8"))
            elif self.path == "/api/manual":
                if manual.get_mode() != "manual":
                    self.send_response(409)  # ignored -- not in manual mode
                    self.end_headers()
                    return
                steer = max(-MANUAL_STEER_RAD, min(MANUAL_STEER_RAD, float(body.get("steering", 0.0))))
                accel = max(MANUAL_ACCEL_MIN, min(MANUAL_ACCEL_MAX, float(body.get("accel", 0.0))))
                turn = int(body.get("turnSignal", 0))
                manual.set_input(steer, accel, turn)
                self._send_json(b'{"ok":true}')
            else:
                self.send_response(404)
                self.end_headers()

    return Handler


DATA_DIR = Path(__file__).parent / "data"
# The cleaned map. Only <width> and <laneOffset> differ from the original --
# 5761 more width entries and 1088 more laneOffset entries -- so the road
# network, junctions, signals, stop lines and reference-line geometry are
# byte-identical, and 99.8% of lane centres land within 1 cm of where they
# were. What it fixes is the handful that did not: road 1927 at s=110-116 was
# out by a full lane (3.30 m), road 1603 by 1.52 m, road 2801 by 0.63 m. The
# route built on it carries 11 heading discontinuities against 14.
#
# VTD MUST LOAD THE SAME FILE. Every difference is a lane placement, so
# running this while the simulator still has the old map would put the path
# 3.3 m off the painted lane on road 1927.
DEFAULT_XODR = DATA_DIR / "HL_FMA_VTD_LivingLab_clean.xodr"
DEFAULT_ROUTE = DATA_DIR / "route_all.csv"
if not DEFAULT_XODR.exists():  # dev machine layout, data/ not bundled there
    DEFAULT_XODR = "/home/a/VIRES/VTD.2025.2/Runtime/Tools/RodDistro_0925131035_Rod2025.2/DefaultProject/Odr/HL_FMA_VTD_LivingLab.xodr"
    DEFAULT_ROUTE = "/home/a/Downloads/OneDrive_2026-08-19/route_example.csv"


def _off_path_m(gpc, x: float, y: float, idx) -> float:
    """Distance from the car to its own global path.

    To the PATH, not to the nearest path point. The points are 2 m apart, so
    the distance to the nearest one is up to 1.0 m even for a car sitting
    exactly on the line, and it swings between 0 and 1 m every two metres of
    travel. Recorded at road 2810 the reading went 0.06, 0.97, 0.09, 0.46,
    0.97 within a single path index at 25 km/h -- a lateral movement no car
    makes, and one that put a metre of phantom error into every off-path
    warning and into agent_track's "running wide" figure.

    Measuring to the segment between the points removes it: a car on the line
    reads zero wherever it is along the line.

    Searched in a window around the tracking cursor rather than over the
    whole path: this route crosses itself in twenty places, several of them
    at identical coordinates, so a global nearest-point search would report
    zero at exactly the moments the car is most lost."""
    if idx is None or not gpc.path:
        return 0.0
    lo = max(0, int(idx) - 40)
    hi = min(len(gpc.path), int(idx) + 40)
    best = 9e9
    for i in range(lo, hi - 1):
        ax, ay, _ = gpc.path[i]
        bx, by, _ = gpc.path[i + 1]
        vx, vy = bx - ax, by - ay
        L2 = vx * vx + vy * vy
        if L2 < 1e-12:
            d = (ax - x) ** 2 + (ay - y) ** 2
        else:
            t = ((x - ax) * vx + (y - ay) * vy) / L2
            t = 0.0 if t < 0.0 else (1.0 if t > 1.0 else t)
            qx, qy = ax + vx * t, ay + vy * t
            d = (qx - x) ** 2 + (qy - y) ** 2
        if d < best:
            best = d
    if hi - lo == 1:                      # a one-point window has no segment
        px, py, _ = gpc.path[lo]
        best = (px - x) ** 2 + (py - y) ** 2
    return round(math.sqrt(best), 2) if best < 9e8 else 0.0




REPLAN_LOCK = threading.Lock()
_replan_busy = [False]
# bumped whenever the path is replaced, so anything holding a copy
# of it can tell that its indices no longer mean anything
PATH_VERSION = [0]


def _remaining_waypoints(waypoints, x, y):
    """The waypoints still ahead, with the car's own position as the start.

    Which ones are behind is decided by distance along the list rather than
    by straight-line distance: this route crosses itself in twenty places, so
    "nearest waypoint" can be one we passed ten minutes ago.
    """
    best_i, best_d = 0, 1e18
    for i, (wx, wy) in enumerate(waypoints):
        d = (wx - x) ** 2 + (wy - y) ** 2
        if d < best_d:
            best_d, best_i = d, i
    tail = list(waypoints[best_i + 1:])
    if not tail:
        tail = list(waypoints[-1:])
    return [(x, y)] + tail


def replan_from_here(m, gpc, waypoints, x, y):
    """Rebuild the route from where the car actually is.

    Called when the local planner has been unable to find a way past
    something for STALL_REPLAN_S. Squeezing through on a thinner margin is
    already tried before this; when that fails too, the lane itself is the
    wrong plan and the router is the thing that should answer -- from the
    car's real position, with the lanes it can really see.

    The car is stationary while this runs, which is what makes a rebuild
    affordable at all. It replaces the controller's arrays in one assignment
    under a lock, because the control loop reads them every tick and a
    half-swapped path is worse than a stuck one.
    """
    try:
        wp = _remaining_waypoints(waypoints, x, y)
        if len(wp) < 2:
            return False
        built = build_global_path_with_maneuvers(m, wp)
        (dense, mans, rids, grades, lanes, counts, edges, curv,
         own_side, change_ok, own_lane, adjacent) = built

        limits = [m.road_speed_limits.get(r, DEFAULT_TARGET_SPEED_MPS)
                  for r in rids]
        limits = apply_zone_proximity(limits, dense, m.speed_markings)
        limits = fill_zone_gaps(limits, dense, DEFAULT_TARGET_SPEED_MPS)
        limits = apply_zone_lead_in(limits, dense, DEFAULT_TARGET_SPEED_MPS)
        limits = curve_speed_limits(dense, limits)
        limits = derate_steep_descents(limits, grades, MAX_GRADE_FOR_CONTROL,
                                       SPEED_OVER_GAIN)

        fresh = GlobalPathController(
            dense, maneuvers=mans, speed_limits=limits, grades=grades,
            lanes=lanes, road_ids=rids, lane_counts=counts,
            road_edges=edges, curvatures=curv, own_side=own_side,
            change_ok=change_ok, own_lane=own_lane, adjacent=adjacent,
            crosswalks=m.crosswalks)

        with REPLAN_LOCK:
            for attr in ("path", "maneuvers", "speed_limits", "grades",
                         "lanes", "road_ids", "lane_counts", "road_edges",
                         "curvatures", "own_side", "change_ok", "own_lane",
                         "adjacent"):
                if hasattr(fresh, attr):
                    setattr(gpc, attr, getattr(fresh, attr))
            gpc._last_idx = 0
            gpc._cursor_placed = False
            gpc._stall_since = None
            gpc._lane_hold = None
            gpc.overtaking = False
            gpc.signal_planner.reset()
            PATH_VERSION[0] += 1
        print("[server] replanned from (%.1f, %.1f): %d points, %d waypoints"
              % (x, y, len(dense), len(wp)))
        return True
    except Exception as exc:
        print("[server] replan failed: %s" % exc)
        return False
    finally:
        _replan_busy[0] = False


# Where to look for route files: the project's own, and whatever has been
# downloaded. New routes arrive as e-mail attachments and land in Downloads,
# so making the picker look there saves copying them by hand every time.
ROUTE_SEARCH_DIRS = [
    str(Path(__file__).parent / "data"),
    "/mnt/c/Users/신동준/Downloads",
    os.path.expanduser("~/Downloads"),
]


def _route_summary(path):
    """(waypoints, first point, last point) without building anything."""
    try:
        pts = load_route_csv(path)
    except Exception as exc:
        return None, str(exc)
    if not pts:
        return None, "no waypoints"
    return len(pts), "(%.0f, %.0f) -> (%.0f, %.0f)" % (
        pts[0][0], pts[0][1], pts[-1][0], pts[-1][1])


def pick_route(default_route):
    """Offer the route files found, and return the one chosen.

    Only when someone is actually at the terminal. Started from a script --
    which is how the controller normally comes up -- this returns the default
    without asking, because a prompt nobody can answer is a hang.
    """
    if not sys.stdin.isatty():
        return default_route

    seen = {}
    for d in ROUTE_SEARCH_DIRS:
        try:
            names = sorted(os.listdir(d))
        except OSError:
            continue
        for fn in names:
            if not fn.lower().endswith(".csv"):
                continue
            full = os.path.join(d, fn)
            real = os.path.realpath(full)
            if real in seen:
                continue
            seen[real] = full

    choices = sorted(seen.values())
    if not choices:
        return default_route

    print()
    print("경로 파일을 고르세요:")
    default_idx = None
    for i, full in enumerate(choices, 1):
        n, info = _route_summary(full)
        mark = ""
        if os.path.realpath(full) == os.path.realpath(str(default_route)):
            default_idx = i
            mark = "  (기본값)"
        where = os.path.dirname(full)
        if n is None:
            print("  %2d) %-28s  읽기 실패: %s" % (i, os.path.basename(full), info))
        else:
            print("  %2d) %-28s  경유지 %-4d %s%s"
                  % (i, os.path.basename(full), n, info, mark))
        print("      %s" % where)

    prompt = "번호 [%s]: " % (default_idx if default_idx else 1)
    while True:
        try:
            raw = input(prompt).strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return default_route
        if not raw:
            return choices[(default_idx or 1) - 1]
        if raw.isdigit() and 1 <= int(raw) <= len(choices):
            return choices[int(raw) - 1]
        print("  1 ~ %d 중에서 고르세요." % len(choices))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--xodr", default=str(DEFAULT_XODR))
    ap.add_argument("--route", default=str(DEFAULT_ROUTE))
    ap.add_argument("--host", default="127.0.0.1", help="VTD host running the HLVTD TCP bridge (9910)")
    ap.add_argument("--port", type=int, default=9910)
    ap.add_argument("--http-host", default="0.0.0.0", help="address the debug viewer HTTP server binds to")
    ap.add_argument("--http-port", type=int, default=8765)
    args = ap.parse_args()

    print(f"[server] loading HD map: {args.xodr}")
    m = OdrMap(args.xodr)
    print(f"[server] {len(m.roads)} roads, {len(m.junctions)} junctions loaded")

    print(f"[server] loading route: {args.route}")
    args.route = pick_route(args.route)
    print("[server] route: %s" % args.route)
    # Tell the agents which route this is. They each build their own copy of
    # the path to name an index and a road, and five of them used to have
    # data/route_all.csv hard-coded, so every run on another CSV was scored
    # against a route the car never drove.
    try:
        _agent_dir = os.environ.get("HLVTD_AGENT_DIR", "/tmp/hlvtd_agents")
        os.makedirs(_agent_dir, exist_ok=True)
        with open(os.path.join(_agent_dir, "route.txt"), "w",
                  encoding="utf-8") as _f:
            _f.write(str(args.route))
    except Exception as exc:
        print("[server] WARNING could not publish the route to the agents: %s" % exc)
    waypoints = load_route_csv(args.route)
    (dense_path, path_maneuvers, path_road_ids, path_grades,
     path_lanes, path_lane_counts,
     path_road_edges, path_curvature,
     path_own_side, path_change_ok,
     path_own_lane, path_adjacent) = build_global_path_with_maneuvers(m, waypoints)
    # Per-point target speed: the map's painted "30" marking is the only
    # speed data it has (see controller.DEFAULT_TARGET_SPEED_MPS), and it's
    # recorded per road, so every point on one of those roads gets the
    # zone speed and everything else the default.
    path_speed_limits = [m.road_speed_limits.get(rid, DEFAULT_TARGET_SPEED_MPS)
                         for rid in path_road_ids]
    # ...then lower it again wherever the GEOMETRY cannot be driven at the
    # posted speed. The map has no curve advisory speeds, so this is derived
    # from the path's own curvature and walked backwards into a reachable
    # approach profile -- see route_loader.curve_speed_limits.
    # Bring each posted zone forward so the car is already at its limit
    # before the line, and aim a little under it (see apply_zone_lead_in).
    # Carry each zone across the intersections inside it first, then start
    # it early -- in that order, so the lead-in applies to the zone's real
    # beginning and not to a marking part-way through it.
    # First by proximity to the paint, so a zone marked on the opposite
    # carriageway or a side road still applies, then bridge the junctions
    # inside it, then start it early.
    path_speed_limits = apply_zone_proximity(path_speed_limits, dense_path,
                                              m.speed_markings)
    path_speed_limits = fill_zone_gaps(path_speed_limits, dense_path,
                                        DEFAULT_TARGET_SPEED_MPS)
    path_speed_limits = apply_zone_lead_in(path_speed_limits, dense_path,
                                            DEFAULT_TARGET_SPEED_MPS)
    _posted_only = list(path_speed_limits)
    path_speed_limits = curve_speed_limits(dense_path, path_speed_limits)
    # ...and take off what the gravity feed-forward will not be able to
    # cancel on the descents steeper than its clamp.
    path_speed_limits = derate_steep_descents(
        path_speed_limits, path_grades, MAX_GRADE_FOR_CONTROL, SPEED_OVER_GAIN)
    curve_points = sum(1 for a, b in zip(path_speed_limits, _posted_only) if a < b - 0.1)
    zone_points = sum(1 for v in _posted_only if v < DEFAULT_TARGET_SPEED_MPS)
    import collections as _c
    _posted = _c.Counter(round(v * 3.6) for v in m.road_speed_limits.values())
    print("[server] posted speed markings: %s (roads)" % dict(sorted(_posted.items())))
    steep = sum(1 for g in path_grades if abs(g) > 0.03)
    print(f"[server] resolved GlobalPath: {len(dense_path)} points, "
           f"{len(path_maneuvers)} route maneuver(s) for turn-signal planning, "
          f"{zone_points} point(s) in a painted speed zone, "
          f"{curve_points} point(s) capped by curve geometry (min "
          f"{min(path_speed_limits) * 3.6:.0f} km/h), "
          f"{steep} point(s) on >3% grade (max {max((abs(g) for g in path_grades), default=0.0):.1%})")

    import collections as _c2
    _lc = _c2.Counter(path_lane_counts)
    print("[server] same-direction lanes along the route: %s (points); "
          "single-lane stretches are %.1f%% of it"
          % (dict(sorted(_lc.items())), 100.0 * _lc.get(1, 0) / max(1, len(path_lane_counts))))

    _solid = sum(1 for c in path_change_ok if not c)
    print("[server] lane change is barred by a solid line at %d of %d path "
          "points (%.0f%%)" % (_solid, len(path_change_ok),
                                100.0 * _solid / max(1, len(path_change_ok))))

    print("[server] precomputing road network for the viewer...")
    rn_json = json.dumps(build_roadnetwork_json(m)).encode("utf-8")
    kinks = find_path_kinks(dense_path)
    print(f"[server] path kink markers (diagnostic, >20deg turn): {len(kinks)}")
    conflicts = find_object_conflicts(dense_path, relevant_static_objects(m.map_objects))
    if conflicts:
        print(f"[server] WARNING: GlobalPath comes within unsafe clearance of {len(conflicts)} "
              f"static map object(s) -- see 'objectConflicts' in /api/path")
    else:
        print(f"[server] path vs. {len(m.map_objects)} static map objects: no clearance conflicts")
    arrow_conflicts = m.route_arrow_conflicts(m.lane_route_multi(waypoints))
    print(f"[server] arrow markings: {len(m.arrow_markings)}, scenario conflicts: {len(arrow_conflicts)}")
    path_json = json.dumps({
        "pts": [[round(p[0], 2), round(p[1], 2)] for p in dense_path],
        "kinks": kinks,
        "objectConflicts": conflicts,
        "arrowConflicts": arrow_conflicts,
    }).encode("utf-8")
    objects_json = json.dumps({
        # height<=5cm excluded -- flat road-mark decals, not real obstacles
        # (see find_object_conflicts); showing them would just clutter the
        # map with ~2700 markers a car is meant to drive over, not around.
        # crosswalk is the one exception: also flat (height=0) but worth
        # drawing as what it is (only 2 in this map) rather than dropping.
        "objects": [{"x": round(o["x"], 2), "y": round(o["y"], 2), "type": o["type"],
                     "subtype": o["subtype"], "width": round(o["width"], 2),
                     "length": round(o["length"], 2), "hdg": round(o["hdg"], 4)}
                    for o in m.map_objects
                    if o["radius"] > 0 and (o["height"] > 0.05 or o["type"] == "crosswalk")],
    }).encode("utf-8")
    # The route's own waypoints, in order. The global path is derived from
    # these by lane-level routing, so when the path goes somewhere surprising
    # the first question is always which waypoint sent it there -- and until
    # now the answer was only in a CSV.
    waypoints_json = json.dumps({
        "waypoints": [{"seq": i + 1, "x": round(wx, 2), "y": round(wy, 2)}
                      for i, (wx, wy) in enumerate(waypoints)],
    }).encode("utf-8")
    stoplines_json = json.dumps({
        "stopLines": [{"x": round(sl["x"], 2), "y": round(sl["y"], 2),
                       "hdg": round(sl["hdg"], 4), "width": round(sl["width"], 2)}
                      for sl in m.stop_lines],
        # the diamonds that warn of a crossing ahead -- see
        # OdrMap.crossing_warnings for why these are not the crossings
        "crosswalks": [{"x": round(c["x"], 2), "y": round(c["y"], 2),
                        "hdg": round(c["hdg"], 4),
                        "length": round(c["length"], 2),
                        "width": round(c["width"], 2)}
                       for c in m.crosswalks],
        "crossingWarnings": [{"x": round(c["x"], 2), "y": round(c["y"], 2),
                              "hdg": round(c["hdg"], 4),
                              "length": round(c["length"], 2),
                              "width": round(c["width"], 2)}
                             for c in m.crossing_warnings],
    }).encode("utf-8")
    print(f"[server] {len(m.stop_lines)} stop lines, "
          f"{len(m.crosswalks)} crosswalks, "
          f"{len(m.crossing_warnings)} crossing-warning marks loaded for viewer")
    def _round_signal(s: dict) -> dict:
        r = {"id": s["id"], "x": round(s["x"], 2), "y": round(s["y"], 2), "hdg": round(s["hdg"], 4)}
        if "stopX" in s:
            r.update(stopX=round(s["stopX"], 2), stopY=round(s["stopY"], 2), stopHdg=round(s["stopHdg"], 4))
        if "fromLane" in s:
            r.update(fromLane=s["fromLane"], toLane=s["toLane"])
        return r

    signals_json = json.dumps({"signals": [_round_signal(s) for s in m.controller_records()]}).encode("utf-8")

    state = SharedState()
    gpc = GlobalPathController(dense_path, maneuvers=path_maneuvers,
                                speed_limits=path_speed_limits, grades=path_grades,
                                lanes=path_lanes, road_ids=path_road_ids,
                                lane_counts=path_lane_counts,
                                road_edges=path_road_edges,
                                curvatures=path_curvature,
                                own_side=path_own_side,
                                change_ok=path_change_ok,
                                own_lane=path_own_lane,
                                adjacent=path_adjacent,
                                crosswalks=m.crosswalks)
    signal_boundaries = []
    for road_id in set(path_road_ids):
        if road_id in m.roads:
            signal_boundaries.extend(m.sample_lane_boundaries(road_id))
    gpc.signal_planner.set_lane_boundaries(signal_boundaries)
    manual = ManualControl()

    client = HlvtdClient(host=args.host, port=args.port)
    stop_evt = threading.Event()
    try:
        print(f"[server] connecting to VTD at {args.host}:{args.port} ...")
        client.start()
        print("[server] connected")
    except OSError as e:
        print(f"[server] WARNING: could not connect to VTD ({e}); viewer will show map+path only, no live ego")

    ctrl_thread = threading.Thread(target=control_loop, args=(client, gpc, state, stop_evt, m, manual, waypoints), daemon=True)
    ctrl_thread.start()

    handler = make_handler(state, rn_json, path_json, signals_json, objects_json,
                            stoplines_json, waypoints_json, manual, m)
    httpd = ThreadingHTTPServer((args.http_host, args.http_port), handler)
    print(f"[server] debug viewer: http://<this-machine-ip>:{args.http_port}/  (bound to {args.http_host})")
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        stop_evt.set()
        client.stop()


if __name__ == "__main__":
    main()
