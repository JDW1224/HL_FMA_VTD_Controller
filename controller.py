#!/usr/bin/env python3
"""First-cut controller: base GlobalPath tracking (Pure Pursuit + speed P-control)
overridden by an event/mission layer (traffic light state, nearby-object safety
braking). This is a scaffold to extend, not a finished competition entry --
see the "TODO(team)" markers for the parts that need real map-derived data
(per-road speed limits, protected zones, stop-line positions) that HL_VTD's
map does not expose programmatically.
"""
from __future__ import annotations

import math
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

from hlvtd_client import Frame, TL_STATE_NAMES
from odr_map import EGO_WIDTH_M, object_clearance
from route_loader import PathManeuver, nudge_path_from_objects
from turn_signal_controller import PathTurnSignalPlanner, TurnSignalDebug

_WIDE_PATH_EXECUTOR = ThreadPoolExecutor(max_workers=1,
                                         thread_name_prefix="wide-path")

# Vehicle geometry. These are the SIMULATOR's own numbers, read out of
# VTD's vehicle definition (HyundaiIoniq6_23.xml: WheelBase="2.944"
# MaxSteering="0.48" SteeringRatio="16.8" DistFront="3.808"), not the
# published road-car specification -- what the dynamics model uses is what
# the controller has to invert.
#
# WHEELBASE_M was previously 3.808 + 1.04 = 4.848, which is the ego's
# overall LENGTH, not its wheelbase. Pure pursuit's steering angle is
# atan(2*L*sin(alpha)/ld), linear in L, so a 65% overestimate meant a 65%
# over-steer command in every corner.
WHEELBASE_M = 2.944
# hl_vtd_config.json sets egoReferencePoint = "rear_axle_center", so the
# x,y on the wire is the rear axle and the bumper is this far ahead of it.
REAR_AXLE_TO_FRONT_M = 3.808
EGO_FRONT_OVERHANG_M = 3.808
# rear axle -> rear bumper, from the same HyundaiIoniq6_23 definition. Needed
# to answer whether something is actually behind the car rather than merely
# no longer in front of it.
EGO_REAR_OVERHANG_M = 1.04

# VTD MaxSteering, at the road wheel (0.48 rad = 27.5 deg, i.e. a 12.53 m
# turning circle at SteeringRatio 16.8). The old 0.35 clipped commands the
# vehicle could actually have executed, which is what made tight turns
# under-steer out of the lane even once the wheelbase was right.
STEER_MAX_RAD = 0.48
ACCEL_MAX = 2.0
ACCEL_MIN = -6.0

# Course policy: assume 50 km/h on unposted roads and target 2 km/h below
# it. This is an explicit conservative policy, not an XODR-derived limit.
# Painted/manual 30 zones retain their 28 km/h target after zone margin.
DEFAULT_TARGET_SPEED_MPS = 48.0 / 3.6
SPEED_ZONE_MPS = 30.0 / 3.6

LOOKAHEAD_MIN = 4.0
LOOKAHEAD_GAIN = 0.6  # lookahead = LOOKAHEAD_MIN + LOOKAHEAD_GAIN * speed
# How far inside a corner the geometry of pure pursuit is allowed to put the
# car. The lookahead is capped at sqrt(8 * this / curvature) to hold it.
#
# Tightening this makes the steering busier, because the cap shortens the
# lookahead. 0.06 held the cut-in to 0.30 m simulated (0.17 m measured live)
# but the ride was noticeably twitchy. 0.10 gives back 18% of the steering
# activity for a worst case of 0.41 m simulated -- still inside rule 5's
# 0.5 m, and the live figure has consistently run about half the simulated
# one. Going further is not free: at 0.15 the R=8 m corner lands on exactly
# 0.50 m, with no margin left at all.
# How far ahead the gravity feed-forward looks. Roughly a reaction time --
# far enough to catch a crest, short enough not to pre-empt a slope the car
# has not reached.
GRADE_PREVIEW_S = 0.8
# The global path's sample spacing, for turning a preview distance into an
# index offset.
PATH_STEP_M = 2.0

# How far ahead the speed profile is read. See target_speed_ahead: short,
# because the profile is already a reachable deceleration ramp and taking
# the minimum over a long window would brake for a corner that is still far
# away.
SPEED_PREVIEW_S = 0.9
# ...and never less than the distance it takes to slow down.
#
# 0.9 s is 12 m at 50 km/h, and the corner that matters is usually further
# off than that. Approaching the left turn at road 1835 the profile rose to
# 58 km/h between two bends; the car chased it at full throttle, saw the
# 15.9 km/h corner far too late, and went into it at 38 -- two and a half
# times the limit -- which is why it could not hold the turn and lost the
# path entirely.
#
# The profile itself was fine. curve_speed_limits walks it backwards so every
# value is reachable from the one before, but "reachable" assumes the car
# starts braking when the ramp starts, and a proportional controller aimed
# 12 m ahead starts late and stays behind the whole way down.
#
# Looking ahead by v^2/(2a) is the distance the car needs to be able to act
# at all. 1.5 m/s^2 is a comfortable rate, well inside what it can do, so
# the preview is longer than the braking it will actually use.
SPEED_PREVIEW_DECEL_MPS2 = 1.5
SPEED_PREVIEW_MIN_M = 4.0

CORNER_CUT_ALLOWANCE_M = 0.10
# ...but never shorter than this, or the command starts chasing the path's
# own sampling noise rather than its shape. Raised with the allowance above,
# for the same reason.
LOOKAHEAD_CORNER_MIN = 3.0


def _curvature_of(path: Sequence[Tuple[float, float, float]],
                   baseline_m: float = 10.0) -> List[float]:
    """Unsigned curvature at each point of a short path."""
    n = len(path)
    if n < 3:
        return [0.0] * n
    step = math.hypot(path[1][0]-path[0][0], path[1][1]-path[0][1]) or 2.0
    half = max(1, int(round(baseline_m / step / 2.0)))
    out = [0.0] * n
    for i in range(n):
        a, b = max(0, i - half), min(n - 1, i + half)
        if b <= a:
            continue
        dh = (path[b][2] - path[a][2] + math.pi) % (2.0 * math.pi) - math.pi
        arc = sum(math.hypot(path[k+1][0]-path[k][0], path[k+1][1]-path[k][1])
                  for k in range(a, b))
        if arc > 1e-6:
            out[i] = abs(dh) / arc
    return out

# Where the route loops back near itself in XY space (a ramp/cloverleaf, or a
# lane-change ribbon whose "from" and "to" lanes physically cross), a pure
# nearest-XY search inside the tracking window can snap onto the wrong strand
# -- it's closer in meters but hundreds of path-points away, i.e. running the
# opposite or a sharply different direction. The real ego can't have gotten
# there since the last tick, so reject any candidate whose stored path
# heading disagrees with the ego's current heading by more than this much.
PATH_HEADING_GATE_RAD = math.radians(90)

# If the incremental search window's best match is still farther than this,
# the window itself has gone stale (the car is nowhere near it) rather than
# the path just curving loosely -- see _closest_idx's docstring.
LOST_TRACK_DIST_M = 15.0

# Two candidate path points this close together are indistinguishable as an
# answer to "where is the car", so the choice between them is settled by which
# one continues the strand already being followed, not by distance.
TIE_M = 2.5

OBJECT_BRAKE_DISTANCE_M = 12.0
OBJECT_STOP_DISTANCE_M = 4.0
OBJECT_FRONT_HALF_ANGLE_RAD = math.radians(35)

TL_STOP_STATES = {1, 2, 6}  # red, yellow, flashing -> stop
TL_GO_STATES = {3, 4, 5}    # green, left-arrow, green+left -> proceed
# Flashing red is a STOP-THEN-GO, not a stop.
#
# Rule 9: "범퍼 기준 정지선 2m 이내에서 0.5초 이상 1회 이상 정지 필요 /
# 무정차 통과 시: 중대". Treating it as a plain stop satisfies the first
# half and then never releases -- the light stays flashing, so the car waits
# at it for the rest of the run, which rule 8 scores as stopping without
# reason (5 s minor, 10 s major) on top of not finishing.
TL_FLASHING_STATE = 6
# How long the car must be stopped for the pause to count.
TL_PAUSE_S = 0.7          # rule 9 asks 0.5 s; hold a little longer than that
TL_PAUSE_SPEED_MPS = 0.3


def _normalize_angle(a: float) -> float:
    while a > math.pi:
        a -= 2 * math.pi
    while a < -math.pi:
        a += 2 * math.pi
    return a


def _world_to_ego(dx: float, dy: float, ego_heading: float) -> Tuple[float, float]:
    """World-frame delta -> ego-frame (forward, left)."""
    c, s = math.cos(ego_heading), math.sin(ego_heading)
    forward = dx * c + dy * s
    left = -dx * s + dy * c
    return forward, left


@dataclass
class DebugInfo:
    """Everything the control tick decided AND what it decided it from, so
    the debug viewer can show the reasoning rather than just the outcome --
    a wrong stop position or an unexpected swerve is far quicker to place
    on the map than to infer from a steering/accel number alone."""
    active_event: str
    target_speed_mps: float
    lookahead_pt: Optional[Tuple[float, float]]
    nearest_object_dist: Optional[float]
    path_progress_idx: int
    turn_signal_debug: TurnSignalDebug
    stalled_s: float = 0.0
    # the stop position actually being braked toward this tick (a real
    # stop line via OdrMap.controller_stop_xy, else the signal head), how
    # far ahead of the car it is, and what the braking decision was
    tl_stop_pt: Optional[Tuple[float, float]] = None
    tl_dist_m: Optional[float] = None
    tl_reason: str = "NONE"
    # the LOCAL path actually being tracked this tick (corridor-selected,
    # see build_local_path) -- differs from the GlobalPath exactly where an
    # avoidance swerve is happening, which is otherwise invisible
    local_path: Optional[List[Tuple[float, float]]] = None
    local_worst_clearance_m: Optional[float] = None
    local_plan_reason: str = 'TRACKING'
    local_conflict_distance_m: Optional[float] = None
    # road grade at the ego (dz/ds signed along travel) and the along-track
    # acceleration gravity is contributing because of it
    grade: float = 0.0
    gravity_accel_mps2: float = 0.0
    # bumper-to-bumper gap and speed of the vehicle ACC is following, and
    # how far ahead the pedestrian yield is braking to -- all None when
    # that layer is not active this tick
    lead_gap_m: Optional[float] = None
    lead_speed_mps: Optional[float] = None
    vru_yield_dist_m: Optional[float] = None
    overtaking: bool = False


class GlobalPathController:
    def __init__(self, path: List[Tuple[float, float, float]],
                 maneuvers: Optional[Sequence[PathManeuver]] = None,
                 speed_limits: Optional[Sequence[float]] = None,
                 grades: Optional[Sequence[float]] = None,
                 lanes: Optional[Sequence[int]] = None,
                 road_ids: Optional[Sequence[str]] = None,
                 lane_counts: Optional[Sequence[int]] = None,
                 road_edges: Optional[Sequence[Tuple[float, float]]] = None,
                 curvatures: Optional[Sequence[float]] = None,
                 own_side: Optional[Sequence[Tuple[float, float]]] = None,
                 change_ok: Optional[Sequence[bool]] = None,
                 own_lane: Optional[Sequence[Tuple[float, float]]] = None,
                 adjacent: Optional[Sequence[Tuple[Optional[float], Optional[float]]]] = None,
                 crosswalks: Optional[Sequence[dict]] = None):
        self.path = path  # list of (x, y, hdg)
        self.maneuvers = tuple(maneuvers or ())
        # per-point target speed (m/s), parallel to self.path -- built by
        # the caller from OdrMap.speed_limit_roads (see server.py). None
        # means "no per-point data", and every point falls back to
        # DEFAULT_TARGET_SPEED_MPS.
        self.speed_limits = tuple(speed_limits or ())
        # per-point road grade (dz/ds signed along travel), from the map's
        # <elevationProfile> -- see route_loader._grade_per_point.
        self.grades = tuple(grades or ())
        # per-point lane id and road id, parallel to self.path -- read
        # together to test a signal's <validity> span against the ego's
        # actual lane (see server.py's control_loop).
        self.lanes = tuple(lanes or ())
        self.road_ids = tuple(road_ids or ())
        # ids of pedestrians currently being yielded to, carried across
        # ticks so the yield has hysteresis (see vru_override)
        self.vru_yield_ids: set = set()
        # when each yielded-to pedestrian first got clear of the road, so
        # the hold can outlast a single noisy sample (see vru_override)
        self.vru_cleared_at: dict = {}
        self.vru_stationary_tracks: dict = {}
        self.crosswalk_stationary_tracks: dict = {}
        # when the lead in front first stopped, and whether that has lasted
        # long enough to commit to passing it (see step())
        # how many same-direction driving lanes exist at each point -- what
        # decides whether passing is even a legal manoeuvre here
        self.lane_counts = tuple(lane_counts or ())
        # (left, right) offset of the paved road edges from each path point,
        # for deciding when a pedestrian has finished crossing (rule 10)
        self.road_edges = tuple(road_edges or ())
        # (left, right) offsets of the lanes going OUR way -- what an
        # avoidance is allowed to use. Crossing the centre line is rule 4,
        # the same major as mounting the kerb, so the carriageway is not the
        # limit; our own side is.
        self.own_side = tuple(own_side or ())
        # whether the lane boundary beside us may legally be crossed here,
        # and the bounds of our own lane for where it may not (rule 6: one
        # crossing of a solid line is a minor, two is a major)
        self.change_ok = tuple(change_ok or ())
        self.own_lane = tuple(own_lane or ())
        # offset to the centre of the neighbouring lane on each side -- what
        # an overtake aims at, rather than the minimum clearance
        self.adjacent = tuple(adjacent or ())
        # painted pedestrian crossings, for rule 10 (see vru_override)
        self.crosswalks = tuple(crosswalks or ())
        # per-point path curvature, for shortening the lookahead in corners.
        # Computed here when the caller has none -- the local path is a
        # throwaway 21-point slice and this is cheap on it.
        if curvatures is None and len(path) > 2:
            curvatures = _curvature_of(path)
        self.curvatures = tuple(curvatures or ())
        self.lead_stopped_since: Optional[float] = None
        self.overtaking = False
        self._committed_shift = None
        self._committed_local_path = None
        self._committed_local_key = None
        # an overtake, once committed, is latched: see step(). These hold
        # what it was committed against.
        self.overtake_since: Optional[float] = None
        # when the car last started being both stopped and blocked
        self.blocked_since: Optional[float] = None
        self.overtake_lead_id: Optional[int] = None
        # which flashing-red signal we have already paused at, and since
        # when the current pause has been going (see traffic_light_override)
        self.paused_signals: set = set()
        self.pause_started: Optional[float] = None
        # Time at which the currently selected intersection signal first
        # became permissive. Used to distinguish a parked vehicle from one
        # that is merely waiting for red.
        self._go_signal_id: Optional[int] = None
        self._go_signal_since: Optional[float] = None
        self._last_idx = 0
        # whether _last_idx means anything yet. Until the cursor has been
        # placed once, there is no strand to stay on, and biasing the tie
        # break towards index 0 -- which is what _last_idx starts as -- would
        # reintroduce the earliest-strand preference the tie break exists to
        # remove, at exactly the moment there is no evidence either way.
        self._cursor_placed = False
        self.signal_planner = PathTurnSignalPlanner()
        # last target actually commanded, so a rise can be rate limited
        self._target_prev: Optional[float] = None
        self._target_t: Optional[float] = None
        # how long we have been stopped by something we could not plan past
        self._stall_since: Optional[float] = None
        # lateral offset of the lane a completed pass left us in, if any
        self._lane_hold: Optional[float] = None
        # speed history of the objects around us, for predicting where they
        # will be rather than only where they are
        self.motion = _ObjectMotion()
        self.conflict_hold = _ConflictHold()
        # the overtake latch as it stood at the END of the previous tick --
        # the only place it can be read to see the latch drop, because step()
        # updates it well after the point that needs to know
        self._overtaking_was: bool = False
        # ...and the tail of that offset while it is being given back
        self._lane_return: Optional[float] = None
        self._lane_return_left: float = 0.0
        # A pass made by the full-width lattice may finish several lanes
        # away from the global path. Its return must use that same planner.
        self._wide_return_pending: bool = False
        self._wide_return_future = None
        self._wide_return_retry_at: float = 0.0
        self._return_aligned_since = None
        self._tick_t: Optional[float] = None

    def target_speed_at(self, idx: int) -> float:
        if 0 <= idx < len(self.speed_limits):
            return self.speed_limits[idx]
        return DEFAULT_TARGET_SPEED_MPS

    def target_speed_ahead(self, idx: int, speed_mps: float) -> float:
        """The lowest speed the profile asks for over the next moment of
        travel, not the one it asks for underneath the rear axle.

        The profile is already brake-reachable -- curve_speed_limits walks
        v^2 = v_next^2 + 2*a*ds backwards so every value can be met from the
        one before it. What was missing is that the longitudinal controller
        is a proportional one: aimed at the value AT the car, it only starts
        braking once the profile has already dropped, and then chases it
        down. Measured through road 2939's corner, that lag ran the car
        26.7 km/h where the profile said 21.0, and 24.5 where it said 18.6 --
        about 6 km/h over all the way in, arriving at the apex with the
        steering already saturated and no authority left to hold the line.

        A short preview turns that lag into a lead. It is deliberately short:
        the profile is a decelerating ramp, so taking the minimum over a long
        window would flatten the ramp and brake far earlier than needed.
        """
        if not self.speed_limits:
            return DEFAULT_TARGET_SPEED_MPS
        i0 = max(0, min(idx, len(self.speed_limits) - 1))
        span = max(SPEED_PREVIEW_MIN_M, speed_mps * SPEED_PREVIEW_S,
                   speed_mps * speed_mps / (2.0 * SPEED_PREVIEW_DECEL_MPS2))
        best = self.speed_limits[i0]
        run = 0.0
        for i in range(i0, len(self.speed_limits) - 1):
            run += math.hypot(self.path[i + 1][0] - self.path[i][0],
                              self.path[i + 1][1] - self.path[i][1])
            if run > span:
                break
            best = min(best, self.speed_limits[i + 1])
        return best

    def grade_at(self, idx: int) -> float:
        if 0 <= idx < len(self.grades):
            return self.grades[idx]
        return 0.0

    def grade_ahead(self, idx: int, speed_mps: float) -> float:
        """The grade the car is about to be on, not the one it is on.

        A feed-forward that reads the grade underneath the rear axle is
        always one reaction-time late at a change. Cresting a hill on this
        route -- +6.7% falling to 0 over 8 m near index 4516 -- it was still
        adding throttle for a climb that had ended, and the car came off the
        crest at 61.3 km/h against a 58 target. Rule 1 allows 1 km/h over
        the posted 60.

        Reading GRADE_PREVIEW_S ahead instead lets the term fall away as the
        crest arrives rather than after it. On a steady slope the two are
        the same, so nothing changes where nothing is changing."""
        if not self.grades:
            return 0.0
        ahead_m = max(2.0, speed_mps * GRADE_PREVIEW_S)
        j = min(len(self.grades) - 1,
                idx + max(1, int(round(ahead_m / PATH_STEP_M))))
        return self.grades[j]

    def lane_at(self, idx: int) -> Optional[int]:
        if 0 <= idx < len(self.lanes):
            return self.lanes[idx]
        return None

    def road_at(self, idx: int) -> Optional[str]:
        if 0 <= idx < len(self.road_ids):
            return self.road_ids[idx]
        return None

    def curvature_at(self, idx: int) -> float:
        if 0 <= idx < len(self.curvatures):
            return self.curvatures[idx]
        return 0.0

    def road_edges_at(self, idx: int) -> Tuple[float, float]:
        if 0 <= idx < len(self.road_edges):
            return self.road_edges[idx]
        return (12.0, -12.0)

    def lane_count_at(self, idx: int) -> int:
        """Same-direction driving lanes here. 1 when unknown -- the
        conservative answer, since it is the one that forbids passing."""
        if 0 <= idx < len(self.lane_counts):
            return self.lane_counts[idx]
        return 1

    def resync(self, x: float, y: float, heading: Optional[float] = None) -> None:
        """Full-path nearest-point search to reset the tracking cursor --
        _closest_idx() only scans a narrow window around the last index for
        speed, which goes stale (and starts aiming at the wrong stretch of
        path) after the car has been driven manually or teleported. Call
        this once when (re-)entering autonomous mode, so it picks up
        wherever the car actually is instead of scrambling to catch up.

        Same self-intersection hazard as _closest_idx (see PATH_HEADING_GATE_RAD)
        applies here too, over the whole path instead of just a window -- gate
        by heading first pass, and only fall back to ungated nearest-point if
        nothing passes the gate (e.g. heading not known yet)."""
        prefer = self._last_idx if self._cursor_placed else None
        best_i, best_d = self._nearest(x, y, 0, len(self.path), heading, prefer=prefer)
        if best_i is None:
            best_i, _ = self._nearest(x, y, 0, len(self.path), None, prefer=prefer)
        self._last_idx = best_i if best_i is not None else 0
        self._cursor_placed = True
        self.signal_planner.reset()
        self._startup_join_checked = False
        self._startup_join_active = False
        self.overtaking = False
        self._committed_shift = None
        self._committed_local_path = None
        self._committed_local_key = None
        self._lane_hold = None
        self._lane_return = None
        self._wide_return_pending = False
        self._wide_return_future = None
        self._wide_return_retry_at = 0.0
        self._return_aligned_since = None
        self._overtaking_was = False
        self.overtake_since = None
        self.overtake_lead_id = None
        self._go_signal_id = None
        self._go_signal_since = None
        # the local path holds no state -- it is rebuilt from the car's
        # actual pose every tick, so there is nothing to reset here

    def _nearest(self, x: float, y: float, lo: int, hi: int,
                 heading: Optional[float],
                 prefer: Optional[int] = None) -> Tuple[Optional[int], float]:
        """Nearest path index in [lo, hi).

        `prefer` breaks ties towards an index we already believe in. The route
        crosses itself in 20 places, and in some of them the two strands are
        not merely close but IDENTICAL: idx 11664 and idx 3129 are the same
        point to the centimetre, with the same heading, 8535 indices apart.
        With no tie-break the scan returns whichever it reaches first, which
        is always the earlier one, so any full-path recovery near an overlap
        threw the car thousands of points backwards down the route.

        Seen live: the cursor jumped 11664 -> 3129 in one tick, after which
        the controller steered by a different part of the lap while the car
        sat where it was -- 8.9 m off its own path, and holding 60 km/h
        through a 30 zone because the limit it was reading belonged to the
        other strand.
        """
        best_i, best_d = None, float("inf")
        for i in range(lo, hi):
            px, py, ph = self.path[i]
            if heading is not None and abs(_normalize_angle(ph - heading)) > PATH_HEADING_GATE_RAD:
                continue
            d = (px - x) ** 2 + (py - y) ** 2
            if d < best_d - TIE_M ** 2:
                best_d, best_i = d, i
            elif (prefer is not None and best_i is not None
                  and d < best_d + TIE_M ** 2
                  and abs(i - prefer) < abs(best_i - prefer)):
                # as close as the best so far, to within the noise: keep
                # whichever strand continues the one we were already on
                best_d, best_i = min(best_d, d), i
        return best_i, best_d

    def _closest_idx(self, x: float, y: float, heading: Optional[float] = None) -> int:
        # search forward from last index (path is followed monotonically)
        lo = max(0, self._last_idx - 5)
        hi = min(len(self.path), self._last_idx + 200)
        best_i, best_d2 = self._nearest(x, y, lo, hi, heading)
        if best_i is None:  # nothing in-window passed the heading gate -- ungated fallback
            best_i, best_d2 = self._nearest(x, y, lo, hi, None)
        if best_i is None or best_d2 > LOST_TRACK_DIST_M ** 2:
            # The window itself has fallen out of sync with where the car
            # actually is. _nearest always returns the least-bad candidate
            # it saw, no matter how far -- so a stale window doesn't fail
            # loudly, it just keeps confidently returning a wrong index
            # forever (this is what the viewer's live GlobalPath trim
            # exposed: the drawn line stuck starting from way behind the
            # car instead of catching up).
            #
            # UNGATED, not gated-then-ungated: a first version of this
            # recovery tried the heading gate here too, matching resync()'s
            # own two-stage approach -- verified live this can still fail
            # the exact same way as the stale window it's meant to replace,
            # whenever the true nearest point's stored heading happens to
            # disagree with the car's actual current heading by more than
            # the gate allows (an s-curve or lane-change ribbon the car
            # isn't perfectly aligned with, not necessarily a self-crossing
            # wrong-strand case): the gated full-path search then confidently
            # settles on some OTHER, equally-far point elsewhere that merely
            # happens to pass the gate, and recovery never even attempts the
            # ungated search that would have found the real answer. The
            # heading gate's purpose -- rejecting a closer wrong strand at a
            # self-crossing -- is already served by the normal incremental
            # window above; once things are already this far off track,
            # getting back near the car at all matters more than which
            # nearby strand it lands on.
            full_i, full_d2 = self._nearest(
                x, y, 0, len(self.path), None,
                prefer=self._last_idx if self._cursor_placed else None)
            if full_i is not None and (best_i is None or full_d2 < best_d2):
                best_i = full_i
        self._last_idx = best_i if best_i is not None else self._last_idx
        self._cursor_placed = True
        return self._last_idx

    def _lookahead_point(self, x: float, y: float, lookahead: float,
                          heading: Optional[float] = None) -> Tuple[Tuple[float, float], int]:
        i0 = self._closest_idx(x, y, heading)
        prev = None
        for i in range(i0, len(self.path)):
            px, py, _ = self.path[i]
            d = math.hypot(px - x, py - y)
            if d >= lookahead:
                # Land exactly `lookahead` away, by intersecting the circle
                # with the segment we just crossed it on, instead of taking
                # the far endpoint.
                #
                # The path is sampled every 2 m, so without this the point
                # actually used sits anywhere from `lookahead` to
                # `lookahead` + 2 m away, and the effective lookahead jumps
                # by up to a whole sample each tick. That is tolerable at
                # 8 m and not at the 2-3 m the corner cap asks for: the
                # quantisation becomes a large fraction of the lookahead
                # itself, and the steering command steps with it.
                if prev is not None:
                    ax, ay = prev
                    dx, dy = px - ax, py - ay
                    fx, fy = ax - x, ay - y
                    a = dx*dx + dy*dy
                    if a > 1e-9:
                        b = 2.0 * (fx*dx + fy*dy)
                        c = fx*fx + fy*fy - lookahead*lookahead
                        disc = b*b - 4.0*a*c
                        if disc >= 0.0:
                            t = (-b + math.sqrt(disc)) / (2.0*a)
                            if 0.0 <= t <= 1.0:
                                return (ax + dx*t, ay + dy*t), i
                return (px, py), i
            prev = (px, py)
        return self.path[-1][:2], len(self.path) - 1

    def pure_pursuit_steer(self, ego_x: float, ego_y: float, ego_heading: float, speed: float) -> Tuple[float, Tuple[float, float], int]:
        lookahead = LOOKAHEAD_MIN + LOOKAHEAD_GAIN * max(speed, 0.0)
        # Shorten it in a corner. Pure pursuit tracks a curve from the
        # inside, by roughly ld^2/(8R) -- at the 8 m radius of this map's
        # tightest turns and an 8 m lookahead that is most of a metre, which
        # is how the inside wheels ended up on the kerb. Solving that
        # relation for ld gives the cap: sqrt(8 * e / kappa) holds the
        # geometric cut-in to CORNER_CUT_ALLOWANCE_M.
        #
        # Measured on 90-degree turns of 8 to 20 m radius: 0.86 m of cut-in
        # uncapped, 0.23-0.30 m with the cap, against rule 5's 0.5 m (major,
        # -6). Steering chatter is unchanged from before the fix.
        idx_now = self._closest_idx(ego_x, ego_y, ego_heading)
        kappa = self.curvature_at(idx_now)
        if kappa > 1e-6:
            lookahead = min(lookahead,
                            math.sqrt(8.0 * CORNER_CUT_ALLOWANCE_M / kappa))
        lookahead = max(LOOKAHEAD_CORNER_MIN, lookahead)
        (lx, ly), idx = self._lookahead_point(ego_x, ego_y, lookahead, ego_heading)
        fwd, left = _world_to_ego(lx - ego_x, ly - ego_y, ego_heading)
        ld = math.hypot(fwd, left)
        if ld < 1e-3:
            return 0.0, (lx, ly), idx
        alpha = math.atan2(left, fwd)
        # WHEELBASE, not the front overhang. Pure pursuit's steering angle is
        # atan(2*L*sin(alpha)/ld) with L the wheelbase; this used
        # REAR_AXLE_TO_FRONT_M (3.808 m against the real 2.944 m), a 29%
        # over-steer on every command.
        steer = math.atan2(2.0 * WHEELBASE_M * math.sin(alpha), ld)
        steer = max(-STEER_MAX_RAD, min(STEER_MAX_RAD, steer))
        return steer, (lx, ly), idx

    def remaining_distance(self, idx: int) -> float:
        total = 0.0
        for a, b in zip(self.path[idx:], self.path[idx + 1:]):
            total += math.hypot(b[0] - a[0], b[1] - a[1])
        return total


G_MPS2 = 9.81
# Ceiling on the slope the gravity feed-forward is allowed to act on.
#
# Set from the route's own distribution rather than from what the map says
# is possible: descents reach -10.1% at p1 and the steepest single value is
# -39.6%, which is not a road. At the old 0.20 the feed-forward answered
# those artifacts with a standing -1.92 m/s^2 -- real, continuous braking on
# 0.9% of the route for a slope that is not there. 0.12 still covers every
# genuine slope on the route (p1 is inside it) and caps the artifact
# response at -1.17 m/s^2.
#
# DebugInfo.grade still reports the raw map value, so the artifact stays
# visible rather than being quietly hidden by the clamp.
MAX_GRADE_FOR_CONTROL = 0.12


def gravity_accel(grade: float) -> float:
    """Along-track acceleration gravity imposes on the ego at this road
    grade (dz/ds, signed along travel). Negative on a climb (gravity pulls
    back), positive on a descent (it pulls the car along).

    grade is a tangent, so the angle is atan(grade) -- using sin(grade)
    directly would be wrong by 8% at this map's p99 slope of 11.4%."""
    g = max(-MAX_GRADE_FOR_CONTROL, min(MAX_GRADE_FOR_CONTROL, grade))
    return -G_MPS2 * math.sin(math.atan(g))


def base_speed_command(current_speed: float, remaining_dist: float, target_speed: float,
                        grade: float = 0.0) -> float:
    """P control toward target speed, with end-of-path slowdown and a
    gravity feed-forward so a slope doesn't have to become speed error
    before the controller reacts to it.

    Without the feed-forward the P term alone has to absorb the whole hill:
    on this map's p99 grade (11.4%, 1.1 m/s^2) that is a standing ~0.9 m/s
    speed error at gain 1.2 -- the car creeps up climbs and runs away on
    descents. Subtracting the known gravity component instead leaves P to
    correct only real tracking error."""
    # Approach the actual final path point instead of setting the target to
    # zero throughout the last 8 m.  The old hard gate caused a permanent
    # stop when a red light happened to halt Ego inside that band: after the
    # light changed, the end-of-route command still demanded zero speed.
    # A distance profile permits the car to resume and places its rear-axle
    # reference point at the finish cone before holding it there.
    if remaining_dist <= 0.50:
        target_speed = 5.0
    else:
        target_speed = min(target_speed,
                           math.sqrt(2.0 * 1.0 * remaining_dist))
    err = target_speed - current_speed
    # Asymmetric on purpose. Being UNDER the target is a comfort question and
    # 1.2 is a comfortable approach; being OVER it is a speed limit being
    # broken, and the same gain gives it the same lazy first-order decay --
    # which is how the car crossed into a 30 zone at 34.3 km/h and took the
    # next stretch to shed the rest. Correcting an overshoot harder costs
    # nothing when the car is already at or below its target.
    gain = SPEED_OVER_GAIN if err < 0.0 else SPEED_UNDER_GAIN
    accel = gain * err - GRAVITY_FF_GAIN * gravity_accel(grade)
    # Over the target, never ask for throttle.
    #
    # On a climb the gravity term is large and positive -- +1.17 m/s^2 at this
    # map's clamp -- and it outvotes the P term for the first stretch of any
    # overshoot. Going over the crest of road 1602 the car was 0.9 km/h above
    # a 28 km/h target and the command was still +0.54 m/s^2; it carried on to
    # 31.8 and took 60 m to come back, which is the whole of item 2 at that
    # spot.
    #
    # Every speed finding on this route is on a climb and not one is on a
    # descent, which is not what an uncancelled gravity would look like --
    # measured over 16,005 frames the car achieves 0.16-0.24 m/s^2 MORE than
    # commanded on climbs, i.e. the slope is helping it along rather than
    # holding it back. Whether that is VTD compensating the gradient itself or
    # something else, asking for throttle while already over the limit is
    # wrong either way, so this does not depend on settling that question.
    #
    # It costs nothing below the target: err > 0 leaves the feed-forward
    # completely intact, so climbs are still driven with full compensation.
    if err < 0.0:
        accel = min(accel, 0.0)
    if target_speed <= 0.05:
        # A commanded stop must never come out as throttle. This mattered when
        # the gravity feed-forward was applied in full -- on a climb it is a
        # POSITIVE term and with a zero target it kept the car rolling instead
        # of stopping it, so a red light on a +6% grade never brought the car
        # to rest. It is harmless with GRAVITY_FF_GAIN at 0 and stays because
        # it is the guard that makes raising that gain safe again.
        accel = min(accel, 0.0)
        if current_speed < 0.3:
            # and hold the brake on rather than merely not accelerating, so
            # the car neither creeps over the line nor rolls back off it
            accel = min(accel, TL_HOLD_ACCEL)
    return max(ACCEL_MIN, min(ACCEL_MAX, accel))


# How far out to start paying attention at all. 40 m was not enough at the
# 60 km/h default: stopping from 16.7 m/s needs 34 m at a comfortable
# 4 m/s^2, so the light was noticed with almost nothing to spare and the
# approach was a hard stab at the brake rather than a stop.
# How much of the gravity feed-forward to apply. Full.
#
# This was set to 0 on a regression that could not support it, and the car
# got materially worse within one lap: 34 km/h through a place it had always
# taken at 13-19, 4.50 m off the road at road 2675, and three ticks of
# contact with vehicle #21. Restored.
#
# The regression fitted
#
#     achieved = a * commanded + b * gravity
#
# over 18,612 frames and returned b = -0.022, which I read as "the slope does
# not reach the car, so VTD must be cancelling it". That reading is wrong,
# and the mistake is worth writing down because the number looked convincing.
# `commanded` ALREADY contains the feed-forward -- it is gain*err - gravity.
# So the regressor and the term I was testing are the same quantity with
# opposite signs, and b measures only what gravity does BEYOND the
# compensation already applied. A feed-forward that works perfectly drives
# that residual to zero. b = 0 is what a CORRECT feed-forward looks like, not
# a redundant one. I had measured the term's success and called it evidence
# of its uselessness.
#
# To test this properly the feed-forward has to be varied independently of
# the slope -- which means changing the gain and comparing laps, not fitting
# the two collinear columns of one lap against each other.
GRAVITY_FF_GAIN = 1.0

SPEED_UNDER_GAIN = 1.2
SPEED_OVER_GAIN = 2.5


TL_BRAKE_DISTANCE_M = 80.0
# Where the FRONT BUMPER should come to rest relative to the stop line.
# Scoring requires a stop within 2 m before the line.  Aim 0.2 m inside that
# window so map/sampling noise cannot place a perfect stop just outside it,
# while leaving substantially more room for the measured actuator overrun.
TL_BUMPER_GAP_M = 1.8
# ...but the pose on the wire is the REAR AXLE (egoReferencePoint =
# "rear_axle_center"), so the distance this controller measures is to the
# rear axle and the bumper is EGO_FRONT_OVERHANG_M further along. Braking
# to 1 m of rear-axle distance therefore put the bumper 2.8 m PAST the
# line -- the "still creeping over the stop line" case. Stop the reference
# point short by the overhang and the bumper lands where intended.
TL_STOP_AT_M = EGO_FRONT_OVERHANG_M + TL_BUMPER_GAP_M
TL_FRONT_HALF_ANGLE_RAD = math.radians(60)  # signal head can sit off to the side of the approach

# The kinematic v^2/(2d) command is exactly enough to stop, which means any
# actuator lag or grade error puts the car over the line. Ask for this much
# more than the theoretical minimum.
# Comfortable deceleration for a planned stop at a signal. The approach is
# expressed as a SPEED at each distance -- v = sqrt(2*a*d) -- rather than as
# a deceleration, so that the one place that knows about gravity
# (base_speed_command) applies it once, to the speed error it actually has.
#
# Commanding the deceleration directly is what broke this on hills: the
# kinematic term v^2/(2d) is nearly zero at 80 m, but the gravity term added
# to it is not, so the car began braking hard the moment a red light came
# into range and came to a stop far short of it -- 40 m short on a -5%
# descent, 59 m on -12%, against 1.1 m on the flat. Rule 7 scores a stop
# more than 2 m from the line, and rule 8 scores stopping without reason
# within 30 m of it.
TL_APPROACH_DECEL = 2.5
TL_BRAKE_MARGIN = 1.25
# Below this speed, this close, hold the brake down rather than trusting
# v^2/(2d) -- at 0.5 m/s it commands ~0.06 m/s^2, which rolling resistance
# alone outlasts, and the car drifts over the line at walking pace.
TL_HOLD_SPEED_MPS = 0.8
TL_HOLD_ACCEL = -2.0
# The hold needs a distance gate too. Without one, a slow-moving car 51 m
# from a red light had the brake pinned and could never approach the line
# at all.
# This is the remaining distance to the bumper's stop target, not a
# general signal approach zone. A pedestrian may slow ego anywhere in
# the approach; that must not latch a zero signal speed 10 m early.
# Holding starts when the rear axle is within TL_HOLD_DISTANCE_M of its
# bumper-corrected stop target.
# Outside this band the signal speed profile allows approach again once
# the independently applied pedestrian/collision constraints clear.
TL_HOLD_DISTANCE_M = 2.0


def traffic_light_override(frame: Frame, ego_speed: float, tl_pos: Optional[Tuple[float, float]],
                            grade: float = 0.0,
                            paused_signals: Optional[set] = None
                            ) -> Tuple[Optional[float], Optional[float], str]:
    """Returns (speed_cap_mps, forward_distance_m, reason). The cap is None
    when this doesn't constrain anything; the distance and reason are
    reported either way so the viewer can show WHY it isn't braking
    ("the light is 80m off" vs "it's green") instead of just showing
    nothing happening.

    A speed cap, not an acceleration: see TL_APPROACH_DECEL.

    The wire protocol's traffic_light.id is whatever light VTD currently
    considers nearest -- it is reported even when nothing is actually close,
    so without this distance/bearing gate the car brakes for lights that are
    hundreds of meters away or behind it. tl_pos comes from resolving that id
    against the xodr's <signal> elements (see OdrMap.signal_xy).

    The braking accel itself is the plain kinematic v^2/(2*d) needed to
    reach 0 speed exactly at TL_STOP_AT_M, not a fixed distance-based ramp
    (-1.0 at TL_BRAKE_DISTANCE_M easing to -5.0 near the line, regardless
    of actual speed) the way this used to work. That fixed ramp assumed a
    speed roughly matching how far out it started reacting -- at this map's
    default cruise speed (8.33 m/s) stopping from TL_BRAKE_DISTANCE_M (40m)
    only takes ~0.9 m/s^2 on average, but the ramp was already commanding
    -1 to -5 m/s^2 well before that, so the car reached 0 speed with tens
    of meters STILL left to the line and just sat there -- "stopping way
    behind the line" wasn't a wrong target position, it was over-braking
    relative to the distance actually available. Deriving accel from the
    real v^2/(2d) relationship instead means it's mild whenever there's
    plenty of room (independent of TL_BRAKE_DISTANCE_M's specific value,
    which is now just "how far out to start paying attention at all") and
    only approaches ACCEL_MIN once genuinely needed to still stop in time,
    for whatever speed the car is actually doing."""
    if paused_signals is None:
        paused_signals = set()
    tl = frame.traffic_light
    if tl.id == 0:
        # VTD reports id 0 / UNASSIGNED whenever no light currently applies to
        # the ego -- distinct from a real light we failed to find in the map,
        # which is a defect worth seeing. Reporting both as NO_MAP_POSITION
        # made the normal no-light case look like a broken map lookup.
        return None, None, "NO_SIGNAL"
    if tl_pos is None:
        return None, None, "NO_MAP_POSITION"
    fwd, left = _world_to_ego(tl_pos[0] - frame.ego.x, tl_pos[1] - frame.ego.y, frame.ego.heading)
    if tl.state == TL_FLASHING_STATE and tl.id in paused_signals:
        # already paused here; rule 9 is satisfied and the light will never
        # change, so treat it as a give-way we have given way at
        return None, fwd, "FLASHING_CLEARED"
    if tl.state not in TL_STOP_STATES:
        return None, fwd, f"GO_{tl.state_name}"
    if fwd <= 0:
        return None, fwd, "BEHIND"
    if fwd > TL_BRAKE_DISTANCE_M:
        return None, fwd, "TOO_FAR"
    if abs(math.atan2(left, fwd)) > TL_FRONT_HALF_ANGLE_RAD:
        return None, fwd, "OFF_BEARING"
    if fwd <= TL_STOP_AT_M:
        return 0.0, fwd, "AT_STOP_LINE"
    stop_dist = fwd - TL_STOP_AT_M
    # v^2/(2d) is the deceleration needed in the road's own frame; gravity
    # adds to it on a descent and helps on a climb, so the command has to
    # cancel it or the car overshoots a downhill stop line by exactly the
    # slope's contribution.
    if ego_speed <= TL_HOLD_SPEED_MPS and stop_dist <= TL_HOLD_DISTANCE_M:
        return 0.0, fwd, "HOLDING"
    # The speed this approach may still be doing here. Nothing is commanded
    # while the car is already slower than that -- which is the whole point:
    # at 80 m from the line this is 62 km/h, so a car doing 30 simply carries
    # on and starts braking where braking is actually needed.
    # No extra margin on the profile itself: the proportional controller
    # already lags it, and shrinking the profile on top of that lag is what
    # left the car short of the line. Measured bumper distances with this:
    # 0.20 m on the flat, 1.00 m on a -12% descent, against rule 7's 2 m.
    cap = math.sqrt(2.0 * TL_APPROACH_DECEL * stop_dist)
    return cap, fwd, ("BRAKING" if cap < ego_speed else "APPROACHING")


def object_safety_override(frame: Frame, ego: "Frame") -> Tuple[Optional[float], Optional[float]]:
    """Scan nearby objects in ego frame; returns (capped_accel, nearest_forward_dist)."""
    nearest_fwd = None
    cap = None
    for obj in frame.objects:
        fwd, left = _world_to_ego(obj.x - frame.ego.x, obj.y - frame.ego.y, frame.ego.heading)
        if fwd <= 0:
            continue
        dist = math.hypot(fwd, left)
        angle = math.atan2(left, fwd)
        if abs(angle) > OBJECT_FRONT_HALF_ANGLE_RAD:
            continue
        if nearest_fwd is None or fwd < nearest_fwd:
            nearest_fwd = fwd
        if dist <= OBJECT_STOP_DISTANCE_M:
            cap = ACCEL_MIN
        elif dist <= OBJECT_BRAKE_DISTANCE_M:
            # linear ramp: far edge -> mild brake, near edge -> hard brake
            frac = (OBJECT_BRAKE_DISTANCE_M - dist) / (OBJECT_BRAKE_DISTANCE_M - OBJECT_STOP_DISTANCE_M)
            candidate = -1.0 - 4.0 * frac
            cap = candidate if cap is None else min(cap, candidate)
    return cap, nearest_fwd


# ---------------------------------------------------------------- ACC
# How far ahead to look for a lead vehicle. Beyond this a car ahead is not
# yet a following problem.
ACC_RANGE_M = 90.0
# Constant time gap. 1.6 s is the usual comfort setting; at 16.7 m/s that
# is 27 m plus the standstill gap.
ACC_TIME_GAP_S = 1.6
ACC_STANDSTILL_GAP_M = 4.0
ACC_K_GAP = 0.18
ACC_K_VEL = 0.9
ACC_STOP_APPROACH_DECEL = 1.0
ACC_STOP_SETTLE_S = 3.0
ACC_STOP_RESPONSE_S = 0.6
# Half-width of the corridor a vehicle must be inside to count as "in my
# lane". Slightly wider than the ego so a lead car tracking the far side
# of a curve is not dropped and re-acquired.
ACC_LANE_HALF_WIDTH_M = 1.8

# Reacting to a vehicle that is not in our lane yet but will be.
#
# Below this it is parked, not merging -- and every kerbside car would
# otherwise be predicted into our path the moment its reported speed
# flickers.
CUTIN_MIN_SPEED_MPS = 0.5
# How far ahead to believe a straight-line extrapolation of another driver.
# Beyond a few seconds it says more about our arithmetic than about them.
CUTIN_HORIZON_S = 4.0
# And it has to be actually coming across, not sitting at an angle: this much
# lateral movement within the horizon before it counts as a merge.
CUTIN_MIN_CLOSING_M = 0.8
# A lead whose rear is already this far behind the ego's front is being
# passed, not followed.
ACC_SIDLE_PAST_M = 0.8

# Reject the exact-zero clearances the path nudge produces. It solves for
# the push that makes clearance exactly 0, and floating point returns
# -5.87e-14 -- read as "blocked", which deadlocked the car against a
# footprint it was in fact clear of.
CLEARANCE_EPS_M = 0.02

# Lateral safety margin the LIVE clearance test uses, per side. Smaller than
# the static pass's map margin: map scenery is surveyed and never moves, so
# it can be given a wide berth, while a live object is measured and a wide
# berth on a narrow lane just means refusing to pass anything.
LOCAL_MARGIN_M = 0.25
# ...and more than that against a VEHICLE. 0.25 m is a sensible berth around
# a cone; passing a 2.5 m wide bus at 0.05 m of reported clearance, which is
# what the old figure allowed, is a contact waiting for one noisy sample.
# Lateral margin the LIVE clearance test keeps from a VEHICLE.
#
# 0.55 m was chosen to stop a pass ending 5 cm from a bus. It is still the
# floor a path has to clear, and a path that only just clears it is a path
# that scrapes past -- so an overtake now aims at the neighbouring lane's
# CENTRE (see _overtake_shift) and this only decides whether the result is
# acceptable, not how far over to go.
LOCAL_VEHICLE_MARGIN_M = 0.80
# The floor the margin drops to when the generous one leaves no way through.
#
# 0.22 m was fiction. The car tracks the planned path to about a metre in the
# places this margin gets used -- 1.35 m off path at road 2810 -- so a plan
# that leaves 22 cm is not a tight plan, it is a plan with no relationship to
# where the car will actually be. It scraped vehicle #32 three ticks running.
#
# The margin has to be larger than the tracking error it is planned against.
# Half a metre still clears the bus at road 2675, where the free width beside
# it measured 0.78 m.
LOCAL_MARGIN_TIGHT_M = 0.50
# The least room the car will ever plan to leave beside something, and the
# speed at which it insists on the full LOCAL_VEHICLE_MARGIN_M.
#
# The margin used to be a constant with a cliff in it: full clearance, or --
# below walking pace -- a relaxed one. Both halves were wrong in the same
# way. At road 1927 two cars were parked ten metres apart and staggered, and
# the widest gap through them was 0.05-0.30 m at a single offset. The planner
# wanted 0.80 m, found nothing, and stopped. It stayed stopped: with the
# relaxation gated on being nearly stationary the car first had to crawl to
# 4 km/h to be allowed to try, then sped up, then blocked again -- which is
# the dawdling in front of every parked bus on this route.
#
# A driver does not solve this with a threshold. They slow down until the gap
# they have is enough for the speed they are doing. So the margin is a
# function of speed, and speed is capped by the margin actually available:
# 0.80 m at 29 km/h, 0.15 m at walking pace, and never a refusal while any
# positive clearance exists. Stopping dead is the one outcome the run cannot
# afford -- every item after it is scored against a car that never arrived.
LOCAL_MARGIN_FLOOR_M = 0.15
MARGIN_FULL_SPEED_MPS = 8.0
# Squeezing is still driving: never plan a crawl slower than this, or the car
# talks itself to a halt by degrees.
SQUEEZE_MIN_SPEED_MPS = 1.4


# A car that never moves scores every item after it. Standing still is not a
# safe default -- it is the one outcome the run cannot recover from, and a
# deduction taken while getting past something is cheaper than a lap that
# ends where it stopped.
#
# So a blockage that outlasts this asks for a NEW ROUTE rather than for
# permission to force the old one. Squeezing past on a thinner margin is
# what the margin ladder already does within the lane; when even that fails,
# the lane itself is the wrong plan, and the router should be asked again
# from where the car actually is -- it can pick a different lane, which is
# the answer a driver would reach for.
#
# The car is stationary while this runs, so a rebuild taking a second or two
# costs nothing. Nothing here overrides a legitimate stop: a red light, a
# pedestrian, or a lead we are following is not a stall.
# Long enough that it is a deadlock and not a queue.
#
# At 8 s this fired twice in ten minutes of ordinary driving -- any wait
# behind a stopped car satisfies "the local planner cannot get past this",
# because a car directly in our lane is exactly what it cannot get past. Each
# firing replaced the path and blinded every agent that indexes by it.
#
# The case this exists for is the bus at road 2675: the overtake latch set,
# the margin ladder exhausted, and five minutes gone. So it now needs the
# latch as well -- we have decided to pass something and still cannot -- and
# ten seconds. Twenty was too long to wait out on a competition run; ten with
# the latch required still does not fire on an ordinary queue, because a
# queue does not set the latch.
STALL_REPLAN_S = 10.0


# After a pass, stay in the lane the pass ended in.
#
# The global path names one lane the whole way, so when the overtake latch
# released the plan snapped back to it: at road 2675 the steering went from
# -0.06 to -0.44 in a single tick with the car 2.78 m out, and it left the
# road at 34 km/h. Regenerating the route from the new position would fix
# that; holding the offset does the same thing to the car without rewriting
# twelve thousand points and the ten arrays indexed alongside them.
#
# The hold is released for a reason, never by expiry: the route wants the
# other lane for something coming up, the neighbouring lane stops existing,
# or crossing back stops being legal. Released that way it goes through the
# ordinary lane-change machinery -- eased, and with the indicator on.
LANE_HOLD_RELEASE_LOOKAHEAD_M = 70.0
# Over how much road the car comes back to the global path when the hold is
# released. Dropping the offset in one tick is what threw the steering from
# -0.06 to -0.44 at road 2675; spreading it over 30 m at 30 km/h makes the
# same move take three and a half seconds.
LANE_RETURN_M = 18.0
# How fast the target itself may rise, in m/s per second.
#
# Not the car's acceleration -- the TARGET's. At the end of the bus overtake
# on road 2675 the latch dropped and the target went 30 -> 58 km/h between
# two ticks, while the acceleration command was already pinned at its
# maximum and the steering was being yanked back toward the path. Full
# throttle and full lock at the same instant put the car 3.89 m onto the
# footway.
#
# 2.5 m/s^2 takes that same 28 km/h step over three seconds, which is long
# enough for the lateral recovery to finish first. It only ever limits the
# rise: a target that DROPS -- a zone, a red light, an obstacle -- applies at
# once, because those are the ones that matter.
TARGET_RISE_MPS2 = 2.5
# ...and how fast it may climb when there is no lateral recovery under way.
#
# The 2.5 above buys time for the STEERING to finish coming back. On the path,
# with neither latch set, there is nothing to wait for, and the slow ceiling
# turns a correct half-second brake into a full stop: a vehicle crossed in
# front at road 604, was gone in 0.8 s, and the car still ground down to
# 0.6 km/h inside the junction because the target had to walk back up from
# zero.
#
# 6.0 returns 28 km/h in a little over a second, which is about how briskly a
# driver pulls away once the thing they stopped for has gone.
TARGET_RISE_ON_PATH_MPS2 = 6.0
# What counts as "on the path" for that: near it, and not mid-manoeuvre.
TARGET_RISE_ON_PATH_OFFSET_M = 0.6


def margin_for_speed(v: float) -> float:
    """How much room to leave beside things, at this speed."""
    f = min(1.0, max(0.0, v) / MARGIN_FULL_SPEED_MPS)
    return LOCAL_MARGIN_FLOOR_M + (LOCAL_VEHICLE_MARGIN_M - LOCAL_MARGIN_FLOOR_M) * f


def speed_for_margin(mg: float) -> float:
    """...and the fastest we may go having left only that much."""
    if mg >= LOCAL_VEHICLE_MARGIN_M - 1e-9:
        return 1e9
    span = LOCAL_VEHICLE_MARGIN_M - LOCAL_MARGIN_FLOOR_M
    f = (mg - LOCAL_MARGIN_FLOOR_M) / span if span > 1e-9 else 0.0
    return max(SQUEEZE_MIN_SPEED_MPS, MARGIN_FULL_SPEED_MPS * f)
# A conflict inside this much of the window is where the car ALREADY is, not
# somewhere it is about to drive into.
#
# Once the car is overlapping something -- which happens after any contact,
# and after a respawn next to a parked vehicle -- every candidate path
# conflicts at distance zero, the local path reports a permanent blockage,
# and the brake stays down for good. Measured twice: worst clearance -0.17 m
# and -0.13 m, stationary, full brake, indefinitely. The way out of an
# overlap is to drive out of it, so the first stretch of the window is not
# allowed to veto that.
ALREADY_TOUCHING_M = 6.0

# An object this close to the ego reference point and this closely aligned
# with it is the ego, not an obstacle.
#
# VTD puts the ego in the object list: measured at 0.77 m from the rear axle
# with a heading difference of 0.25 degrees and dimensions 4.43 x 1.78 x
# 1.72 -- a car, stationary, sitting on top of us. Nothing the planner can
# do about an object it is already inside: every candidate path conflicts,
# the local path reports a permanent blockage, and the car stops for good.
# It spent 20% of a five-minute run in that state.
#
# The test is deliberately narrow. A real vehicle whose centre is within
# 2 m of our rear axle AND pointing the same way is one we have already
# collided with, and stopping does not undo that either -- the path is
# still the only sensible thing to follow.
SELF_ECHO_RADIUS_M = 2.0
SELF_ECHO_HEADING_RAD = math.radians(10)


def _blocks_forward(o: dict, ego) -> bool:
    """Can this object still be driven into by going forwards?

    Only if some part of it is ahead of the FRONT BUMPER. An object
    behind us is one we are driving away from, and treating it as a blockage
    is worse than useless: measured live, a vehicle 2.9 m BEHIND the ego held
    the local path at BLOCKED with a conflict distance of 0.0 and the brake
    pinned at -6, indefinitely. Braking cannot resolve something that is
    behind the car.

    Measured against the front bumper, not the rear axle. A car we are
    already touching lies partly ahead of the axle by definition: replayed
    from a recorded collision, #28 sat 1.46 m behind us, 5.37 m long, so its
    leading edge was 1.23 m ahead of the axle -- and an axle-based test kept
    it 'blocking' while the only way out of the overlap was forwards. The car
    sat there at full brake indefinitely.
    """
    fwd, _left = _world_to_ego(o["x"] - ego.x, o["y"] - ego.y, ego.heading)
    return fwd + o.get("length", 4.5) / 2.0 > EGO_FRONT_OVERHANG_M


def _is_self(o: dict, ego) -> bool:
    if math.hypot(o["x"] - ego.x, o["y"] - ego.y) > SELF_ECHO_RADIUS_M:
        return False
    dh = (o.get("hdg", 0.0) - ego.heading + math.pi) % (2.0 * math.pi) - math.pi
    return abs(dh) <= SELF_ECHO_HEADING_RAD



def local_curve_speed_cap(points, lateral_accel=1.8, brake=2.0):
    """Current speed ceiling that permits braking before each local bend."""
    # The ego anchor can be centimetres from the next sampled route point.
    # Curvature on that tiny triangle amplifies harmless tracking noise.
    # Use a physical baseline while retaining real lane-change curvature.
    sampled=[]
    for point in points:
        if not sampled or math.hypot(point[0]-sampled[-1][0],point[1]-sampled[-1][1]) >= 2.5:
            sampled.append(point)
    if points and sampled and points[-1] != sampled[-1] and math.hypot(points[-1][0]-sampled[-1][0],points[-1][1]-sampled[-1][1]) >= 1.25:
        sampled.append(points[-1])
    points=sampled
    cap = float("inf")
    distance = 0.0
    for i in range(1, len(points)-1):
        a,b,c = points[i-1],points[i],points[i+1]
        ab=math.hypot(b[0]-a[0],b[1]-a[1]);bc=math.hypot(c[0]-b[0],c[1]-b[1])
        ac=math.hypot(c[0]-a[0],c[1]-a[1])
        cross=abs((b[0]-a[0])*(c[1]-a[1])-(b[1]-a[1])*(c[0]-a[0]))
        if min(ab,bc,ac)>0.1:
            curvature=2.0*cross/(ab*bc*ac)
            if curvature>1e-5:
                cap=min(cap,math.sqrt(lateral_accel/curvature+2*brake*distance))
        distance+=ab
    return cap

def acc_accel(ego_speed: float, gap_m: float, lead_speed: float) -> float:
    """Constant-time-gap following, with a kinematic floor.

    The gap term alone (proportional to gap error) is a spring: it settles
    at the right distance but overshoots hard on a fast approach, because
    at 30 m of error it commands the same thing whether the lead is
    stationary or matching speed. The relative-velocity term damps that.

    Neither term is a guarantee, so the result is additionally bounded by
    the deceleration actually required -- v_rel^2/(2*room) -- which is what
    stops the car behind a stationary vehicle rather than in it."""
    desired = ACC_STANDSTILL_GAP_M + ACC_TIME_GAP_S * ego_speed
    a = ACC_K_GAP * (gap_m - desired) + ACC_K_VEL * (lead_speed - ego_speed)
    # Preserve positive acceleration when there is usable stopping room.
    # The old closing-speed branch unconditionally removed it, even at 0.2 km/h.
    room = max(0.0, gap_m - ACC_STANDSTILL_GAP_M)
    # A stopped lead needs a distance-based approach profile: the ordinary
    # time-gap spring otherwise crawls through the last ten metres.
    # Taper linearly near standstill, where a square-root profile alone
    # leaves too little room for the speed controller's response time.
    if lead_speed < 0.5:
        approach_speed = min(math.sqrt(2.0 * ACC_STOP_APPROACH_DECEL * room),
                             room / ACC_STOP_SETTLE_S)
        approach_accel = (approach_speed - ego_speed) / ACC_STOP_RESPONSE_S
        # Blend continuously back into ordinary following as the lead moves.
        weight = max(0.0, 1.0 - max(0.0, lead_speed) / 0.5)
        a += weight * (approach_accel - a)
    safe_speed = math.sqrt(max(0.0, lead_speed * lead_speed + 2.0 * 2.5 * room))
    a = min(a, (safe_speed - ego_speed) / 0.5)
    return max(ACCEL_MIN, min(ACCEL_MAX, a))


# Object kinds that are a QUEUE, not an obstacle. A cone is something to
# steer around; falling in behind one and keeping a time gap means waiting
# forever, because it is never going to move.
ACC_FOLLOWABLE_KINDS = ("vehicle",)


# Slow for a vehicle whose path will cross ours, whatever lane it is in.
#
# Vehicle #8 pulled out of a side road on 418 and we drove into it at 39 km/h
# without ever touching the brake. Every existing test asks the same question
# in a different way -- is it in our lane? -- and the answer was no until it
# was two metres in front of us. A first attempt at predicting a merge did
# not catch it either, because it asked whether the car would be in our LANE
# when we arrived; at that moment it was still seven metres to the side. It
# was not merging into our lane. It was crossing it.
#
# The question that covers merging, crossing and cutting in at once is
# simply: walk both of us forward and see whether we end up in the same place
# at the same time. That is one test instead of three, and it does not care
# which lane anybody is in.
#
# Both are walked at constant velocity, which is wrong in detail -- #8 was
# accelerating -- but the error shrinks as the conflict approaches, and the
# check runs every tick.
CONFLICT_HORIZON_S = 5.0
CONFLICT_STEP_S = 0.25
# Room to be wrong about either footprint. The footprints themselves are
# measured now, so this is a margin and not a stand-in for a car.
#
# It used to be CONFLICT_RADIUS_M = 2.6, compared centre to centre, and that
# is what let #8 hit us a second time. The point the prediction walks along
# the path is the REAR AXLE; the car reaches 3.808 m further forward. #8
# crossed our centreline 3.75 m ahead of the axle -- 6 cm behind the bumper
# -- and 3.75 > 2.6, so the check declared it clear and released the brake
# 0.7 s before contact. Comparing the real bodies removes the whole class of
# error and costs one segment-distance call.
CONFLICT_MARGIN_M = 0.35
# How long a conflict stays live after the check stops seeing it.
#
# The prediction blinks: one tick where the other car's line just misses ours
# releases the brake, and the target climbs back at TARGET_RISE_MPS2 for as
# long as it is off. #9 lost 0.64 s that way in the middle of its approach.
# Measured over the whole recording, 0.4 s closes every gap in both
# approaches; 0.8 s closes no more and brakes on 0.7% more frames.
CONFLICT_HOLD_S = 0.4


class _ConflictHold:
    """Keeps the last conflict alive for CONFLICT_HOLD_S.

    A held conflict expires after predictions clear, or after the whole
    object passes behind our rear bumper. Its stopping distance shrinks
    with ego travel and never moves forwards while the conflict persists.
    """

    def __init__(self):
        self._held = {}         # id -> [t_seen, reach_m, t_hit_s]
        self._was = None        # where we were on the previous tick

    def update(self, conflict, objects, ego, t_now):
        run = 0.0
        if self._was is not None:
            run = math.hypot(ego.x - self._was[0], ego.y - self._was[1])
        self._was = (ego.x, ego.y)
        for rec in self._held.values():
            rec[1] = max(0.0, rec[1] - run)

        if conflict is not None:
            previous = self._held.get(conflict[1])
            # Do not let a moving prediction push the stop point forwards
            # while the same crossing conflict remains unresolved.
            reach = min(conflict[0], previous[1]) if previous else conflict[0]
            self._held[conflict[1]] = [t_now, reach, conflict[2]]

        ahead = set()
        for o in objects:
            fwd, _lat = _world_to_ego(o["x"] - ego.x, o["y"] - ego.y,
                                      ego.heading)
            relative = o.get("hdg", 0.0) - ego.heading
            extent = (abs(math.cos(relative))*o.get("length", 4.5)
                      + abs(math.sin(relative))*o.get("width", 2.0))/2.0
            if fwd + extent > -EGO_REAR_OVERHANG_M - CONFLICT_MARGIN_M:
                ahead.add(o.get("id"))

        best = None
        for oid in list(self._held):
            rec = self._held[oid]
            if t_now - rec[0] > CONFLICT_HOLD_S or oid not in ahead:
                del self._held[oid]
                continue
            if best is None or rec[1] < best[0]:
                best = (rec[1], oid, rec[2])
        return best
# Below this an object is parked, and parked things are the local path's
# business, not this one's.
CONFLICT_MIN_SPEED_MPS = 1.0
# Predicting the other car at constant velocity left 10 cm of margin.
#
# #8 pulled out of the side road at a steady +4 m/s^2 for twelve consecutive
# frames -- an ordinary standing start, and an easy thing to measure. Taking
# it into account moves the first sighting from 12.5 m of road before the
# conflict to 30 m, against the 18 m the stop needs. Ignoring it leaves
# 12.5 m against 12.4 m, which is not a margin.
#
# Only acceleration counts. A car that is slowing may change its mind, and
# assuming it will stop for us is the optimistic error, not the safe one.
CONFLICT_ACCEL_CAP_MPS2 = 5.0
# How long a speed history to keep per object. Long enough to average out the
# wire's jitter, short enough to react to a car that has just set off.
CONFLICT_HISTORY_S = 0.8


class _ObjectMotion:
    """Speed history per object id, for estimating acceleration.

    Kept on the controller rather than recomputed, because a single frame
    cannot tell a car accelerating away from one standing still.
    """

    def __init__(self):
        self._h = {}

    def update(self, objects, t_now):
        alive = set()
        for o in objects:
            oid = o.get("id")
            if oid is None:
                continue
            alive.add(oid)
            hist = self._h.setdefault(oid, [])
            if hist and (t_now <= hist[-1][0] or t_now - hist[-1][0] > 0.5):
                hist.clear()
            hist.append((t_now, o.get("speed", 0.0), o.get("hdg", 0.0)))
            while len(hist) > 1 and t_now - hist[0][0] > CONFLICT_HISTORY_S:
                hist.pop(0)
        for oid in [k for k in self._h if k not in alive]:
            del self._h[oid]

    def accel(self, oid) -> float:
        hist = self._h.get(oid)
        if not hist or len(hist) < 3:
            return 0.0
        (t0, v0, _), (t1, v1, _) = hist[0], hist[-1]
        dt = t1 - t0
        if dt < 0.15:
            return 0.0
        a = (v1 - v0) / dt
        if a <= 0.0:
            return 0.0          # slowing: do not count on it
        return min(a, CONFLICT_ACCEL_CAP_MPS2)


    def yaw_rate(self, oid) -> float:
        """Observed turn only; ignore heading jitter and discontinuous tracks."""
        hist = self._h.get(oid, [])
        if len(hist) < 3 or hist[-1][0] - hist[0][0] < 0.15:
            return 0.0
        if min(h[1] for h in hist) < CONFLICT_MIN_SPEED_MPS:
            return 0.0
        changes = [math.atan2(math.sin(b[2]-a[2]), math.cos(b[2]-a[2]))
                   for a, b in zip(hist, hist[1:])]
        if any(abs(d) > 0.3 for d in changes):
            return 0.0
        delta = sum(changes)
        rate = delta / (hist[-1][0] - hist[0][0])
        if abs(delta) < math.radians(2) or abs(rate) < 0.05:
            return 0.0
        return max(-0.8, min(0.8, rate))


def _seg_seg_dist(p0, p1, q0, q1) -> float:
    """Closest distance between two line segments."""
    ux, uy = p1[0] - p0[0], p1[1] - p0[1]
    vx, vy = q1[0] - q0[0], q1[1] - q0[1]
    wx, wy = p0[0] - q0[0], p0[1] - q0[1]
    a = ux * ux + uy * uy
    b = ux * vx + uy * vy
    c = vx * vx + vy * vy
    d = ux * wx + uy * wy
    e = vx * wx + vy * wy
    den = a * c - b * b
    if den < 1e-9:                      # parallel, or one of them is a point
        sc = 0.0
        tc = (e / c) if c > 1e-9 else 0.0
    else:
        sc = (b * e - c * d) / den
        tc = (a * e - b * d) / den
    sc = min(1.0, max(0.0, sc))
    tc = min(1.0, max(0.0, tc))
    return math.hypot((p0[0] + sc * ux) - (q0[0] + tc * vx),
                      (p0[1] + sc * uy) - (q0[1] + tc * vy))


def _spine(x: float, y: float, hdg: float, back: float, front: float):
    """A car as a segment: the straight part of its capsule."""
    c, s = math.cos(hdg), math.sin(hdg)
    return (x + back * c, y + back * s), (x + front * c, y + front * s)


def crossing_conflict(frame: Frame, objects: List[dict], speed_mps: float,
                       path: Optional[Sequence] = None, idx0: int = 0,
                       motion: Optional["_ObjectMotion"] = None,
                       skip_id=None, held_ids=()):
    """Distance at which to be stopped for a vehicle crossing our path.

    None when nothing conflicts. Otherwise how far ahead the conflict is,
    which the caller brakes against the same way it brakes for anything else.

    Both cars are walked forward and compared as bodies, not as points, and
    the other car is allowed to be anywhere between its current speed and the
    speed its measured acceleration implies. Those two guesses fail in
    opposite directions -- the steady one is late to notice a car pulling out,
    the accelerating one is too sure that car will be gone by the time we
    arrive -- and #8 was hit once by each.
    """
    if not path:
        return None
    stopped = speed_mps < 0.5
    ego = frame.ego
    best = None
    for o in objects:
        if o.get("kind") not in ("vehicle", None):
            continue
        if skip_id is not None and o.get("id") == skip_id:
            # the car we are deliberately passing: the local planner owns it,
            # and braking for it here only abandons the pass halfway
            continue
        if stopped and o.get("id") not in held_ids:
            continue
        v = o.get("speed", 0.0)
        # Retain a previously hazardous car even if it stops beside Ego.
        held = o.get("id") in held_ids
        if v < CONFLICT_MIN_SPEED_MPS and not held:
            continue
        if held:
            ea, eb = _spine(ego.x, ego.y, ego.heading,
                            -EGO_REAR_OVERHANG_M, EGO_FRONT_OVERHANG_M)
            width = o.get("width", 2.0)
            half = max(0.0, (o.get("length", 4.5)-width)/2.0)
            oa, ob = _spine(o["x"], o["y"], o.get("hdg", 0.0), -half, half)
            if _seg_seg_dist(ea, eb, oa, ob) < (EGO_WIDTH_M+width)/2.0+CONFLICT_MARGIN_M:
                best = (0.0, o.get("id"), 0.0)
                continue
        if v < CONFLICT_MIN_SPEED_MPS:
            continue
        fwd, _lat = _world_to_ego(o["x"] - ego.x, o["y"] - ego.y, ego.heading)
        if fwd < (-8.0 if stopped else -3.0) or fwd > ACC_RANGE_M:
            continue
        oh = o.get("hdg", 0.0)
        a_o = motion.accel(o.get("id")) if motion is not None else 0.0
        ch, sh = math.cos(oh), math.sin(oh)
        yaw = motion.yaw_rate(o.get("id")) if motion is not None else 0.0
        turn_states = [(o["x"], o["y"], oh), (o["x"], o["y"], oh)]
        o_wid = o.get("width", 2.0)
        o_half = max(0.0, (o.get("length", 4.5) - o_wid) / 2.0)
        near = (EGO_WIDTH_M + o_wid) / 2.0 + CONFLICT_MARGIN_M
        # between two samples the swept centre lines are all we have, so they
        # need the body length added back as slack
        swept = near + EGO_FRONT_OVERHANG_M / 2.0

        prev_e = (path[idx0][0], path[idx0][1])
        prev_o = [(o["x"], o["y"])]
        t = CONFLICT_STEP_S
        while t <= CONFLICT_HORIZON_S:
            # where we will be: along our own path, not along our nose
            run = 0.0 if stopped else speed_mps * t
            j, acc = idx0, 0.0
            while j + 1 < len(path) and acc < run:
                acc += math.hypot(path[j + 1][0] - path[j][0],
                                  path[j + 1][1] - path[j][1])
                j += 1
            ex, ey = path[j][0], path[j][1]
            eh = path[j][2] if len(path[j]) > 2 else ego.heading
            if stopped:
                ex, ey, eh = ego.x, ego.y, ego.heading
            # the path point is the rear axle, and the body is not centred on it
            e_a, e_b = _spine(ex, ey, eh,
                              -EGO_REAR_OVERHANG_M, EGO_FRONT_OVERHANG_M)

            runs = [v * t + 0.5 * a_o * t * t]
            if a_o > 0.0:
                runs.append(v * t)
            here = [(o["x"] + d * ch, o["y"] + d * sh) for d in runs]

            headings = [oh] * len(here)
            # Add curved hypotheses for the first 3 s; keep original straight
            # hypotheses unchanged. Limit accumulated turn to avoid full loops.
            if yaw and t <= 3.0:
                for k, a_pred in enumerate((a_o, 0.0)):
                    px, py, ph = turn_states[k]
                    turn = max(-math.pi/2, min(math.pi/2, yaw*t))
                    nh = oh + turn
                    mid = (ph + nh) / 2.0
                    ds = (v + a_pred*(t-CONFLICT_STEP_S/2)) * CONFLICT_STEP_S
                    turn_states[k] = (px+ds*math.cos(mid), py+ds*math.sin(mid), nh)
                    here.append(turn_states[k][:2])
                    headings.append(nh)
            hit = False
            for k, (ox, oy) in enumerate(here):
                o_a, o_b = _spine(ox, oy, headings[k], -o_half, o_half)
                if _seg_seg_dist(e_a, e_b, o_a, o_b) < near:
                    hit = True
                    break
                was = prev_o[k] if k < len(prev_o) else prev_o[0]
                if _seg_seg_dist(prev_e, (ex, ey), was, (ox, oy)) < swept:
                    hit = True
                    break
            if hit:
                # stop short of where it will be, not of where it is
                # Reserve reaction distance and room before the crossing
                # envelope, rather than stopping on its leading edge.
                reach = max(0.0, run - EGO_FRONT_OVERHANG_M
                            - LOCAL_STOP_BUFFER_M - 2.0 - 0.5*speed_mps)
                if best is None or reach < best[0]:
                    best = (reach, o.get("id"), round(t, 2))
                break
            prev_e = (ex, ey)
            prev_o = here
            t += CONFLICT_STEP_S
    return best


def find_lead_vehicle(frame: Frame, objects: List[dict],
                       lane_bounds: Optional[Tuple[float, float]] = None,
                       path_pose: Optional[Tuple[float, float, float]] = None,
                       path_points: Optional[Sequence[Tuple[float, float, float]]] = None,
                       speed_mps: float = 0.0
                       ) -> Optional[dict]:
    """Nearest in-lane VEHICLE ahead, as {"gap", "speed"}.

    gap is bumper-to-bumper, not centre-to-centre: the wire gives object
    centres, so the ego's front overhang and the lead's half length both
    have to come off or the car follows 6 m closer than it thinks.

    Kind matters. This used to accept any object, and a row of cones at the
    start line put a "stopped lead 0.38 m ahead" in front of the car: ACC
    held the brake against something that would never move, and the car sat
    there indefinitely. Cones belong to the local path, which steers around
    them and brakes only when it genuinely cannot get past.

    An unknown kind still counts. The kind is a size heuristic, not a wire
    field, and refusing to follow anything unclassified would disable
    following altogether the moment that heuristic changed."""
    ego = frame.ego
    best = None
    path_segments = []
    path_run = 0.0
    if path_points is not None:
        for a, b in zip(path_points, path_points[1:]):
            dx, dy = b[0]-a[0], b[1]-a[1]
            length = math.hypot(dx, dy)
            if length > 1e-4:
                path_segments.append((a[0], a[1], dx, dy, length, path_run))
                path_run += length
    for o in objects:
        kind = o.get("kind")
        if kind is not None and kind not in ACC_FOLLOWABLE_KINDS:
            continue
        fwd, left = _world_to_ego(o["x"] - ego.x, o["y"] - ego.y, ego.heading)
        if fwd <= 0.0 or fwd > ACC_RANGE_M:
            continue
        # Is it in OUR LANE, or merely near us?
        #
        # The fixed 1.8 m corridor plus the object's half width comes to
        # 2.80 m for an ordinary car. Road 2192's lanes are 3.17 m wide, so
        # the next lane's centre sits at 2.87 m -- seven centimetres outside
        # the gate. A car parked in that lane, a little over toward us, reads
        # as a vehicle to follow, and the car braked to 0.9 km/h behind
        # something it had a metre of clear road beside.
        #
        # The map knows where the lane is. Use it, and keep the fixed
        # corridor only for the stretches where it does not.
        if path_segments:
            # During an avoidance/return, use the path Ego will actually
            # follow. Testing against the distant global lane makes ACC stop
            # for a parked car that the local path already goes around.
            nearest = None
            for ax, ay, dx, dy, length, run in path_segments:
                u = max(0.0, min(1.0, ((o["x"]-ax)*dx+(o["y"]-ay)*dy)/(length*length)))
                qx, qy = ax+u*dx, ay+u*dy
                d = math.hypot(o["x"]-qx, o["y"]-qy)
                along = run+u*length
                if nearest is None or d < nearest[0]:
                    nearest = (d, along)
            half_o = o.get("width", 2.0) / 2.0
            # Collision avoidance owns the safety margin. ACC follows only
            # a vehicle occupying the swept lane around the chosen centreline.
            if nearest is None or nearest[0] > EGO_WIDTH_M/2.0+0.25+half_o:
                continue
            fwd = nearest[1]
        elif lane_bounds is not None and path_pose is not None:
            px, py, ph = path_pose
            pnx, pny = -math.sin(ph), math.cos(ph)
            t = (o["x"] - px) * pnx + (o["y"] - py) * pny
            half_o = o.get("width", 2.0) / 2.0
            lo, hi = lane_bounds[1] - half_o, lane_bounds[0] + half_o
            if not (lo <= t <= hi):
                # Not in our lane yet. Will it be, by the time we get there?
                #
                # Vehicle #8 sat still 10 m to the left of road 418 for
                # twenty seconds, then pulled out. It closed from 9.9 m to
                # 4.1 m of lateral separation while we accelerated from 35 to
                # 43 km/h, and nothing looked at it once: the lead test asks
                # only whether something is in our lane NOW, and it was not
                # until the moment it was 2 m in front of us. We hit it.
                #
                # vru_override has done the right thing for people since the
                # start -- extrapolate to where they will be when we arrive,
                # and yield if that conflicts. A car merging in is the same
                # question with a bigger object, so ask it the same way.
                #
                # Only a predicted position INSIDE our lane counts. Reacting
                # to anything merely approaching would brake for every car
                # overtaking us in the next lane, which is the trap the fixed
                # 1.8 m corridor fell into from the other side.
                v_o = o.get("speed", 0.0)
                if v_o < CUTIN_MIN_SPEED_MPS:
                    continue
                t_ego = _time_to_cover(max(0.0, fwd), speed_mps)
                if t_ego <= 0.0 or t_ego > CUTIN_HORIZON_S:
                    continue
                oh = o.get("hdg", 0.0)
                dt_lat = (math.cos(oh) * pnx + math.sin(oh) * pny) * v_o * t_ego
                t_then = t + dt_lat
                if not (lo <= t_then <= hi):
                    continue
                if abs(t_then - t) < CUTIN_MIN_CLOSING_M:
                    continue        # drifting, not merging
        elif abs(left) > ACC_LANE_HALF_WIDTH_M + o.get("width", 2.0) / 2.0:
            continue
        gap = fwd - EGO_FRONT_OVERHANG_M - o.get("length", 4.5) / 2.0
        if gap < -ACC_SIDLE_PAST_M:
            continue
        if best is None or gap < best["gap"]:
            best = {"gap": max(0.0, gap), "speed": max(0.0, o.get("speed", 0.0)),
                    "id": o.get("id")}
    return best


# ---------------------------------------------------------------- overtake
# A lead is "not moving" below this. Not zero: a creeping queue is traffic
# to follow, not an obstruction to pass.
OVERTAKE_LEAD_SPEED_MPS = 0.5
# ...and it has to have been stopped this long. Without the hold, a car
# waiting at a red light or momentarily yielding gets overtaken, which is
# both wrong and dangerous. The user-selected five-second hold alone in
# traffic flow is not a reliable classifier; eligibility is gated below.
OVERTAKE_HOLD_S = 5.0
VRU_OVERTAKE_HOLD_S = 2.0
# Only pass something genuinely in the way: beyond this it is just a car
# further up the road that we have not caught yet.
OVERTAKE_MAX_GAP_M = 25.0
# We must be stopped or crawling behind it ourselves. If we are still
# rolling at speed the gap is closing and ACC has not finished its job.
OVERTAKE_EGO_SPEED_MPS = 3.0 / 3.6
OVERTAKE_EXEC_GAP_M = 12.0
VRU_PASS_STOP_GAP_M = 8.0  # requested bumper-to-obstacle stopping gap
VRU_PASS_EXEC_GAP_M = 10.0
# Speed cap while alongside. Passing at the posted limit leaves no room to
# abort back into lane if the stopped car pulls away.
OVERTAKE_SPEED_MPS = 30.0 / 3.6
VRU_PASS_SPEED_MPS = 3.0  # 10.8 km/h
# Lateral room the nudge may use while passing. A lane is ~3 m, so this is
# enough to put the car properly into the next one rather than straddling
# the line beside the vehicle being passed.
OVERTAKE_NUDGE_M = 3.4
# How much path length a lane change is eased over. Long enough to be a
# manoeuvre rather than a swerve; short enough to still clear something a
# couple of car lengths ahead.
LANE_SHIFT_BLEND_M = 18.0
# ...but never longer than the room actually available before the thing being
# passed. A fixed 18 m assumed the obstacle was far away. Measured at road
# 2003 idx 5365 with a stopped car 7.7 m ahead in the next lane: the shift
# was correctly aimed 2.05 m to the right, but 7.7 m into an 18 m blend is
# only 40% of it, so the path passed the car with 0.398 m of clearance
# against the 0.55 m a vehicle requires. The planner called that BLOCKED and
# the car stopped dead on a three-lane road with an empty lane beside it.
#
# The shift has to be FINISHED by the time the car is level with what it is
# passing, so the blend is capped by the distance to it.
LANE_SHIFT_BLEND_MIN_M = 5.0
# and a lane change is never squeezed into less time than this, so the cap
# above cannot turn into a swerve at speed
LANE_SHIFT_BLEND_S = 0.9
# How far to the side an object still counts as "in the way" for the purpose
# of shortening the blend. Roughly our own corridor, not the whole scene.
LANE_SHIFT_RELEVANT_LAT_M = 2.2
# Authorise a pass on the BLOCKAGE, not only on a detected lead.
#
# find_lead_vehicle measures bumper to bumper, so once the car is alongside
# or overlapping something the gap goes negative and the object is
# classified as already passed. Everything that could resolve the situation
# switches off at once: no lead means no ACC and no overtake, while the
# local path stays blocked and the brake stays down. Recorded live at road
# 2482 -- a stopped vehicle 2.89 m ahead and 2.02 m to the side, worst
# clearance -2.05 m, full lock, full brake, going nowhere.
#
# So being stopped and blocked for this long is itself grounds to pass,
# given a lane to pass into.
STUCK_BLOCKED_S = 3.0
STUCK_SPEED_MPS = 0.5
# A moving vehicle is worth passing only if it is meaningfully slower than
# we are entitled to go. Below this difference, following it is the right
# answer and passing is just churn.
OVERTAKE_SPEED_ADVANTAGE_MPS = 15.0 / 3.6
# Range in which a moving vehicle counts as "in the way" rather than "up
# ahead somewhere".
OVERTAKE_DYNAMIC_GAP_M = 45.0
# Extra length past the ego's rear bumper before a pass counts as finished.
# Coming back across the moment the bumpers are level is still cutting in.
OVERTAKE_CLEAR_BEHIND_M = 5.0
# Once committed, an overtake is held until the vehicle it was aimed at is
# behind us -- or this long, whichever comes first, so a mistaken commit
# cannot last forever.
OVERTAKE_MAX_S = 20.0
# ...and it is abandoned early if the lane count drops to one, because the
# room it was relying on has gone.


# ---------------------------------------------------------------- VRU
# A pedestrian is narrow AND roughly person-height AND, if stationary,
# indistinguishable from scenery -- all three tests are needed.
#
# Width alone was the original test and it classified traffic cones as
# pedestrians (a cone is ~0.4 m wide), which stopped the car dead in a
# coned-off lane. Adding a height FLOOR fixed cones and then admitted a
# 6.4 m lamp post, which is also narrow. Hence the ceiling.
VRU_MAX_WIDTH_M = 1.0
VRU_MIN_HEIGHT_M = 1.0
VRU_MAX_HEIGHT_M = 2.5
# Below this an object is not walking anywhere and does not need to be
# predicted across the path; static scenery is the local planner's job.
VRU_MIN_MOVING_MPS = 0.3
# Look wider than the ego's own track. A group crossing together is only
# partly inside the lane at any instant, and reacting solely to the one
# person currently in front produced the dithering the user described --
# creep, brake, creep -- and then a drive-through once that individual
# stepped clear while the rest of the group was still in the road.
VRU_CORRIDOR_EXTRA_M = 1.6
# Release hysteresis: give up the yield only once they are clearly out,
# so one noisy sample cannot restart the car into the group.
VRU_RELEASE_EXTRA_M = 1.0
# Required clear margin. If the ego cannot reach the crossing point at
# least this long before the pedestrian does, yield.
VRU_CLEAR_MARGIN_S = 1.2
VRU_RANGE_M = 60.0
# Competition rule 10 makes this a MAJOR violation (-6): "보행자 검출 후
# 무정차 통과 시, 또는 보행자가 횡단을 마칠 때까지 정차하지 않을 시".
#
# Two separate requirements, and the second is the strict one. Clearing our
# own lane is not finishing a crossing -- a pedestrian who has stepped into
# the next lane is still crossing, and moving off then is scored the same as
# not stopping at all. So once someone is being yielded to, the yield holds
# until they are off the PAVED ROAD entirely (see
# route_loader._road_edges_per_point), plus this much beyond its edge.
VRU_CROSSING_CLEAR_M = 1.0
# ...and for a little longer after that, because a pedestrian who has just
# stepped off the kerb edge is still within a stride of it.
VRU_CROSSING_HOLD_S = 0.7
# Hysteresis on the release, beyond the corridor the yield was acquired for.
# Without it a pedestrian hovering at the corridor edge would be dropped and
# re-acquired every tick, and the target speed would saw up and down with it.
VRU_LANE_CLEAR_M = 0.8
# No timeout releases an occupied pedestrian corridor.
# Rule 10 geometry. A crossing counts as ours when it is ahead within the
# first of these and roughly in front, not off to the side at a junction we
# are not entering.
CROSSWALK_RANGE_M = 45.0
CROSSWALK_BEHIND_M = 4.0
CROSSWALK_LATERAL_M = 8.0
# How far outside the paint someone still counts as on the crossing -- a
# pedestrian stepping off the kerb has not reached the paint yet, and the
# rule is about letting them finish, not about where their feet are.
CROSSWALK_MARGIN_M = 1.5
# and where the car waits: short of the crossing, not on it
CROSSWALK_STOP_GAP_M = 1.5


def _time_to_cover(dist_m: float, speed_mps: float, accel: float = ACCEL_MAX) -> float:
    """When the ego, at `speed_mps` and free to accelerate, reaches dist_m.

    Constant-speed arrival time (d/v) is wrong at low speed -- from 1 m/s
    it says 40 s to cover 40 m, so any pedestrian looks safely gone and the
    car pulls out in front of them."""
    if dist_m <= 0.0:
        return 0.0
    if accel <= 1e-6:
        return dist_m / max(speed_mps, 1e-3)
    disc = speed_mps * speed_mps + 2.0 * accel * dist_m
    return (math.sqrt(max(0.0, disc)) - speed_mps) / accel


def is_vru(o: dict) -> bool:
    h = o.get("height")
    if h is None:
        return False
    return (o.get("width", 9.9) <= VRU_MAX_WIDTH_M
            and VRU_MIN_HEIGHT_M <= h <= VRU_MAX_HEIGHT_M
            and o.get("speed", 0.0) >= VRU_MIN_MOVING_MPS)


def is_vru_shape(o: dict) -> bool:
    """Person-shaped, whether or not they are moving.

    is_vru() also requires movement, because a stationary narrow object
    beside the road is usually a post and reacting to every one of them
    would stop the car constantly. That test is wrong on a crossing: rule 10
    holds the car until the pedestrian has finished crossing, and someone who
    stops halfway -- or is still standing on the kerb about to step out --
    reads as speed 0 and vanishes from consideration exactly when they matter
    most. On a crossing, shape alone is enough.
    """
    if o.get("kind") in ("cone_or_prop", "vehicle"):
        return False
    h = o.get("height", 0.0)
    return (o.get("width", 9.9) <= VRU_MAX_WIDTH_M
            and VRU_MIN_HEIGHT_M <= h <= VRU_MAX_HEIGHT_M)


def on_crosswalk(o: dict, cw: dict, margin: float = 0.0) -> bool:
    """Is the object within this crossing's painted rectangle (plus margin)?"""
    dx, dy = o["x"] - cw["x"], o["y"] - cw["y"]
    c, sn = math.cos(cw["hdg"]), math.sin(cw["hdg"])
    along = dx * c + dy * sn
    across = -dx * sn + dy * c
    relative = o.get("hdg", o.get("heading", 0.0)) - cw["hdg"]
    half_l = o.get("length", 0.0) / 2.0
    half_w = o.get("width", 0.0) / 2.0
    extent_l = abs(math.cos(relative)) * half_l + abs(math.sin(relative)) * half_w
    extent_w = abs(math.sin(relative)) * half_l + abs(math.cos(relative)) * half_w
    return (abs(along) <= cw["length"] / 2.0 + margin + extent_l
            and abs(across) <= cw["width"] / 2.0 + margin + extent_w)


# Approaching people standing by the road, arrive at a speed that can stop.
#
# Three of them stood at the kerb on road 2814, visible from 43 m. is_vru()
# ignores anyone below 0.3 m/s, so the car held 58 km/h past all three; one
# stepped off at 23 m and the yield finally engaged. Stopping from 58 km/h in
# 23 m needs 5.6 m/s^2. It hit them.
#
# From 43 m the same stop needs 3 m/s^2 -- entirely ordinary. Nothing about
# the situation was impossible; the car simply arrived too fast to have a
# choice. So this does not stop for anyone, and does not decide whether they
# intend to cross. It caps the approach speed at what could still be stopped
# from, which is what a driver does passing a group at a kerb, and leaves the
# actual yielding to vru_override once someone moves.
VRU_CAUTION_RANGE_M = 55.0
# How far outside the driving surface still counts as "at the kerb". Beyond
# this they are on a footway going about their business.
VRU_CAUTION_OFFSET_M = 2.5
# Gentle: this sets the approach, it is not the braking itself.
VRU_CAUTION_DECEL_MPS2 = 2.5
# ...and never below this, or a knot of people beside a long straight would
# reduce the lap to a walk.
VRU_CAUTION_MIN_MPS = 5.6


def vru_caution_speed(frame, objects, road_edges=(12.0, -12.0),
                       path_pose=None) -> Optional[float]:
    """Speed cap owed to person-shaped objects beside the road ahead."""
    ego = frame.ego
    edge_l, edge_r = road_edges
    cap = None
    for o in objects:
        if not is_vru_shape(o):
            continue
        fwd, left = _world_to_ego(o["x"] - ego.x, o["y"] - ego.y, ego.heading)
        if fwd <= 0.0 or fwd > VRU_CAUTION_RANGE_M:
            continue
        t = left
        if path_pose is not None:
            px, py, ph = path_pose
            pnx, pny = -math.sin(ph), math.cos(ph)
            t = (o["x"] - px) * pnx + (o["y"] - py) * pny
        # on the road, or close enough to step onto it
        if not (edge_r - VRU_CAUTION_OFFSET_M < t < edge_l + VRU_CAUTION_OFFSET_M):
            continue
        room = max(0.0, fwd - EGO_FRONT_OVERHANG_M - LOCAL_STOP_BUFFER_M)
        v = math.sqrt(2.0 * VRU_CAUTION_DECEL_MPS2 * room)
        v = max(VRU_CAUTION_MIN_MPS, v)
        # A moving VRU close alongside can turn across us abruptly. The
        # ordinary 20 km/h floor is too high with only a few metres left.
        # Solve room = reaction*v + v^2/(2*decel); static pass targets retain
        # the old behaviour. This caution alone never requests a full stop.
        if abs(o.get("speed", 0.0)) > 0.3 and abs(left) <= 5.0 and fwd <= 25.0:
            relative = o.get("hdg", 0.0)-ego.heading
            extent = (abs(math.cos(relative))*o.get("length", 0.6)
                      + abs(math.sin(relative))*o.get("width", 0.7))/2.0
            usable = max(0.0, fwd-EGO_FRONT_OVERHANG_M-extent-1.0)
            decel, reaction = VRU_CAUTION_DECEL_MPS2, 0.8
            moving_cap = math.sqrt((decel*reaction)**2+2*decel*usable)-decel*reaction
            v = min(v, max(1.0, moving_cap))
        cap = v if cap is None else min(cap, v)
    return cap


def vru_override(frame: Frame, objects: List[dict], ego_speed: float,
                  yielding_ids: set,
                  road_edges: Tuple[float, float] = (12.0, -12.0),
                  cleared_at: Optional[dict] = None,
                  crosswalks: Optional[Sequence[dict]] = None,
                  path_pose: Optional[Tuple[float, float, float]] = None,
                  lane_bounds: Optional[Tuple[float, float]] = None,
                  reserve_pass_space: bool = False,
                  stop_line_distance: Optional[float] = None,
                  grade: float = 0.0,
                  path_points: Optional[Sequence] = None,
                  crossing_exempt_ids: Optional[set] = None,
                  clearance_path: Optional[Sequence] = None,
                  stationary_release_ids: Optional[set] = None
                  ) -> Tuple[Optional[float], set, Optional[float]]:
    """Yield for the whole crossing; elsewhere use our lane occupancy."""
    ego = frame.ego
    crossing_exempt_ids = crossing_exempt_ids or set()
    stationary_release_ids = stationary_release_ids or set()
    still, brake_dist = set(), None
    if cleared_at is None:
        cleared_at = {}
    edge_l, edge_r = road_edges
    lane_l, lane_r = (lane_bounds if lane_bounds is not None
                      else (ACC_LANE_HALF_WIDTH_M, -ACC_LANE_HALF_WIDTH_M))

    def lane_conflict(o):
        # Use the same path frame as the map's lane boundaries. Include
        # the pedestrian footprint, not just its centre point.
        px, py, ph = path_pose or (ego.x, ego.y, ego.heading)
        dx, dy = o["x"] - px, o["y"] - py
        lateral = -dx * math.sin(ph) + dy * math.cos(ph)
        relative_heading = o.get("hdg", 0.0) - ph
        radius = (abs(math.sin(relative_heading)) * o.get("length", 0.6)
                  + abs(math.cos(relative_heading)) * o.get("width", 0.7)) / 2.0
        radius += 0.2
        forward, _ = _world_to_ego(o["x"] - ego.x, o["y"] - ego.y, ego.heading)
        horizon = _time_to_cover(max(0.0, forward), ego_speed) + VRU_CLEAR_MARGIN_S
        predicted = lateral + o.get("speed", 0.0) * math.sin(relative_heading) * horizon
        return (min(lateral, predicted) - radius <= lane_l
                and max(lateral, predicted) + radius >= lane_r)


    def yield_stop_distance(o, forward):
        gap = 2.0
        if (reserve_pass_space and abs(o.get("speed", 0.0)) <= 0.05
                and not any(on_crosswalk(o, cw, CROSSWALK_MARGIN_M)
                            for cw in (crosswalks or ()))):
            # Reserve longitudinal space before reaching the obstruction;
            # enabling a pass after stopping at the old 2 m gap is too late.
            relative_heading = o.get("hdg", 0.0) - ego.heading
            extent = (abs(math.cos(relative_heading)) * o.get("length", 0.6)
                      + abs(math.sin(relative_heading)) * o.get("width", 0.7)) / 2.0
            gap = VRU_PASS_STOP_GAP_M + extent
        return max(0.0, forward - EGO_FRONT_OVERHANG_M - gap)

    crossing_hold = False
    # Only crossings intersected by the upcoming path apply. Test segments,
    # since sparse path points may straddle the painted rectangle.
    def path_crosses(cw):
        if path_points is None:
            return True
        c, s = math.cos(cw["hdg"]), math.sin(cw["hdg"])
        coords = [((p[0]-cw["x"])*c + (p[1]-cw["y"])*s,
                   -(p[0]-cw["x"])*s + (p[1]-cw["y"])*c)
                  for p in path_points]
        for a, b in zip(coords, coords[1:]):
            lo, hi = 0.0, 1.0
            for axis, radius in ((0, cw["length"]/2.0), (1, cw["width"]/2.0)):
                delta = b[axis] - a[axis]
                if abs(delta) < 1e-9:
                    if abs(a[axis]) > radius:
                        hi = -1.0
                        break
                else:
                    t0, t1 = sorted(((-radius-a[axis])/delta, (radius-a[axis])/delta))
                    lo, hi = max(lo, t0), min(hi, t1)
            if lo <= hi:
                return True
        return False

    ahead = []
    for cw in (crosswalks or ()):
        cfwd, cleft = _world_to_ego(cw["x"] - ego.x, cw["y"] - ego.y, ego.heading)
        if (-CROSSWALK_BEHIND_M < cfwd < CROSSWALK_RANGE_M
                and abs(cleft) < CROSSWALK_LATERAL_M and path_crosses(cw)):
            ahead.append((cfwd, cw))
    for (cfwd, cw) in ahead:
        occupied = False
        for o in objects:
            if not is_vru_shape(o):
                continue
            if o.get("id") in crossing_exempt_ids:
                continue
            if not on_crosswalk(o, cw, CROSSWALK_MARGIN_M):
                continue
            occupied = True
            oid = o.get("id")
            if oid is not None:
                still.add(oid)
                cleared_at.pop(oid, None)
                # rule 10's "wait until they are off it" applies to a
                # crossing, so remember that this is one
                cleared_at[("cw", oid)] = True
        key = ("crossing_clear", cw["x"], cw["y"])
        if occupied:
            cleared_at[key] = frame.t_recv
        last_occupied = cleared_at.get(key)
        if occupied or (last_occupied is not None
                        and frame.t_recv-last_occupied < VRU_CROSSING_HOLD_S):
            crossing_hold = True
            relative = cw["hdg"] - ego.heading
            extent = (abs(math.cos(relative))*cw["length"]
                      + abs(math.sin(relative))*cw["width"])/2.0
            stop_at = max(0.0, cfwd - extent
                          - EGO_FRONT_OVERHANG_M - CROSSWALK_STOP_GAP_M)
            if (stop_line_distance is not None
                    and 0.0 < stop_line_distance <= cfwd):
                stop_at = min(stop_at, max(0.0, stop_line_distance-TL_STOP_AT_M))
            brake_dist = stop_at if brake_dist is None else min(brake_dist, stop_at)
        elif last_occupied is not None:
            cleared_at.pop(key, None)

    for o in objects:
        if not is_vru_shape(o):
            continue
        fwd, left = _world_to_ego(o["x"] - ego.x, o["y"] - ego.y, ego.heading)
        if (o.get("id") in (crossing_exempt_ids | stationary_release_ids) and clearance_path
                and len(clearance_path) >= 2):
            end_forward, _ = _world_to_ego(clearance_path[-1][0]-ego.x,
                                          clearance_path[-1][1]-ego.y, ego.heading)
            if (end_forward >= fwd + max(o.get("length", 0.0), o.get("width", 0.0))/2.0
                    and stationary_vru_path_clear(clearance_path, o)):
                continue
        if fwd < -2.0 or fwd > VRU_RANGE_M:
            continue

        # Standing still is not the same as not being there.
        #
        # The movement requirement exists so the car does not stop for every
        # post and sign beside the road, and beside the road it is right. In
        # the carriageway it is not: pedestrian #101 stood motionless in our
        # own lane on road 429, failed is_vru() on speed alone, was never
        # considered, and the car went past at 48.5 km/h with 3 cm to spare.
        #
        # So the requirement now applies only outside the carriageway. Being
        # inside it is measured against the PATH, not the car -- in the ego
        # frame the same person crosses in and out of "our lane" as the car
        # yaws, which is how #101 read as roadside while standing in the road.
        if (o.get("speed", 0.0) < VRU_MIN_MOVING_MPS
                and o.get("id") not in yielding_ids):
            if path_pose is not None:
                px, py, ph = path_pose
                pnx, pny = -math.sin(ph), math.cos(ph)
                t = (o["x"] - px) * pnx + (o["y"] - py) * pny
            else:
                t = left
            if not (edge_r < t < edge_l):
                continue
        oid = o.get("id")

        # Use the same lane occupancy/prediction for acquisition and release;
        # otherwise an adjacent pedestrian is reacquired after every release.
        if oid in yielding_ids:
            clear = not lane_conflict(o)
            road_wait = cleared_at.get(("road_crossing", oid))
            if road_wait is not None and oid not in stationary_release_ids:
                # Freeze the crossing frame at acquisition: changing ego yaw
                # or nearest route point must not move the release boundary.
                px, py, ph, road_left, road_right = road_wait
                lateral = -(o["x"]-px)*math.sin(ph)+(o["y"]-py)*math.cos(ph)
                relative = o.get("hdg", 0.0)-ph
                extent = (abs(math.sin(relative))*o.get("length", 0.6)
                          + abs(math.cos(relative))*o.get("width", 0.7))/2.0
                clear = (lateral-extent >= road_left or lateral+extent <= road_right)
            if not clear:
                # Elapsed waiting time is never evidence that the path is
                # safe. Keep yielding until the geometric clearance and
                # release hysteresis below are satisfied.
                cleared_at.setdefault(("since", oid), frame.t_recv)
                cleared_at.pop(oid, None)
                still.add(oid)
                stop_at = yield_stop_distance(o, fwd)
                brake_dist = stop_at if brake_dist is None else min(brake_dist, stop_at)
                continue
            t0 = cleared_at.setdefault(oid, frame.t_recv)
            if frame.t_recv - t0 < VRU_CROSSING_HOLD_S:
                still.add(oid)
                stop_at = yield_stop_distance(o, fwd)
                brake_dist = stop_at if brake_dist is None else min(brake_dist, stop_at)
            else:
                cleared_at.pop(oid, None)
                cleared_at.pop(("since", oid), None)
                cleared_at.pop(("cw", oid), None)
            continue

        if not lane_conflict(o):
            continue
        if oid is not None:
            still.add(oid)
        stop_at = yield_stop_distance(o, fwd)
        brake_dist = stop_at if brake_dist is None else min(brake_dist, stop_at)
    # Remember a braking decision for each moving pedestrian. A lower ego
    # speed must not turn that same unresolved yield into acceleration.
    # Use the existing lane-clear hysteresis (still), not speed, to release.
    for key in list(cleared_at):
        if (isinstance(key, tuple) and len(key) == 2
                and key[0] in ("moving_brake", "road_crossing") and key[1] not in still):
            cleared_at.pop(key, None)
    moving_stop_dist = None
    for obj in objects:
        oid = obj.get("id")
        if oid not in still:
            continue
        forward, _ = _world_to_ego(obj["x"]-ego.x, obj["y"]-ego.y, ego.heading)
        distance = yield_stop_distance(obj, forward)
        room = max(0.0, distance-ego_speed*LOCAL_REACTION_S)
        key = ("moving_brake", oid)
        if (abs(obj.get("speed", 0.0)) > 0.05
                and (distance <= 0.5 or ego_speed > math.sqrt(2.0*2.5*room))):
            cleared_at[key] = True
            pose = path_pose or (ego.x, ego.y, ego.heading)
            lateral_speed = abs(obj.get("speed", 0.0)*math.sin(obj.get("hdg", 0.0)-pose[2]))
            if (lateral_speed > 0.15
                    and not any(on_crosswalk(obj, cw, CROSSWALK_MARGIN_M)
                                for cw in (crosswalks or ()))):
                cleared_at.setdefault(("road_crossing", oid), (*pose, edge_l, edge_r))
        if cleared_at.get(key):
            moving_stop_dist = (distance if moving_stop_dist is None
                                else min(moving_stop_dist, distance))
    if brake_dist is None:
        return None, still, None
    if brake_dist <= 0.5:
        return ACCEL_MIN, still, brake_dist
    if crossing_hold:
        # Once stopped for a crossing, never creep toward people still on it.
        if ego_speed <= 0.1:
            return ACCEL_MIN, still, brake_dist
        room = max(0.1, brake_dist - ego_speed * LOCAL_REACTION_S)
        return max(ACCEL_MIN, -(ego_speed * ego_speed)/(2.0*room)
                   - gravity_accel(grade)), still, brake_dist
    if moving_stop_dist is not None:
        if ego_speed <= 0.1:
            return ACCEL_MIN, still, brake_dist
        room = max(0.1, moving_stop_dist-ego_speed*LOCAL_REACTION_S)
        decel = max(0.5, ego_speed*ego_speed/(2.0*room))
        return max(ACCEL_MIN, min(0.0, -decel-gravity_accel(grade))), still, brake_dist
    # A distant lane occupant limits approach speed, not launch acceleration.
    # The old -v²/(2d) returned -0.0 at rest and latched every distant yield.
    room = max(0.0, brake_dist - ego_speed * LOCAL_REACTION_S)
    cap = math.sqrt(2.0 * 2.5 * room)
    return base_speed_command(ego_speed, float("inf"), cap, grade), still, brake_dist


# How far ahead the local path is built. Long enough to commit to an
# avoidance and come back, short enough that it is rebuilt from the car's
# actual position every tick rather than tracking a stale plan.
# How far ahead the local path is built.
#
# Raised from 40 m. The local path is what the car actually follows -- the
# global path is a reference it plans against -- so the further ahead it is
# built, the more of an event it can see and the gentler its answer can be.
# At 40 m an avoidance had to start and finish inside about two seconds of
# travel at 60 km/h, which is why its returns were abrupt; at 70 m the same
# manoeuvre is spread over three and a half.
#
# Tried at 70 and put back: a longer window sees obstacles sooner, which also
# means the margin ladder engages earlier and more often, and the smoothness
# it bought is better had from easing the RETURN (see LANE_RETURN_M) than
# from planning further into road the car has not reached.
LOCAL_WINDOW_M = 40.0
# Deceleration used to work out how far back a blockage has to be reacted
# to, plus the reaction time the command itself costs.
LOCAL_BRAKE_MPS2 = 4.0
LOCAL_REACTION_S = 0.4
LOCAL_STOP_BUFFER_M = 1.5


def _overtake_shift(gpc: "GlobalPathController", idx0: int,
                     objects: List[dict], ego) -> Optional[float]:
    """Which neighbouring lane to pass in, and how far across it is.

    None means stay on the path -- because we are not passing, because the
    map offers no lane our way, because the boundary beside us is solid
    (rule 6 scores crossing one), because our own lane turns out to be clear,
    or because no neighbouring lane is. Otherwise the nearest lane that is
    both free and on the far side of the obstruction."""
    if not gpc.overtaking or idx0 >= len(gpc.adjacent):
        return None
    if idx0 < len(gpc.change_ok) and not gpc.change_ok[idx0]:
        return None
    left, right = gpc.adjacent[idx0]
    if left is None and right is None:
        return None

    # An escape lane has to actually be empty.
    #
    # Nothing checked that, and at road 2675 the map offered exactly one
    # neighbouring lane -- the one the bus was parked in. The shift aimed the
    # car at its own obstruction, the local path found the collision it had
    # just been told to drive into, and the car stopped. It stayed stopped for
    # five minutes, with its own lane empty the whole time.
    #
    # So each candidate is measured against the things in front of us, in the
    # PATH frame. The ego frame cannot answer this: by then the car had
    # drifted 1.85 m into the bus's lane and was sitting at an angle, which
    # put the bus 3.00 m to the car's RIGHT when the road says it is 2.97 m
    # to the LEFT.
    px, py, ph = gpc.path[idx0]
    pnx, pny = -math.sin(ph), math.cos(ph)
    spans = []
    for o in objects:
        fwd, _ = _world_to_ego(o["x"] - ego.x, o["y"] - ego.y, ego.heading)
        if not (0.0 < fwd < ACC_RANGE_M):
            continue
        oc, os_ = math.cos(o.get("hdg", ph)), math.sin(o.get("hdg", ph))
        hl, hw = o.get("length", 4.5) / 2.0, o.get("width", 2.0) / 2.0
        lats = []
        for du, dv in ((hl, hw), (hl, -hw), (-hl, hw), (-hl, -hw)):
            cx = o["x"] + du * oc - dv * os_
            cy = o["y"] + du * os_ + dv * oc
            lats.append((cx - px) * pnx + (cy - py) * pny)
        lo, hi = min(lats), max(lats)
        # The VRU safety layer requires extra room around the stationary
        # bicycle/pedestrian being passed.  Apply the same margin while
        # choosing whether a lane shift is necessary; otherwise a thin
        # bicycle can look clear to this selector, return no shift, and then
        # be rejected forever by stationary_vru_path_clear().
        if (o.get("id") == gpc.overtake_lead_id and is_vru_shape(o)):
            lo -= VRU_PASS_CLEARANCE_M
            hi += VRU_PASS_CLEARANCE_M
        if hi < -8.0 or lo > 8.0:
            continue
        spans.append((lo, hi))

    half = EGO_WIDTH_M / 2.0 + LOCAL_MARGIN_TIGHT_M

    def clear_at(offset):
        """Would the body, centred here, miss everything in front?"""
        return all(offset + half <= lo or offset - half >= hi
                   for lo, hi in spans)

    # Staying put beats passing whenever staying put works. The car had
    # wandered out of a lane that was clear; the manoeuvre it needed was to
    # come back to it, and returning None is how this function says that.
    if clear_at(0.0):
        return None
    # Which side is the obstruction on? The same spans answer it, and they
    # are already in the path frame -- which is the point. Measured in the
    # ego frame instead, the car's own posture decided: drifted 1.85 m left
    # and stopped at an angle, it read the bus 3.00 m to its RIGHT when the
    # road says 2.97 m to the LEFT, and aimed the pass straight into it.
    side = -sum((lo + hi) / 2.0 for lo, hi in spans)  # +ve: it is to our right

    # Preference order: the side away from the obstruction, then the other
    # one, and only a candidate that is genuinely clear. If neither is, the
    # answer is None again -- let the local path nudge within the lane and
    # brake if it must, rather than commit to a lane change into a wall.
    order = ([left, right] if side >= 0.0 else [right, left])
    for cand in order:
        if cand is not None and clear_at(cand):
            return cand
    return None


def _avoid_bounds(gpc: "GlobalPathController", idx0: int, n: int = 40):
    """How far sideways the avoidance may go at each point of the window.

    Our own side of the road normally; our own LANE wherever the boundary
    beside it is a solid line, because rule 6 scores crossing one (a minor
    the first time, a major the second). Falls back to the carriageway, then
    to nothing, when the finer data is unavailable."""
    if not gpc.own_side:
        return gpc.road_edges[idx0:idx0 + n] if gpc.road_edges else None
    out = []
    for k in range(idx0, min(idx0 + n, len(gpc.own_side))):
        allowed = gpc.change_ok[k] if k < len(gpc.change_ok) else True
        if allowed or k >= len(gpc.own_lane):
            out.append(gpc.own_side[k])
            continue
        l, r = gpc.own_lane[k]
        # a lane the map records as narrower than the car cannot be the
        # limit -- 0 m appears where the geometry goes degenerate, and
        # confining the car to it would forbid moving at all
        if l - r < EGO_WIDTH_M + 0.2:
            out.append(gpc.own_side[k])
        else:
            out.append((l, r))
    return out


def _shift_now(gpc, idx0, live_objects, ego):
    """The lateral offset the local path should carry this tick.

    Three cases, in order: a lane we are holding after a pass, the tail of
    one we are giving back, or whatever an active overtake asks for.
    """
    if gpc._lane_hold is not None:
        return gpc._lane_hold
    if gpc._lane_return is not None:
        return 0.0  # plan the complete smooth merge, not a shifting offset plateau
    if not gpc.overtaking:
        gpc._committed_shift = None
        return None
    committed = getattr(gpc, "_committed_shift", None)
    if committed is None:
        committed = _overtake_shift(gpc, idx0, live_objects, ego)
        gpc._committed_shift = committed
    # Keep the selected side through the manoeuvre. Clearance still brakes
    # against new conflicts; it must not swap the target lane underneath ego.
    return committed


def search_wide_corridor(gpc, idx0, ego, objects):
    """Layered lateral search used only when the ordinary planner is blocked.

    Each edge is a tangent-continuous cubic; every edge is checked against
    the permitted carriageway and swept vehicle footprint before admission.
    A solution must rejoin the reference, never end in an obstacle pocket.
    """
    import bisect
    import time
    started = time.monotonic()
    stats = {"planner": "LATTICE", "edges": 0, "collision": 0,
             "boundary": 0, "curvature": 0}
    ref = list(gpc.path[idx0:])
    limits = _avoid_bounds(gpc, idx0, n=len(ref))
    if len(ref) < 2 or not limits:
        return None, dict(stats, state="NO_ROAD_BOUNDS")
    dist = [0.0]
    for a, b in zip(ref, ref[1:]):
        dist.append(dist[-1] + math.hypot(b[0]-a[0], b[1]-a[1]))
    end = min(72.0, dist[-1])
    if end < 16.0:
        return None, dict(stats, state="SHORT_WINDOW")
    def at(t):
        i = min(len(ref)-2, max(0, bisect.bisect_right(dist, t)-1))
        f = max(0.0, min(1.0, (t-dist[i])/max(1e-6,dist[i+1]-dist[i])))
        a,b=ref[i],ref[i+1]
        h=a[2]+f*math.atan2(math.sin(b[2]-a[2]), math.cos(b[2]-a[2]))
        # Conservative intersection across a boundary/section transition.
        left=min(limits[i][0],limits[min(i+1,len(limits)-1)][0])
        right=max(limits[i][1],limits[min(i+1,len(limits)-1)][1])
        return a[0]+f*(b[0]-a[0]),a[1]+f*(b[1]-a[1]),h,left,right
    ox,oy,oh,_,_=at(0)
    lateral=-(ego.x-ox)*math.sin(oh)+(ego.y-oy)*math.cos(oh)
    slope=math.tan(max(-0.65,min(0.65,math.atan2(math.sin(ego.heading-oh),math.cos(ego.heading-oh)))))
    # Discs along the entire bumper-to-bumper footprint cover the vehicle,
    # including the space between disc centres and path samples.
    radius=EGO_WIDTH_M/2.0+0.08
    body=[-EGO_REAR_OVERHANG_M+i*(EGO_FRONT_OVERHANG_M+EGO_REAR_OVERHANG_M)/12 for i in range(13)]
    predictions=[]
    for o in objects:
        for t in ((0.0,2.0,4.0) if abs(o.get("speed",0))>0.05 else (0.0,)):
            q=dict(o);h=o.get("hdg",o.get("heading",0.0))
            q["x"]+=o.get("speed",0.0)*math.cos(h)*t
            q["y"]+=o.get("speed",0.0)*math.sin(h)*t
            # Use the target VRU's oriented length/width with the same pass
            # margin as the final check. A circumscribed circle around a
            # long, thin bicycle falsely consumes the neighbouring lane.
            if (o.get("id") == gpc.overtake_lead_id and is_vru_shape(o)):
                q["wide_vru_target"] = True
            predictions.append(q)
    # One lateral state per station; zero terminal lateral derivative makes
    # independently selected edges join with the same reference tangent.
    states=[(0.0,lateral,[(ego.x,ego.y,ego.heading)])]
    t0=0.0
    while t0 < end-1e-6:
        t1=min(end,t0+8.0);length=t1-t0
        _,_,_,left,right=at(t1)
        # Cover the full permitted carriageway, including the outer lane.
        offsets=[0.0]+[i*0.75 for i in range(math.ceil((right+radius)/0.75),
                                            math.floor((left-radius)/0.75)+1) if i]
        # The 0.75 m grid can miss the only body-width-safe strip beside a
        # transverse bicycle (for example, legal centre 2.60 m but the last
        # grid point is 2.25 m). Include the exact body-safe road edges and
        # mapped adjacent-lane centres as candidates as well.
        offsets.extend((right + radius, left - radius))
        if idx0 < len(gpc.adjacent):
            offsets.extend(c for c in gpc.adjacent[idx0] if c is not None)
        offsets=sorted(set(round(v, 4) for v in offsets
                           if right+radius-1e-6 <= v <= left-radius+1e-6))
        if t1==end:offsets=[0.0]
        nxt=[]
        for goal in offsets:
            winner=None
            for cost,start,history in states:
                stats["edges"]+=1
                if time.monotonic()-started>0.75:
                    return None,dict(stats,state="BUDGET_EXHAUSTED")
                pts=[];failed=False;curvature_cost=0.0
                for j in range(1,33):
                    u=j/32;t=t0+length*u
                    d=start+(goal-start)*(3*u*u-2*u*u*u)
                    if t0==0:d+=length*slope*u*(1-u)*(1-u)
                    x,y,h,l,r=at(t);x-=math.sin(h)*d;y+=math.cos(h)*d
                    prev=pts[-1] if pts else history[-1]
                    ph=math.atan2(y-prev[1],x-prev[0]);ds=math.hypot(x-prev[0],y-prev[1])
                    if ds<1e-5:failed=True;break
                    dh=abs(math.atan2(math.sin(ph-prev[2]),math.cos(ph-prev[2])))
                    # Discrete path headings can exaggerate curvature near
                    # the anchor. Prefer smoother edges without rejecting a
                    # collision-free fallback solely on this estimate.
                    limit=math.tan(STEER_MAX_RAD)/WHEELBASE_M
                    excess=max(0.0, dh/ds-limit)
                    if excess>0.0:
                        stats["curvature"]+=1
                        curvature_cost+=4.0*min(excess/limit,4.0)**2*ds
                    for longitudinal in body:
                        bx=x+longitudinal*math.cos(ph);by=y+longitudinal*math.sin(ph)
                        rx,ry,rh,bl,br=at(max(0,min(end,t+longitudinal)))
                        lat=-(bx-rx)*math.sin(rh)+(by-ry)*math.cos(rh)
                        if lat+radius>bl or lat-radius<br:
                            stats["boundary"]+=1;failed=True;break
                        for q in predictions:
                            if math.hypot(bx-q["x"],by-q["y"])>q.get("length",4.5)+4.0:continue
                            margin=(VRU_PASS_CLEARANCE_M if q.get("wide_vru_target") else
                                    LOCAL_VEHICLE_MARGIN_M if q.get("kind")=="vehicle"
                                    else LOCAL_MARGIN_M)
                            if object_clearance(bx,by,q,radius,margin)[0]<0:
                                stats["collision"]+=1;failed=True;break
                        if failed:break
                    if failed:break
                    pts.append((x,y,ph))
                if failed:continue
                score=cost+0.04*goal*goal+0.8*(goal-start)**2+curvature_cost
                if winner is None or score<winner[0]:winner=(score,goal,history+pts)
            if winner is not None:nxt.append(winner)
        if not nxt:return None,dict(stats,state="NO_CLEAR_PATH",blockedAtM=t1)
        # Accept an earlier completed merge. Do not discard a valid bypass
        # because a distant junction or another obstruction closes the horizon.
        if t1 >= 24.0:
            merged = [state for state in nxt if abs(state[1]) < 0.01]
            # Require all nearby stationary vehicles in this corridor to be
            # behind the rear bumper before accepting the global-path return.
            rx,ry,rh,_,_=at(t1)
            ahead = False
            for o in objects:
                if o.get("kind") != "vehicle" or abs(o.get("speed",0.0)) > 0.05:
                    continue
                nearest=min(range(len(ref)),key=lambda i:(ref[i][0]-o["x"])**2+(ref[i][1]-o["y"])**2)
                if dist[nearest] > end: continue
                px,py,ph,pl,pr=at(dist[nearest])
                lat=-(o["x"]-px)*math.sin(ph)+(o["y"]-py)*math.cos(ph)
                if not pr-o.get("width",2.0)/2 <= lat <= pl+o.get("width",2.0)/2:continue
                forward=(o["x"]-rx)*math.cos(rh)+(o["y"]-ry)*math.sin(rh)
                if forward+o.get("length",4.5)/2 >= -EGO_REAR_OVERHANG_M-2.0:
                    ahead=True;break
            if merged and not ahead:
                winner=min(merged,key=lambda state:state[0])
                return winner[2],dict(stats,state="FOUND",windowM=t1,earlyMerge=True)
        # Keep every reachable lateral position so a cheap inner-lane state
        # cannot prune the more distant fourth-lane bypass.
        states=sorted(nxt,key=lambda v:v[0])
        t0=t1
    return states[0][2],dict(stats,state="FOUND",windowM=end)


def build_local_path(
    path: List[Tuple[float, float, float]],
    start_idx: int,
    objects: List[dict],
    *,
    speed_mps: float = 0.0,
    ego_pose: Optional[Tuple[float, float, float]] = None,
    avoid: Optional[List[dict]] = None,
    max_nudge: float = 2.0,
    bounds: Optional[Sequence[Tuple[float, float]]] = None,
    lane_shift: Optional[float] = None,
    vehicle_margin: float = LOCAL_VEHICLE_MARGIN_M,
    transition_m: Optional[float] = None,
    window_m: float = LOCAL_WINDOW_M,
) -> Tuple[List[Tuple[float, float, float]], Optional[float], Optional[float]]:
    """A short path ahead of the car, pushed clear of live objects.

    Returns (points, worst clearance, distance to the first point that could
    NOT be cleared). The last is None when the window is clear, and is what
    the caller brakes against.

    Same clearance model and the same push/blend as the static pass that
    runs once over the whole route at startup (route_loader.
    nudge_path_from_objects) -- only the inputs differ: a 40 m window
    instead of 24 km, live objects instead of map scenery, every tick
    instead of once. Keeping one implementation means an avoidance that is
    correct on the map is correct here.

    `avoid` is the subset that may be steered AROUND; everything in
    `objects` is still checked for clearance. The two differ for vehicles:
    swerving at a car that is simply driving ahead of us is wrong, and on a
    single-lane road it is dangerous -- a car is followed (see
    find_lead_vehicle / acc_accel) or, once it is confirmed parked, passed
    deliberately (see the overtake gate in step). Cones, barriers and people
    are steered around, because there is nothing else to do with them.

    Deliberately NOT corridor-checked. The lane-level router already put
    this path on real driving lanes, the push is capped at max_nudge, and
    the check that matters -- is anything actually in the way -- is the
    clearance test itself."""
    if not path:
        return [], None, None
    lo = max(0, min(start_idx, len(path) - 1))
    window, hi = 0.0, lo
    while hi + 1 < len(path) and window < window_m:
        window += math.hypot(path[hi + 1][0] - path[hi][0], path[hi + 1][1] - path[hi][1])
        hi += 1
    ref = list(path[lo:hi + 1])
    if ego_pose is not None and ref:
        # The progress cursor can lag behind Ego. Replacing only point zero
        # leaves a backwards segment. Drop the passed prefix, keeping bounds
        # aligned with their original route indices. Skip near-coincident
        # anchors too: a centimetre offset is not a turning-radius request.
        first = 1
        while first < len(ref):
            dx, dy = ref[first][0]-ego_pose[0], ref[first][1]-ego_pose[1]
            forward = dx*math.cos(ego_pose[2]) + dy*math.sin(ego_pose[2])
            if forward >= 1.0:
                break
            first += 1
        ref = [(ego_pose[0], ego_pose[1], ego_pose[2])] + ref[first:]
        if bounds is not None:
            bounds = list(bounds[:1]) + list(bounds[first:])
    if (not objects and lane_shift is None) or len(ref) < 2:
        return ref, None, None

    if lane_shift is not None:
        # A proper lane change: ease onto the neighbouring lane's centre and
        # hold it, instead of pushing just far enough to miss the obstacle.
        # The clearance that results is the width of a lane rather than
        # whatever the nudge happened to need, which is what stops a pass
        # ending up 5 cm from a bus.
        #
        # The blend has to be complete before the car draws level with what it
        # is passing -- see LANE_SHIFT_BLEND_MIN_M.
        ahead = None
        if ego_pose is not None:
            for o in (objects or ()):
                fwd, left = _world_to_ego(o["x"] - ego_pose[0],
                                          o["y"] - ego_pose[1], ego_pose[2])
                if fwd <= 0.0:
                    continue
                # Only something we would actually hit shortens the blend.
                # Without this lateral test, a cone or a pedestrian ten metres
                # off to the side -- merely somewhere ahead -- collapsed the
                # blend to its floor and turned a planned lane change into a
                # swerve: measured on road 72 at 53 km/h, 2.64 m past the edge
                # of the driving lanes, which is rule 5's major.
                if abs(left) > LANE_SHIFT_RELEVANT_LAT_M + o.get("width", 2.0) / 2.0:
                    continue
                reach = fwd - o.get("length", 4.5) / 2.0 - EGO_FRONT_OVERHANG_M
                if ahead is None or reach < ahead:
                    ahead = reach
        blend = LANE_SHIFT_BLEND_M
        if ahead is not None:
            blend = min(blend, max(LANE_SHIFT_BLEND_MIN_M, ahead))
        if transition_m is not None:
            blend = transition_m
        blend = max(blend, speed_mps * LANE_SHIFT_BLEND_S)
        out = []
        run = 0.0
        gx, gy, gh = path[lo]
        initial_offset = (0.0 if ego_pose is None else
                          -(ego_pose[0]-gx)*math.sin(gh)+(ego_pose[1]-gy)*math.cos(gh))
        initial_slope = (0.0 if ego_pose is None else
                         math.tan(max(-0.6, min(0.6, _normalize_angle(ego_pose[2] - gh)))))
        for i, (rx, ry, rh) in enumerate(ref):
            if i:
                run += math.hypot(ref[i][0] - ref[i-1][0], ref[i][1] - ref[i-1][1])
            f = min(1.0, run / max(blend, 1e-3))
            ease = f * f * (3.0 - 2.0 * f)
            # Cubic Hermite offset: match ego heading at the start and
            # merge parallel to the destination lane at the end.
            tangent = blend * initial_slope * f * (1.0 - f) ** 2
            off = initial_offset + (lane_shift - initial_offset) * ease + tangent
            nx, ny = -math.sin(rh), math.cos(rh)
            out.append((rx + nx * off, ry + ny * off, rh))
        out[0] = ref[0]
    else:
        pushable = objects if avoid is None else avoid
        out = (nudge_path_from_objects(ref, pushable, passes=2, max_nudge=max_nudge)
               if pushable else ref)
    # Keep the CAR on the carriageway, not just the path.
    #
    # The nudge pushes away from whatever is nearest, in whichever direction
    # has room in ITS terms -- it knows nothing about where the road ends. On
    # road 2810 that pushed the car 1.61 m past the edge of the driving lanes
    # for 1.6 s while passing a stopped vehicle, which is rule 5's major, and
    # it was respawned. A second lane had just opened up on the other side;
    # the nudge had no way to know which side it was on.
    #
    # `bounds` is the carriageway edge either side of each path point, so
    # clamping the offset to it is the difference between "there is room to
    # move" and "there is road to move onto". Half the vehicle width comes
    # off each side, because the rule is about the body, not the centreline.
    if bounds:
        half = EGO_WIDTH_M / 2.0
        for i, (bx, by, bh) in enumerate(out):
            if i >= len(bounds) or i >= len(ref):
                break
            left_m, right_m = bounds[i]
            rx, ry, rh = ref[i]
            nx, ny = -math.sin(rh), math.cos(rh)
            off = (bx - rx) * nx + (by - ry) * ny
            # The global reference already contains legal lane transitions.
            # Only constrain a LOCAL displacement, never re-clamp unchanged
            # global points into the old lane across a lane-section boundary.
            if abs(off) < 1e-6:
                continue
            lo, hi = right_m + half, left_m - half
            if hi < lo:                     # lane narrower than the car
                lo = hi = (lo + hi) / 2.0
            clamped = min(hi, max(lo, off))
            if clamped != off:
                out[i] = (rx + nx * clamped, ry + ny * clamped, bh)
    # how far the path was actually moved -- "avoiding" has to mean the path
    # changed, not merely that an object exists somewhere in the window
    shift = max((math.hypot(a[0] - b[0], a[1] - b[1]) for a, b in zip(out, ref)),
                default=0.0)

    worst = None
    conflict = None
    travelled = 0.0
    half = EGO_WIDTH_M / 2.0
    for i, (x, y, _h) in enumerate(out):
        if i:
            travelled += math.hypot(out[i][0] - out[i - 1][0], out[i][1] - out[i - 1][1])
        for o in objects:
            mg = (vehicle_margin if o.get("kind") == "vehicle"
                  else LOCAL_MARGIN_M)
            c, _ux, _uy = object_clearance(x, y, o, half, mg)
            if worst is None or c < worst:
                worst = c
            if (c < -CLEARANCE_EPS_M and conflict is None
                    and travelled > ALREADY_TOUCHING_M):
                conflict = travelled
    return out, (worst if shift > 0.05 else None), conflict


def local_brake_accel(conflict_m: Optional[float], speed_mps: float,
                       gravity: float = 0.0) -> Optional[float]:
    """Deceleration needed to stop short of a blockage the local path could
    not get around. None when there is nothing to stop for."""
    if conflict_m is None:
        return None
    stop_dist = conflict_m - LOCAL_STOP_BUFFER_M - speed_mps * LOCAL_REACTION_S
    if stop_dist <= 0.1:
        return ACCEL_MIN
    required = (speed_mps * speed_mps) / (2.0 * stop_dist)
    if required < 0.2:
        return None
    return max(ACCEL_MIN, -required - gravity)


def update_vru_stationary_tracks(gpc, objects, now):
    """Observe every visible VRU before it becomes the selected pass target."""
    current = {}
    for obj in objects:
        oid = obj.get("id")
        if (oid is None or not is_vru_shape(obj)
                or not math.isfinite(obj.get("speed", float("nan")))
                or abs(obj["speed"]) > 0.05):
            continue
        previous = gpc.vru_stationary_tracks.get(oid)
        if (previous is None or not 0.0 <= now-previous["last"] <= 0.5
                or math.hypot(obj["x"]-previous["x"], obj["y"]-previous["y"]) > 0.2):
            previous = {"since": now, "x": obj["x"], "y": obj["y"]}
        current[oid] = dict(previous, last=now)
    # Lost or moving targets must earn a fresh stationary observation.
    gpc.vru_stationary_tracks = current
    crossing = {}
    for obj in objects:
        oid = obj.get("id")
        if oid not in current or obj.get("speed") != 0.0:
            continue
        for cw in gpc.crosswalks:
            if not on_crosswalk(obj, cw, 0.0):
                continue
            key = (oid, cw["x"], cw["y"])
            previous = gpc.crosswalk_stationary_tracks.get(key)
            if (previous is None or not 0.0 <= now-previous["last"] <= 0.5
                    or math.hypot(obj["x"]-previous["x"], obj["y"]-previous["y"]) > 0.2):
                previous = {"since": now, "x": obj["x"], "y": obj["y"]}
            crossing[key] = dict(previous, last=now)
    gpc.crosswalk_stationary_tracks = crossing


def update_overtake_wait(gpc, lead, speed, now, blockers, exec_gap=OVERTAKE_EXEC_GAP_M,
                         hold_s=OVERTAKE_HOLD_S, observed_since=None):
    candidate = lead is not None and 0 <= lead["gap"] <= OVERTAKE_MAX_GAP_M
    eligible = (candidate and lead["speed"] < OVERTAKE_LEAD_SPEED_MPS
                and lead["gap"] <= exec_gap
                and speed <= OVERTAKE_EGO_SPEED_MPS and not blockers)
    identity = lead.get("id") if candidate else None
    if not eligible or identity != getattr(gpc, "_wait_lead_id", None):
        gpc.lead_stopped_since = None
    gpc._wait_lead_id = identity
    if eligible and gpc.lead_stopped_since is None:
        gpc.lead_stopped_since = now
    if eligible and observed_since is not None:
        gpc.lead_stopped_since = observed_since
    elapsed = 0.0 if gpc.lead_stopped_since is None else max(0.0, now-gpc.lead_stopped_since)
    gpc.overtake_gate = {"candidateId": identity, "eligible": bool(eligible),
                         "waitS": elapsed, "requiredS": hold_s,
                         "blockers": list(blockers)}
    if observed_since is not None:
        gpc.overtake_gate["stationaryObservedS"] = max(0.0, now-observed_since)
    return eligible and elapsed >= hold_s


def local_anchor_feasible(points, ego):
    if len(points) < 2:
        return False
    dx, dy = points[1][0] - ego.x, points[1][1] - ego.y
    forward, lateral = _world_to_ego(dx, dy, ego.heading)
    required = 2.0 * abs(lateral) / max(dx * dx + dy * dy, 1e-6)
    return forward > 0.0 and required <= math.tan(0.48) / 2.944


# Small numerical/measurement allowance on top of both real footprints.
# A larger blanket margin can consume the only neighbouring lane when a
# bicycle is stopped across its lane; passing remains capped at 7.2 km/h.
VRU_PASS_CLEARANCE_M = 0.2


def stationary_vru_path_clear(points, obj):
    """Swept Ego body against the VRU's oriented length/width rectangle."""
    if len(points) < 2:
        return False
    for a, b in zip(points, points[1:]):
        dx, dy = b[0] - a[0], b[1] - a[1]
        distance = math.hypot(dx, dy)
        heading = math.atan2(dy, dx)
        count = max(1, math.ceil(distance / 0.25))
        for i in range(count + 1):
            x, y = a[0] + dx * i / count, a[1] + dy * i / count
            for longitudinal in (-EGO_REAR_OVERHANG_M, 0.0,
                                 WHEELBASE_M / 2.0, EGO_FRONT_OVERHANG_M):
                bx = x + longitudinal * math.cos(heading)
                by = y + longitudinal * math.sin(heading)
                if object_clearance(
                        bx, by, obj, EGO_WIDTH_M / 2.0,
                        VRU_PASS_CLEARANCE_M)[0] < 0.0:
                    return False
    return True


def local_path_feasible(points):
    # Bicycle-model steering limit. Ignore sub-metre sampling artefacts.
    clean = []
    for p in points:
        if not clean or math.hypot(p[0]-clean[-1][0], p[1]-clean[-1][1]) >= 1.0:
            clean.append(p)
    max_k = math.tan(0.48) / 2.944
    for a,b,c in zip(clean,clean[1:],clean[2:]):
        ab=math.hypot(b[0]-a[0],b[1]-a[1]); bc=math.hypot(c[0]-b[0],c[1]-b[1]); ac=math.hypot(c[0]-a[0],c[1]-a[1])
        if ac < .1: return False
        k=2*abs((b[0]-a[0])*(c[1]-a[1])-(b[1]-a[1])*(c[0]-a[0]))/(ab*bc*ac)
        if k > max_k: return False
    return True


def step(gpc: GlobalPathController, frame: Frame, est_speed: float = 0.0,
         tl_pos: Optional[Tuple[float, float]] = None) -> Tuple[float, float, int, DebugInfo]:
    """One control tick. Returns (steering, target_accel, turn_signal, debug).
    est_speed: caller-supplied ego speed estimate (m/s) -- the wire protocol has
    no ego speed field, so the caller differentiates consecutive ego x,y itself
    (see server.py's control_loop / EgoSpeedEstimator).
    tl_pos: map-resolved (x, y) of frame.traffic_light.id, or None if unresolved
    (see server.py, which looks this up via OdrMap.controller_xy)."""
    ego = frame.ego
    # A scenario reset/respawn can happen without restarting the server.
    # Only a discontinuous pose jump re-arms startup alignment.
    previous = getattr(gpc, "_startup_last_pose", None)
    if previous is not None:
        dt = max(0.0, frame.t_recv-previous[2])
        jump = math.hypot(ego.x-previous[0], ego.y-previous[1])
        if jump > max(15.0, 60.0*dt):
            gpc.resync(ego.x, ego.y, ego.heading)
    gpc._startup_last_pose = (ego.x, ego.y, frame.t_recv)

    # Progress on the persistent GlobalPath -- unaffected by anything
    # below; still what path_progress_idx/remaining_distance answer with,
    # and where the local window (built fresh every tick) starts from.
    idx0 = gpc._closest_idx(ego.x, ego.y, ego.heading)
    remaining = gpc.remaining_distance(idx0)

    # Steer against a short LOCAL path, not the raw GlobalPath.  The path is
    # selected from lateral candidates that stay inside the precomputed
    # same-direction drivable corridor and clear live object footprints. A throwaway GlobalPathController
    # over just this short slice reuses the same lookahead/pure-pursuit
    # logic without needing a second index-tracking scheme; it starts
    # fresh (_last_idx=0) every tick, which is correct here since the
    # slice itself is already ego-relative.
    # height and id are carried through deliberately: without height a
    # traffic cone reads as a pedestrian (see is_vru), and without a stable
    # id the pedestrian yield cannot be made sticky across ticks.
    live_objects = [{"id": o.id, "x": o.x, "y": o.y, "hdg": o.heading,
                      "length": o.length, "width": o.width,
                      "height": getattr(o, "height", None), "speed": o.speed,
                      "kind": getattr(o, "kind_guess", None)}
                     for o in frame.objects]
    # NB: the attribute is kind_guess, not kind. Reading the wrong name gave
    # every object kind=None, None != "vehicle" is true, and so every car was
    # treated as something to steer around -- on a single-lane road, into the
    # oncoming lane or the kerb. The lane-count gate below was working; this
    # bypassed it entirely, because the local path never learned that the
    # thing in front was a car.
    # Cones, barriers and people get steered around. Vehicles do not --
    # they are followed at a gap, and only passed once the overtake gate
    # below has confirmed the one ahead is parked rather than moving.
    tracked_objects = list(live_objects)
    update_vru_stationary_tracks(gpc, tracked_objects, frame.t_recv)
    live_objects = [o for o in live_objects
                     if not _is_self(o, ego) and _blocks_forward(o, ego)]
    avoidable = [o for o in live_objects if o.get("kind") != "vehicle"]
    if gpc.overtaking:
        avoidable = live_objects
    # Initial/re-enabled autonomy may begin in a neighbouring lane. Do not
    # prepend Ego to the raw reference: that makes a sharp first segment.
    # Reuse the footprint-checked, persistent return planner, even when the
    # direct line is obstacle-free. Aligned starts retain normal behaviour.
    if not getattr(gpc, "_startup_join_checked", False):
        gpc._startup_join_checked = True
        px, py, ph = gpc.path[idx0]
        lateral = -(ego.x-px)*math.sin(ph)+(ego.y-py)*math.cos(ph)
        heading_error = abs(_normalize_angle(ego.heading-ph))
        if (0.6 < abs(lateral) <= 4.5 and heading_error <= math.radians(30)
                and idx0 < len(gpc.own_side) and not gpc.overtaking
                and gpc._lane_return is None):
            left, right = gpc.own_side[idx0]
            if right + EGO_WIDTH_M/2 <= lateral <= left - EGO_WIDTH_M/2:
                gpc._lane_return = lateral
                gpc._lane_return_left = LANE_RETURN_M
                gpc._wide_return_pending = True
                gpc._wide_return_retry_at = 0.0
                gpc._startup_join_active = True
    # --- did that pass leave us in another lane, and may we stay? ---------
    _adj_l, _adj_r = (gpc.adjacent[idx0] if idx0 < len(gpc.adjacent)
                      else (None, None))
    if not gpc.overtaking and gpc._lane_hold is None and gpc._overtaking_was:
        # the pass has just ended: hold whichever neighbouring lane we are
        # actually sitting in, if we are sitting in one
        if idx0 < len(gpc.path):
            _px, _py, _ph = gpc.path[idx0]
            _nx, _ny = -math.sin(_ph), math.cos(_ph)
            _lat = (ego.x - _px) * _nx + (ego.y - _py) * _ny
            for _cand in (_adj_l, _adj_r):
                if _cand is None:
                    continue
                if abs(_lat - _cand) < abs(_lat) and abs(_lat - _cand) < 1.2:
                    gpc._lane_hold = _cand
                    break
            # The full-width planner can place Ego two or more lanes from
            # the reference. Such a position is absent from `adjacent`,
            # which only contains the immediate neighbours. Preserve Ego's
            # actual lateral position instead of dropping straight back to
            # the global path in one segment.
            if gpc._lane_hold is None and abs(_lat) > 0.6:
                _inside = True
                if idx0 < len(gpc.own_side):
                    _left, _right = gpc.own_side[idx0]
                    _half = EGO_WIDTH_M / 2.0
                    _inside = _right + _half <= _lat <= _left - _half
                if _inside:
                    gpc._lane_hold = _lat
                    gpc._wide_return_pending = True
    if gpc._lane_hold is not None:
        _still_there = any(c is not None and abs(c - gpc._lane_hold) < 1.0
                           for c in (_adj_l, _adj_r))
        _legal = gpc.change_ok[idx0] if idx0 < len(gpc.change_ok) else True
        _maneuver_soon = any(
            mv.start_idx - 35 <= idx0 <= mv.end_idx
            for mv in gpc.maneuvers) if getattr(gpc, "maneuvers", None) else False
        # Return as soon as a full legal transition fits, rather than
        # waiting until the adjacent lane disappears at the intersection.
        return_legal = True
        return_run = 0.0
        for k in range(idx0, len(gpc.path)):
            if k >= len(gpc.change_ok) or not gpc.change_ok[k]:
                return_legal = False
                break
            if k > idx0:
                return_run += math.hypot(gpc.path[k][0]-gpc.path[k-1][0],
                                         gpc.path[k][1]-gpc.path[k-1][1])
            if return_run >= LANE_RETURN_M:
                break
        return_legal = return_legal and return_run >= LANE_RETURN_M
        if return_legal or not _still_there or not _legal or _maneuver_soon:
            # hand the offset back gradually rather than dropping it
            gpc._lane_return = gpc._lane_hold
            gpc._lane_return_left = LANE_RETURN_M
            gpc._lane_hold = None

    # give the held offset back over LANE_RETURN_M of road, not in one tick
    _dt = 0.0
    if gpc._tick_t is not None:
        _dt = max(0.0, min(0.5, frame.t_recv - gpc._tick_t))
    gpc._tick_t = frame.t_recv
    if gpc._lane_return is not None:
        curve = getattr(gpc, "_committed_local_path", None)
        remaining_curve = None
        if curve and len(curve) >= 2:
            nearest = min(range(len(curve)), key=lambda k:
                          math.hypot(curve[k][0]-ego.x, curve[k][1]-ego.y))
            remaining_curve = sum(math.hypot(b[0]-a[0], b[1]-a[1])
                                  for a, b in zip(curve[nearest:], curve[nearest+1:]))
        px, py, ph = gpc.path[idx0]
        lateral = -(ego.x-px)*math.sin(ph)+(ego.y-py)*math.cos(ph)
        heading_error = abs(math.atan2(math.sin(ego.heading-ph), math.cos(ego.heading-ph)))
        # Alignment, not integrated distance, completes the merge. A short
        # hold avoids dropping the curve on a single noisy pose sample.
        aligned = abs(lateral) <= 0.5 and heading_error <= math.radians(8.0)
        if aligned:
            if gpc._return_aligned_since is None:
                gpc._return_aligned_since = frame.t_recv
        else:
            gpc._return_aligned_since = None
        if (gpc._return_aligned_since is not None
                and frame.t_recv-gpc._return_aligned_since >= 0.3):
            gpc._lane_return = None
            gpc._lane_return_left = 0.0
            gpc._return_aligned_since = None
            gpc._wide_return_pending = False
            if gpc._wide_return_future is not None:
                gpc._wide_return_future.cancel()
                gpc._wide_return_future = None
        else:
            gpc._lane_return_left = max(5.0, remaining_curve if remaining_curve is not None
                                        else gpc._lane_return_left-est_speed*_dt)
            if (remaining_curve is not None
                    and remaining_curve <= max(8.0, est_speed*3.0)
                    and not aligned and not gpc._wide_return_pending):
                # Replan from the current pose before the old curve runs out.
                # Keep its usable part while the asynchronous search runs.
                gpc._wide_return_pending = True
                gpc._wide_return_retry_at = 0.0

    gpc._overtaking_was = bool(gpc.overtaking)
    local_pts, worst_clearance, local_conflict = build_local_path(
        gpc.path, idx0, live_objects,
        speed_mps=est_speed,
        ego_pose=(ego.x, ego.y, ego.heading),
        avoid=avoidable,
        # a full lane's width only once passing is authorised; otherwise
        # this is a within-lane nudge around something small
        max_nudge=(OVERTAKE_NUDGE_M if gpc.overtaking else 2.0),
        bounds=_avoid_bounds(gpc, idx0),
        lane_shift=_shift_now(gpc, idx0, live_objects, ego),
        transition_m=(max(5.0, gpc._lane_return_left)
                      if gpc._lane_return is not None else None),
    )
    # Blocked is not the same as impossible.
    #
    # The first plan asks for the room this speed deserves. If that fails,
    # try successively tighter ones rather than declaring the road shut --
    # and whatever margin ends up being used, cap the speed to the one that
    # margin is safe at. Tight and slow is a manoeuvre; tight and fast is how
    # the car scraped vehicle #32 at 12.8 km/h, and refusing both is how it
    # stood in front of a bus for five minutes.
    # How long have we been stuck against something we cannot plan past?
    # Only a plan failure counts. Waiting at a light, yielding to someone
    # crossing, or following a car that is itself stopped are all reasons to
    # be stationary and none of them are this.
    if local_conflict is not None and est_speed < 0.3 and gpc.overtaking:
        if gpc._stall_since is None:
            gpc._stall_since = frame.t_recv
    else:
        gpc._stall_since = None
    stalled_s = (0.0 if gpc._stall_since is None
                 else max(0.0, frame.t_recv - gpc._stall_since))

    squeeze_cap = None
    squeeze_at = local_conflict      # how far ahead the tight bit actually is
    if local_conflict is not None:
        # Largest first. The widest margin that still gets through is the
        # one to take, because it is also the fastest: speed_for_margin is
        # the inverse of margin_for_speed, so whatever is chosen here is a
        # fixed point -- the car settles at the speed its clearance allows
        # instead of hunting. Starting from margin_for_speed(est_speed)
        # instead picked the floor whenever the car was already stopped, and
        # crawled it through a gap that had room for twice the speed.
        for mg in (0.65, 0.50, 0.30, LOCAL_MARGIN_FLOOR_M):
            if mg >= LOCAL_VEHICLE_MARGIN_M - 1e-6:
                continue
            tight_pts, tight_worst, tight_conflict = build_local_path(
                gpc.path, idx0, live_objects,
                speed_mps=est_speed,
                ego_pose=(ego.x, ego.y, ego.heading),
                avoid=avoidable,
                max_nudge=OVERTAKE_NUDGE_M,
                bounds=_avoid_bounds(gpc, idx0),
                lane_shift=_shift_now(gpc, idx0, live_objects, ego),
        transition_m=(max(5.0, gpc._lane_return_left)
                      if gpc._lane_return is not None else None),
                vehicle_margin=mg,
            )
            if tight_conflict is None:
                local_pts, worst_clearance, local_conflict = (
                    tight_pts, tight_worst, tight_conflict)
                squeeze_cap = speed_for_margin(mg)
                break
    # Pin the world-space curve, not only its target lane offset. Rebuilding
    # the transition from ego every tick moves the merge point forwards.
    # A controller restart loses the in-memory pass state while VTD keeps
    # Ego in the outer lane. If the direct path back to the global line is
    # blocked, reconstruct an expanded return from Ego's real lateral
    # position instead of treating the parked row as an ACC lead forever.
    if (local_conflict is not None and not gpc.overtaking
            and gpc._lane_return is None and idx0 < len(gpc.path)):
        _px, _py, _ph = gpc.path[idx0]
        _restart_lat = (-(ego.x-_px)*math.sin(_ph)
                        +(ego.y-_py)*math.cos(_ph))
        _restart_inside = abs(_restart_lat) > 0.6
        if _restart_inside and idx0 < len(gpc.own_side):
            _left, _right = gpc.own_side[idx0]
            _half = EGO_WIDTH_M / 2.0
            _restart_inside = (_right+_half <= _restart_lat <= _left-_half)
        if _restart_inside:
            gpc._lane_return = _restart_lat
            gpc._lane_return_left = LANE_RETURN_M
            gpc._wide_return_pending = True
    returning = gpc._lane_return is not None
    local_key = (id(gpc.path), ("return", gpc._lane_return) if returning
                 else ("pass", gpc.overtake_lead_id))
    cached = getattr(gpc, "_committed_local_path", None)
    # Changing from PASS to RETURN used to discard the last accepted pass
    # curve immediately.  The asynchronous wide-return search then inserted
    # a synthetic zero-distance collision until it finished, producing a
    # short -6 m/s2 brake even though the displayed path was clear.  Preserve
    # that curve only for this transition; it is collision-checked again
    # against every live object below before it may be followed.
    transition_hold = (cached if returning and gpc._wide_return_pending
                       and cached else None)
    if ((not gpc.overtaking and not returning)
            or getattr(gpc, "_committed_local_key", None) != local_key):
        gpc._committed_local_path = None
        gpc._committed_local_key = None
        cached = None
    gpc.wide_search_debug = {"state": "NOT_NEEDED"}
    if returning and gpc._wide_return_pending:
        future = gpc._wide_return_future
        if future is None and time.monotonic() >= gpc._wide_return_retry_at:
            # Keep expensive lattice work out of the receive/control loop.
            # A copied object snapshot makes the worker independent of later
            # VTD frames while the main loop continues sending commands.
            future = _WIDE_PATH_EXECUTOR.submit(
                search_wide_corridor, gpc, idx0, ego,
                [dict(o) for o in tracked_objects])
            gpc._wide_return_future = future
        if future is not None and future.done():
            try:
                return_pts, return_debug = future.result()
            except Exception as exc:
                return_pts, return_debug = None, {
                    "state": "ERROR", "error": type(exc).__name__}
            gpc._wide_return_future = None
            gpc.wide_search_debug = dict(return_debug, mode="RETURN")
            if return_pts is not None:
                local_pts, worst_clearance, local_conflict = return_pts, None, None
                # Revalidate the result from the current pose and objects
                # below; do not let the old cache overwrite the new curve.
                cached = tuple(return_pts)
                gpc._committed_local_path = cached
                gpc._committed_local_key = local_key
                squeeze_cap = None
                gpc._lane_return_left = sum(
                    math.hypot(b[0]-a[0], b[1]-a[1])
                    for a, b in zip(return_pts, return_pts[1:]))
                gpc._wide_return_pending = False
            else:
                gpc._wide_return_retry_at = time.monotonic() + 3.0
        elif future is not None:
            gpc.wide_search_debug = {"state": "SEARCHING", "mode": "RETURN"}
        # While the return is being searched, keep following the final
        # accepted pass curve if its remaining portion is still collision
        # free.  If another vehicle blocks it, or the usable curve is
        # exhausted, retain the conservative stop.  This lets a wide pass
        # continue through dense rows without trusting stale geometry.
        if gpc._wide_return_pending:
            hold_is_clear = False
            if transition_hold:
                hold_nearest = min(
                    range(len(transition_hold)),
                    key=lambda k: math.hypot(transition_hold[k][0]-ego.x,
                                             transition_hold[k][1]-ego.y))
                hold_pts, hold_clearance, hold_conflict = build_local_path(
                    transition_hold, hold_nearest, live_objects,
                    ego_pose=(ego.x, ego.y, ego.heading), speed_mps=est_speed,
                    avoid=[], lane_shift=None)
                hold_length = sum(
                    math.hypot(b[0]-a[0], b[1]-a[1])
                    for a, b in zip(hold_pts, hold_pts[1:]))
                hold_is_clear = hold_conflict is None and hold_length >= 3.0
                if hold_is_clear:
                    local_pts, worst_clearance, local_conflict = (
                        hold_pts, hold_clearance, None)
                    squeeze_cap = None
            if not hold_is_clear:
                local_conflict = 0.0
    if cached and not (returning and gpc._wide_return_pending):
        nearest = min(range(len(cached)),
                      key=lambda k: math.hypot(cached[k][0]-ego.x, cached[k][1]-ego.y))
        # Trim only the travelled prefix. Never shift the remaining curve.
        local_pts, worst_clearance, local_conflict = build_local_path(
            cached, nearest, live_objects, ego_pose=(ego.x, ego.y, ego.heading),
            speed_mps=est_speed, avoid=[], lane_shift=None)
        squeeze_cap = None

    # A pinned return can become blocked after it was accepted. Revalidate
    # above, then request another return instead of braking on that same
    # immutable curve forever. Preserve the last curve until a replacement
    # passes the usual collision checks; never release its brake by timeout.
    if cached and local_conflict is not None:
        if returning:
            gpc._wide_return_pending = True
        elif gpc.overtaking:
            gpc._committed_shift = None
            gpc._committed_local_path = None
            gpc._committed_local_key = None
            cached = None

    # A single distance-shortened blend is not a search for a feasible
    # pass. Before committing, try longer transitions and small offsets
    # inside the chosen adjacent lane, retaining road/obstacle limits.
    if gpc.overtaking and not cached:
        shift = getattr(gpc, "_committed_shift", None)
        target_obj = next((o for o in live_objects
                           if o.get("id") == gpc.overtake_lead_id), None)
        if shift is not None and target_obj is not None:
            chosen = None
            for extra in (0.0, 0.25, 0.5):
                candidate_shift = shift + math.copysign(extra, shift)
                for transition in (10.0, 12.0, 14.0, 16.0, 18.0, 22.0):
                    pts, clearance, conflict = build_local_path(
                        gpc.path, idx0, live_objects, speed_mps=est_speed,
                        ego_pose=(ego.x, ego.y, ego.heading), avoid=avoidable,
                        max_nudge=OVERTAKE_NUDGE_M, bounds=_avoid_bounds(gpc, idx0),
                        lane_shift=candidate_shift, transition_m=transition)
                    if (conflict is not None or not local_anchor_feasible(pts, ego)
                            or not local_path_feasible(pts)):
                        continue
                    if is_vru_shape(target_obj) and not stationary_vru_path_clear(pts, target_obj):
                        continue
                    chosen = (pts, clearance, conflict, candidate_shift)
                    break
                if chosen is not None:
                    break
            if chosen is not None:
                local_pts, worst_clearance, local_conflict, gpc._committed_shift = chosen
                squeeze_cap = None

    # A thin stationary bicycle can be clear under the generic rectangular
    # collision margin while still failing the stricter 1 m VRU pass margin.
    # Treat that mismatch as a planning failure so the wide lattice gets a
    # chance to route around multiple bicycles instead of leaving the pass
    # latched with no lateral shift and a permanent pedestrian brake.
    active_pass_vru = next((o for o in live_objects
                            if gpc.overtaking
                            and o.get("id") == gpc.overtake_lead_id
                            and is_vru_shape(o)), None)
    if (active_pass_vru is not None and local_conflict is None
            and not stationary_vru_path_clear(local_pts, active_pass_vru)):
        local_conflict = 0.0

    # Second-stage search: only after the ordinary and tight planners
    # failed. Never alter a successful ordinary plan or authorise a pass.
    if local_conflict is not None and gpc.overtaking and not returning:
        now = frame.t_recv
        last = getattr(gpc, "_wide_search_at", None)
        if (est_speed <= 2.0
                and (last is None or now < last or now-last >= 1.0)):
            gpc._wide_search_at = now
            lattice_pts, lattice_debug = search_wide_corridor(gpc, idx0, ego, tracked_objects)
            best = (lattice_pts, None, None) if lattice_pts is not None else None
            gpc.wide_search_debug = lattice_debug
            gpc._wide_last_result = dict(lattice_debug)
            if best is not None:
                local_pts, worst_clearance, gpc._committed_shift = best
                local_conflict = None
                squeeze_cap = None
                # Replace a blocked cache only with the accepted fallback.
                cached = None
                gpc._wide_pass_key = local_key
        else:
            gpc.wide_search_debug = dict(getattr(gpc, "_wide_last_result", {}))
            gpc.wide_search_debug["waitingReason"] = (
                "SPEED" if est_speed > 2.0 else
                "RETRY_INTERVAL")

    # Geometry checks guide candidate selection, but do not command a
    # stop. Steering saturation and curvature speed limits remain active.
    gpc.local_path_rejected = False
    if ((gpc.overtaking or returning)
            and local_conflict is None and not cached
            and not (returning and gpc._wide_return_pending)
            and all(stationary_vru_path_clear(local_pts, o)
                    for o in live_objects
                    if o.get("id") == gpc.overtake_lead_id and is_vru_shape(o))):
        gpc._committed_local_path = tuple(local_pts)
        gpc._committed_local_key = local_key
    if len(local_pts) >= 2:
        steer, look_pt, _local_idx = GlobalPathController(local_pts).pure_pursuit_steer(
            ego.x, ego.y, ego.heading, est_speed)
    else:
        steer, look_pt, _ = gpc.pure_pursuit_steer(ego.x, ego.y, ego.heading, est_speed)

    target_speed = gpc.target_speed_ahead(idx0, est_speed)
    gpc.global_speed_cap = target_speed
    # A crossing vehicle must remain visible alongside the body. The
    # forward-bumper filter belongs to forward driving/ACC, not crossing.
    crossing_objects = [o for o in tracked_objects if not _is_self(o, ego)]
    gpc.motion.update(crossing_objects, frame.t_recv)
    _conflict = crossing_conflict(frame, crossing_objects, est_speed,
                                  path=gpc.path, idx0=idx0,
                                  motion=gpc.motion,
                                  held_ids=gpc.conflict_hold._held,
                                  skip_id=(gpc.overtake_lead_id
                                           if gpc.overtaking else None))
    _conflict = gpc.conflict_hold.update(_conflict, crossing_objects, ego,
                                         frame.t_recv)
    _caution = vru_caution_speed(
        frame, live_objects, gpc.road_edges_at(idx0),
        path_pose=(gpc.path[idx0] if idx0 < len(gpc.path) else None))
    _caution_applied = _caution is not None and _caution < target_speed
    if _caution_applied:
        target_speed = _caution
    if _conflict is not None:
        # be stopped by the time we reach it
        _reach = _conflict[0]
        _v = math.sqrt(2.0 * LOCAL_BRAKE_MPS2 * _reach) if _reach > 0 else 0.0
        target_speed = min(target_speed, _v)
    if squeeze_cap is not None:
        # We are only getting through because we asked for less room -- but
        # the tight bit is somewhere ahead, not under the wheels.
        #
        # Capping the target the moment a squeeze is planned made the car
        # crawl the whole way to it: at road 2192 it dropped to 5 km/h with
        # the parked car still 26.7 m away and covered all of it at walking
        # pace. The cap is a speed to ARRIVE at, so it may be approached the
        # way any other stop is -- carry the speed, brake in time.
        allowed = squeeze_cap
        if squeeze_at is not None:
            run = max(0.0, squeeze_at - LOCAL_STOP_BUFFER_M)
            allowed = math.sqrt(squeeze_cap * squeeze_cap
                                + 2.0 * LOCAL_BRAKE_MPS2 * run)
        target_speed = min(target_speed, allowed)
    # let it fall as fast as it likes, but make it climb (see TARGET_RISE_MPS2)
    if gpc._target_prev is not None and gpc._target_t is not None:
        dt = max(0.0, min(0.5, frame.t_recv - gpc._target_t))
        # The slow ceiling is there to let the STEERING finish coming back.
        # With the car on its path and neither lateral latch set there is
        # nothing to wait for, and holding the target down only prolongs a
        # brake whose reason has already gone.
        _lat = None
        if idx0 < len(gpc.path):
            _px, _py, _ph = gpc.path[idx0]
            _lat = ((ego.x - _px) * -math.sin(_ph)
                    + (ego.y - _py) * math.cos(_ph))
        settled = (not gpc.overtaking
                   and gpc._lane_hold is None
                   and gpc._lane_return is None
                   and _lat is not None
                   and abs(_lat) <= TARGET_RISE_ON_PATH_OFFSET_M)
        rise = TARGET_RISE_ON_PATH_MPS2 if settled else TARGET_RISE_MPS2
        ceiling = gpc._target_prev + rise * dt
        target_speed = min(target_speed, ceiling)
    gpc._target_prev, gpc._target_t = target_speed, frame.t_recv
    if gpc.overtaking:
        target_speed = min(target_speed, OVERTAKE_SPEED_MPS)
    local_cap = local_curve_speed_cap(local_pts)
    target_speed = min(target_speed, local_cap)
    if getattr(gpc, "_wide_pass_key", None) == local_key and gpc.overtaking:
        wide_target = next((o for o in live_objects
                            if o.get("id") == gpc.overtake_lead_id), None)
        target_speed = min(
            target_speed,
            VRU_PASS_SPEED_MPS if wide_target is not None
            and is_vru_shape(wide_target) else 2.0)
    if getattr(gpc, "_startup_join_active", False):
        if gpc._lane_return is None:
            gpc._startup_join_active = False
        else:
            target_speed = min(target_speed, 20.0 / 3.6)  # 20 km/h while joining
    gpc.local_speed_cap = local_cap
    grade = gpc.grade_ahead(idx0, est_speed)
    accel = base_speed_command(est_speed, remaining, target_speed, grade)

    accel_candidates = {"speed": accel}
    active_event = "NONE"

    tl_cap, tl_dist, tl_reason = traffic_light_override(
        frame, est_speed, tl_pos, grade, gpc.paused_signals)
    # Rule 9's pause: count it once the car is actually stopped at the line.
    if (frame.traffic_light.state == TL_FLASHING_STATE
            and frame.traffic_light.id not in gpc.paused_signals):
        if est_speed <= TL_PAUSE_SPEED_MPS and tl_reason in ("HOLDING", "AT_STOP_LINE",
                                                             "BRAKING"):
            if gpc.pause_started is None:
                gpc.pause_started = frame.t_recv
            elif frame.t_recv - gpc.pause_started >= TL_PAUSE_S:
                gpc.paused_signals.add(frame.traffic_light.id)
                gpc.pause_started = None
        else:
            gpc.pause_started = None
    if tl_cap is not None and tl_cap < target_speed:
        target_speed = tl_cap
        accel = base_speed_command(est_speed, remaining, target_speed, grade)
        if tl_cap < est_speed or tl_cap <= 0.05:
            active_event = f"TRAFFIC_LIGHT_{frame.traffic_light.state_name}"

    accel_candidates["signal"] = accel if tl_cap is not None else None
    _unused_accel, nearest_dist = object_safety_override(frame, frame)
    obj_accel = local_brake_accel(local_conflict, est_speed, gravity_accel(grade))
    accel_candidates["localCollision"] = obj_accel
    if obj_accel is not None:
        if obj_accel < accel:
            accel = obj_accel
            active_event = "OBJECT_AVOID_BLOCKED"

    # Follow rather than avoid. The local planner treats every object as
    # something to steer around, which on a single-lane road means swerving
    # at a car that is simply driving ahead of us. ACC keeps the gap and
    # lets the global path stand; only what the planner reports as a real
    # blockage still brakes above.
    lead = find_lead_vehicle(frame, live_objects,
                             lane_bounds=(gpc.own_lane[idx0]
                                          if idx0 < len(gpc.own_lane) else None),
                             path_pose=(gpc.path[idx0]
                                        if idx0 < len(gpc.path) else None),
                             path_points=local_pts,
                             speed_mps=est_speed)

    # A lead that is not merely slow but PARKED is not a following problem,
    # it is a blockage: ACC settles behind it and then neither layer ever
    # changes its mind again. Time how long it has been stopped, and once
    # that is unambiguous authorise the local planner to use a full lane's
    # worth of lateral offset (see local_path_planner.OVERTAKE_OFFSET_M).
    # The corridor check still decides whether there is anywhere to go, so
    # this cannot invent a lane that is not there.
    lane_count = gpc.lane_count_at(idx0)

    # --- may we pass at all? -------------------------------------------
    # Only where the map says there is a second lane going our way. 30.1% of
    # this route has exactly one, and there the answer is always no: the
    # only room to the side is the oncoming lane or the kerb, and the car
    # was climbing the kerb to get past a stopped vehicle.
    room_to_pass = lane_count >= 2

    # --- is this obstruction static or dynamic? ------------------------
    # Static: stopped, and stopped for long enough that it is not simply
    # waiting -- pass it (given room).
    # Dynamic: moving. Following it is the default; passing is worth it only
    # where there is room AND it is meaningfully slower than we may go.
    # Select the current lane in the reference-path coordinate frame.
    # During a lane change also cover the portion of ego still in the old
    # lane, so the switch cannot drop protection under the vehicle body.
    vru_lane_bounds = gpc.own_lane[idx0] if idx0 < len(gpc.own_lane) else None
    if vru_lane_bounds is not None and idx0 < len(gpc.path):
        px, py, ph = gpc.path[idx0]
        ego_lat = -(ego.x - px) * math.sin(ph) + (ego.y - py) * math.cos(ph)
        centres = [0.0]
        if idx0 < len(gpc.adjacent):
            centres.extend(c for c in gpc.adjacent[idx0] if c is not None)
        centre = min(centres, key=lambda c: abs(ego_lat - c))
        lane_l, lane_r = vru_lane_bounds
        vru_lane_bounds = (max(lane_l + centre, ego_lat + EGO_WIDTH_M / 2.0),
                           min(lane_r + centre, ego_lat - EGO_WIDTH_M / 2.0))
    # Evaluate pedestrian yielding before authorising a new lateral manoeuvre.
    crossing_exempt_ids = {key[0] for key, observation in gpc.crosswalk_stationary_tracks.items()
                           if frame.t_recv-observation["since"] >= 4.0}
    stationary_release_ids = {
        o["id"] for o in live_objects
        if o.get("id") in gpc.vru_stationary_tracks
        and frame.t_recv-gpc.vru_stationary_tracks[o["id"]]["since"] >= 4.0
        and ("road_crossing", o["id"]) in gpc.vru_cleared_at
        and not any(on_crosswalk(o, cw, CROSSWALK_MARGIN_M) for cw in gpc.crosswalks)}
    vru_accel, gpc.vru_yield_ids, vru_dist = vru_override(
        frame, live_objects, est_speed, gpc.vru_yield_ids,
        gpc.road_edges_at(idx0), gpc.vru_cleared_at,
        crosswalks=gpc.crosswalks,
        path_pose=(gpc.path[idx0] if idx0 < len(gpc.path) else None),
        lane_bounds=vru_lane_bounds,
        stop_line_distance=tl_dist, grade=grade,
        crossing_exempt_ids=crossing_exempt_ids, clearance_path=local_pts,
        stationary_release_ids=stationary_release_ids,
        path_points=[(ego.x, ego.y)] + list(gpc.path[idx0:idx0+80]),
        reserve_pass_space=(room_to_pass and idx0 < len(gpc.change_ok)
                            and gpc.change_ok[idx0]))
    tl_holding = tl_reason in ("BRAKING", "HOLDING", "AT_STOP_LINE", "APPROACHING")
    route_maneuver = next((
        mv for mv in gpc.maneuvers
        if mv.end_idx >= idx0 and
        (mv.start_idx <= idx0 or math.hypot(gpc.path[mv.start_idx][0]-ego.x,
                                            gpc.path[mv.start_idx][1]-ego.y) < LOCAL_WINDOW_M)), None)
    route_maneuver_near = route_maneuver is not None
    signal_go = (frame.traffic_light.state in (3, 4, 5)
                 and tl_dist is not None and 0.0 < tl_dist <= TL_BRAKE_DISTANCE_M)
    if signal_go:
        if gpc._go_signal_id != frame.traffic_light.id:
            gpc._go_signal_id = frame.traffic_light.id
            gpc._go_signal_since = frame.t_recv
    else:
        gpc._go_signal_id = None
        gpc._go_signal_since = None

    # A queue leader at red is not a parked obstruction. Once the same
    # signal has allowed travel for five seconds, permit a tightly gated
    # bypass only if the lane in the route's turn direction exists and the
    # road immediately beyond the leader is not itself queued.
    intersection_bypass = False
    route_turn_lane_exists = False
    if route_maneuver is not None and route_maneuver.kind == "TURN":
        route_turn_lane_exists = (
            (route_maneuver.direction == "LEFT" and _adj_l is not None)
            or (route_maneuver.direction == "RIGHT" and _adj_r is not None))
    if (signal_go and gpc._go_signal_since is not None
            and frame.t_recv-gpc._go_signal_since >= OVERTAKE_HOLD_S
            and lead is not None and lead.get("speed", 0.0) < OVERTAKE_LEAD_SPEED_MPS
            and route_maneuver is not None and route_maneuver.kind == "TURN"
            and idx0 < len(gpc.adjacent)):
        leader = next((o for o in live_objects if o.get("id") == lead.get("id")), None)
        front_open = leader is not None
        if leader is not None and idx0 < len(gpc.path):
            px, py, ph = gpc.path[idx0]
            nx, ny = -math.sin(ph), math.cos(ph)
            leader_fwd = ((leader["x"]-ego.x)*math.cos(ph)
                          +(leader["y"]-ego.y)*math.sin(ph))
            for o in live_objects:
                if o.get("id") == leader.get("id") or o.get("kind") != "vehicle":
                    continue
                ofwd = ((o["x"]-ego.x)*math.cos(ph)+(o["y"]-ego.y)*math.sin(ph))
                olat = ((o["x"]-px)*nx+(o["y"]-py)*ny)
                if (leader_fwd < ofwd < leader_fwd+15.0
                        and idx0 < len(gpc.own_lane)
                        and gpc.own_lane[idx0][1]-o.get("width",2.0)/2.0
                            <= olat <= gpc.own_lane[idx0][0]+o.get("width",2.0)/2.0):
                    front_open = False
                    break
        intersection_bypass = route_turn_lane_exists and front_open
    # A stationary VRU can use the normal stopped-obstruction pass gate.
    # Keep all other pedestrians and crossing situations as blockers.
    static_vru = None
    for o in live_objects:
        if (o.get("id") not in gpc.vru_yield_ids or not is_vru_shape(o)
                or abs(o.get("speed", 0.0)) > 0.05):
            continue
        if (o.get("id") not in crossing_exempt_ids
                and any(on_crosswalk(o, cw, CROSSWALK_MARGIN_M) for cw in gpc.crosswalks)):
            continue
        fwd, _ = _world_to_ego(o["x"] - ego.x, o["y"] - ego.y, ego.heading)
        if fwd > 0.0 and (static_vru is None or fwd < static_vru[0]):
            static_vru = (fwd, o)
    pass_lead = lead
    other_vru_accel = vru_accel
    if static_vru is not None and lead is None:
        fwd, candidate = static_vru
        pass_lead = {"id": candidate["id"], "speed": abs(candidate.get("speed", 0.0)),
                     "gap": max(0.0, fwd - EGO_FRONT_OVERHANG_M - candidate.get("length", 0.6) / 2.0)}
        other_vru_accel, _, _ = vru_override(
            frame, [o for o in live_objects if o.get("id") != candidate["id"]],
            est_speed, gpc.vru_yield_ids - {candidate["id"]},
            gpc.road_edges_at(idx0), dict(gpc.vru_cleared_at), crosswalks=gpc.crosswalks,
            path_pose=gpc.path[idx0], lane_bounds=vru_lane_bounds,
            stop_line_distance=tl_dist, grade=grade,
            crossing_exempt_ids=crossing_exempt_ids, clearance_path=local_pts,
            stationary_release_ids=stationary_release_ids,
            path_points=[(ego.x, ego.y)] + list(gpc.path[idx0:idx0+80]))
    # Stationary props can block the path just like a stopped vehicle.
    # Previously they never supplied a pass candidate, so the wide planner
    # remained unreachable even after every ordinary candidate failed.
    if pass_lead is None and local_conflict is not None:
        px, py, ph = gpc.path[idx0]
        prop_candidates = []
        for o in live_objects:
            if o.get("kind") != "cone_or_prop" or abs(o.get("speed",0.0)) > 0.05:
                continue
            fwd, lat = _world_to_ego(o["x"]-ego.x, o["y"]-ego.y, ph)
            extent = max(o.get("width",0.3),o.get("length",0.3))/2.0
            if 0 < fwd < LOCAL_WINDOW_M and abs(lat) < EGO_WIDTH_M/2.0+extent+LOCAL_MARGIN_TIGHT_M:
                prop_candidates.append((fwd,o,extent))
        if prop_candidates:
            fwd, candidate, extent = min(prop_candidates,key=lambda item:item[0])
            pass_lead = {"id":candidate["id"],"speed":0.0,
                         "gap":max(0.0,fwd-EGO_FRONT_OVERHANG_M-extent)}

    # A stationary bicycle outside a crosswalk may be a road obstruction,
    # not a pedestrian waiting to cross. It may be passed before a red-light
    # stop only when the pass leaves enough road to settle and brake again.
    # The signal override remains active throughout, so this exception cannot
    # authorise crossing the stop line.
    static_vru_intersection_bypass = False
    if (static_vru is not None and lead is None and tl_holding
            and tl_dist is not None and room_to_pass
            and local_conflict is None):
        vru_fwd, vru_obj = static_vru
        stop_room_after_pass = tl_dist-vru_fwd
        static_vru_intersection_bypass = (
            stop_room_after_pass >= LANE_RETURN_M
            and other_vru_accel is None and _conflict is None)
    blockers = []
    if (static_vru is not None
            and static_vru[1].get("id") in (crossing_exempt_ids | stationary_release_ids)
            and lead is None and room_to_pass and other_vru_accel is None
            and _conflict is None):
        # Permit planning around a confirmed stationary crossing occupant.
        # Signal braking and swept-body collision checks still govern motion.
        static_vru_intersection_bypass = True
    bypass_near_intersection = intersection_bypass or static_vru_intersection_bypass
    if tl_holding and not bypass_near_intersection: blockers.append("signal")
    if other_vru_accel is not None or (static_vru is None and _caution_applied):
        blockers.append("pedestrian")
    if idx0 >= len(gpc.change_ok) or not gpc.change_ok[idx0]:
        blockers.append("solidLine")
    if _conflict is not None: blockers.append("crossingVehicle")
    if route_maneuver_near and not bypass_near_intersection: blockers.append("globalManeuver")
    if not room_to_pass: blockers.append("singleLane")
    static_confirmed = update_overtake_wait(
        gpc, pass_lead, est_speed, frame.t_recv, blockers,
        exec_gap=(VRU_PASS_EXEC_GAP_M if static_vru is not None and lead is None
                  else OVERTAKE_EXEC_GAP_M),
        hold_s=(VRU_OVERTAKE_HOLD_S if static_vru is not None and lead is None
                else OVERTAKE_HOLD_S),
        observed_since=(gpc.vru_stationary_tracks.get(
            static_vru[1].get("id"), {}).get("since")
            if static_vru is not None and lead is None else None))
    if intersection_bypass and lead is not None:
        # The five-second green grace already served as this candidate's
        # stationary confirmation; do not add a second five-second wait.
        gpc.lead_stopped_since = min(gpc.lead_stopped_since or frame.t_recv,
                                     gpc._go_signal_since)
        static_confirmed = (frame.t_recv-gpc.lead_stopped_since >= OVERTAKE_HOLD_S
                            and not blockers)
        gpc.overtake_gate["intersectionBypass"] = True
    if static_vru_intersection_bypass:
        gpc.overtake_gate["staticVruIntersectionBypass"] = True
        gpc.overtake_gate["stopRoomAfterPassM"] = (round(tl_dist-static_vru[0], 2)
                                                     if tl_dist is not None else None)
    gpc.overtake_gate["crosswalkStationaryExemptIds"] = sorted(crossing_exempt_ids)
    # Moving vehicles are followed. No dynamic/stuck bypass of the same
    # close-range, low-speed, five-second eligibility conditions.
    want_overtake = static_confirmed
    gpc.blocked_since = None

    # --- latch ----------------------------------------------------------
    # Re-deciding every tick is why this used to oscillate: the commit made
    # the car move, moving broke the entry condition, the path snapped back,
    # and it stopped again -- measured as three 4.0 s stalls covering 5 m.
    # Once committed, hold until the vehicle is behind us, the room runs
    # out, or the attempt simply takes too long.
    if gpc.overtaking:
        # "Have we passed it?" has to be asked about the VEHICLE, not about
        # whether we can still see it as a lead.
        #
        # The old test was `lead is None and local_conflict is None`. Both of
        # those go true the moment the car moves over: the vehicle leaves the
        # +-1.8 m corridor find_lead_vehicle looks in, and the shifted path
        # stops conflicting with it. So the latch released while the car was
        # still LEVEL with the vehicle -- and releasing it drops the lane
        # shift, which steers the car straight back into the thing it was
        # halfway past. Seen live at road 2810: overlapping vehicle #32 with
        # the local path reporting CLEAR and the event back to TRACKING.
        #
        # Now it is held until the vehicle's own front edge is behind the
        # ego's rear bumper, or it is gone from the object list entirely.
        target = None
        if gpc.overtake_lead_id is not None:
            for o in tracked_objects:
                if o.get("id") == gpc.overtake_lead_id:
                    target = o
                    break
        if target is not None:
            t_fwd, _t_left = _world_to_ego(target["x"] - ego.x, target["y"] - ego.y,
                                           ego.heading)
            past_it = (t_fwd + target.get("length", 4.5) / 2.0
                       < -EGO_REAR_OVERHANG_M - OVERTAKE_CLEAR_BEHIND_M)
        else:
            # nothing to measure against: fall back to the old test, which is
            # right when the obstruction really has gone
            past_it = ((lead is None and local_conflict is None)
                       or (lead is not None and lead["gap"] > OVERTAKE_DYNAMIC_GAP_M))
        expired = (gpc.overtake_since is not None
                   and frame.t_recv - gpc.overtake_since > OVERTAKE_MAX_S)
        # A timeout must not drop the latch while the thing being passed is
        # still sitting there.
        #
        # Dropping it removes the lane shift, so the local path snaps back
        # onto the global line -- which runs through the parked vehicle -- and
        # the planner reports BLOCKED. One tick later want_overtake is true
        # again and the shift returns. The result is a path that flips between
        # the passing line and the blocked line several times a second, which
        # is what "the local path has gone haywire" looks like from the
        # outside. Seen at road 2675: a 13 m bus stopped 2.5 m ahead, a legal
        # lane change available with its centre 2.98 m to the left, and the
        # car sitting still.
        #
        # The timeout exists to stop a pass that is going nowhere. It should
        # restart the attempt, not abandon the manoeuvre while the obstruction
        # is unchanged.
        if expired and target is not None and (target.get("speed", 0.0)
                                               < OVERTAKE_LEAD_SPEED_MPS):
            gpc.overtake_since = frame.t_recv
            expired = False
        # A stop signal blocks NEW passes above, but must not cancel an
        # already committed lateral path. APPROACHING can start 80 m out,
        # even below the signal speed cap. Clearing the latch here re-enables
        # ACC mid-pass and drops the lane target on the following tick when
        # ego is not yet close enough to acquire _lane_hold. Keep the target
        # through the stop; signal, pedestrian and collision braking still
        # apply independently, and the normal completion gates end the pass.
        if past_it or expired or not room_to_pass:
            gpc.overtaking = False
            gpc.overtake_since = None
            gpc.overtake_lead_id = None
    elif want_overtake:
        gpc._committed_shift = None
        gpc.overtaking = True
        gpc.overtake_since = frame.t_recv
        # remember WHAT is being passed, so the latch can be held until it is
        # genuinely behind us
        gpc.overtake_lead_id = pass_lead.get("id") if pass_lead else None
        if gpc.overtake_lead_id is None:
            nearest = None
            for o in live_objects:
                o_fwd, o_left = _world_to_ego(o["x"] - ego.x, o["y"] - ego.y,
                                              ego.heading)
                if o_fwd <= 0.0 or abs(o_left) > 3.0:
                    continue
                if nearest is None or o_fwd < nearest[0]:
                    nearest = (o_fwd, o.get("id"))
            if nearest is not None:
                gpc.overtake_lead_id = nearest[1]

    accel_candidates["acc"] = None
    if lead is not None:
        a_acc = acc_accel(est_speed, lead["gap"], lead["speed"])
        # Do not let ACC hold the car behind the very vehicle it is passing --
        # but only while the pass is actually working.
        #
        # Handing the lead over to "the local planner's clearance check"
        # assumed that check would brake if the pass could not be made. It
        # does not always: local_brake_accel ignores any conflict closer than
        # ALREADY_TOUCHING_M, deliberately, so a car that has ended up
        # overlapping something can drive back out of it. A lead 4.9 m ahead
        # sits inside that window.
        #
        # So with the overtake latched and the planner reporting BLOCKED,
        # ACC was off and the local brake was looking away, and nothing was
        # slowing the car at all. Measured twice in one lap: rolling into
        # vehicle #32 at idx 3117 and vehicle #28 at idx 3875, both to 0.84 m
        # of overlap -- rule 14, a major, twice.
        #
        # The latch now suppresses ACC only while there IS a way past.
        pass_is_working = gpc.overtaking and local_conflict is None
        accel_candidates["acc"] = a_acc if not pass_is_working else None
        if a_acc < accel and not pass_is_working:
            accel = a_acc
            active_event = "ACC_FOLLOW" if lead["speed"] > 0.5 else "ACC_STOPPED_LEAD"

    if gpc.overtaking and active_event in ("NONE", "OBJECT_AVOID_BLOCKED"):
        active_event = "OVERTAKE"
    elif (lead is not None and not gpc.overtaking and lane_count < 2
          and active_event.startswith("ACC")):
        # say WHY it is only following: there is nowhere to go
        active_event = "ACC_SINGLE_LANE"

    # Suppress only the stationary target's yield, only on the actual
    # collision-free path being steered this tick. Movement restores yield.
    pass_vru = next((o for o in live_objects
                     if gpc.overtaking and o.get("id") == gpc.overtake_lead_id
                     and is_vru_shape(o)), None)
    if pass_vru is not None:
        target_speed = min(target_speed, VRU_PASS_SPEED_MPS)
        accel = min(accel, base_speed_command(est_speed, remaining, target_speed, grade))
        accel_candidates["vruPassSpeed"] = base_speed_command(est_speed, remaining, target_speed, grade)
        if (abs(pass_vru.get("speed", 0.0)) <= 0.05
                and (pass_vru.get("id") in crossing_exempt_ids
                     or not any(on_crosswalk(pass_vru, cw, CROSSWALK_MARGIN_M)
                                for cw in gpc.crosswalks))
                and local_conflict is None
                and stationary_vru_path_clear(local_pts, pass_vru)):
            vru_accel, _, _ = vru_override(
                frame, [o for o in live_objects if o.get("id") != pass_vru["id"]],
                est_speed, gpc.vru_yield_ids - {pass_vru["id"]},
                gpc.road_edges_at(idx0), dict(gpc.vru_cleared_at), crosswalks=gpc.crosswalks,
                path_pose=gpc.path[idx0], lane_bounds=vru_lane_bounds,
                stop_line_distance=tl_dist, grade=grade,
                crossing_exempt_ids=crossing_exempt_ids, clearance_path=local_pts,
                stationary_release_ids=stationary_release_ids,
                path_points=[(ego.x, ego.y)] + list(gpc.path[idx0:idx0+80]))
        else:
            vru_accel = ACCEL_MIN

    accel_candidates["pedestrian"] = vru_accel
    gpc.accel_candidates = accel_candidates
    if vru_accel is not None and vru_accel < accel:
        accel = vru_accel
        active_event = "PEDESTRIAN_YIELD"
    if _caution_applied and active_event == "NONE":
        active_event = "VRU_CAUTION"
    if _conflict is not None and active_event in ("NONE", "VRU_CAUTION"):
        active_event = "CROSSING_VEHICLE"
    turn_signal = gpc.signal_planner.update(
        speed_mps=est_speed,
        path=gpc.path,
        cursor=idx0,
        maneuvers=gpc.maneuvers,
        local_path=local_pts,
        local_path_start_idx=idx0,
        # the overtake latch is what distinguishes "moving into the next
        # lane" from "steering around something inside this one"
        lane_change_intent=(gpc.overtaking or gpc._lane_hold is not None or gpc._lane_return is not None),
        ego_pose=(ego.x, ego.y, ego.heading),
        local_plan_available=local_conflict is None,
        now_s=frame.t_recv,
    )

    debug = DebugInfo(
        active_event=active_event,
        target_speed_mps=target_speed,
        lookahead_pt=look_pt,
        nearest_object_dist=nearest_dist,
        path_progress_idx=idx0,
        turn_signal_debug=gpc.signal_planner.debug,
        stalled_s=stalled_s,
        tl_stop_pt=tl_pos,
        # Present bumper-to-line distance in the viewer. The control logic
        # above intentionally keeps using VTD's rear-axle reference.
        tl_dist_m=(None if tl_dist is None else tl_dist-EGO_FRONT_OVERHANG_M),
        tl_reason=tl_reason,
        local_path=[(p[0], p[1]) for p in local_pts],
        local_worst_clearance_m=worst_clearance,
        local_plan_reason=("BLOCKED" if local_conflict is not None
                            else ("AVOIDING" if worst_clearance is not None
                                  else "TRACKING")),
        local_conflict_distance_m=local_conflict,
        grade=grade,
        gravity_accel_mps2=gravity_accel(grade),
        lead_gap_m=(lead["gap"] if lead else None),
        lead_speed_mps=(lead["speed"] if lead else None),
        vru_yield_dist_m=vru_dist,
        overtaking=gpc.overtaking,
    )
    return steer, accel, turn_signal, debug
