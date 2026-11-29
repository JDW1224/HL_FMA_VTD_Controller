#!/usr/bin/env python3
"""Turn a sparse route.csv (seq,x,y) into a dense, drivable GlobalPath polyline
by snapping each point to the HD map and shortest-path routing between
consecutive points over the OpenDRIVE road graph."""
from __future__ import annotations

import csv
import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

from odr_map import EGO_WIDTH_M, EGO_WIDTH_MARGIN_M, OdrMap, relevant_static_objects, object_clearance
from roundabout_detection import roundabout_passes


ROUNDABOUT_CIRCULATION = "ROUNDABOUT_CIRCULATION"
ROUNDABOUT_EXIT = "ROUNDABOUT_EXIT"


@dataclass(frozen=True)
class PathManeuver:
    """A route-derived maneuver interval expressed in dense-path indices."""

    kind: str
    direction: str
    start_idx: int
    end_idx: int
    roundabout_id: Optional[str] = None
    exit_idx: Optional[int] = None


def load_route_csv(path: str) -> List[Tuple[float, float]]:
    pts = []
    with open(path, newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            pts.append((float(row["x"]), float(row["y"])))
    return pts


def _nudge_once(pts: List[Tuple[float, float, float]], objects: List[dict],
                 ego_half_width: float = EGO_WIDTH_M / 2.0, margin: float = 0.3,
                 max_nudge: float = 2.0, blend_m: float = 15.0) -> List[Tuple[float, float, float]]:
    """Push a (x,y,hdg) polyline laterally away from any object (a dict
    with x/y/hdg/width/length -- see odr_map.object_clearance) it comes
    within an unsafe clearance of. Generic over the point list and object
    list, so it's shared by two very different callers: build_global_path
    (the FULL route, once at startup, against real static xodr scenery --
    see odr_map.relevant_static_objects) and controller.build_local_path
    (a short window ahead of the car, every control tick, against live
    frame.objects) -- same clearance math and blending either way, only
    the inputs differ.

    Originally written for the static case only: the lane-level router
    already keeps the path on real driving lanes, so against static
    scenery this is a backstop, not the primary mechanism -- but it's not
    a no-op:
    verified against the current route, it found 5 consecutive points on
    road 72 (the same road with a known lane-width-jump defect) passing
    0.2-1.8m INTO a real curbed traffic island
    (height 27cm) near s~70. Whether that's this map's gore geometry being
    slightly off or the router's lane-center assumption not accounting for
    the island, the effect is the same either way and worth correcting
    rather than leaving for VTD's own collision handling to discover.

    Per conflicting point, pushes directly away from the nearest object's
    true oriented footprint (see odr_map.object_clearance -- NOT a circle,
    which for an elongated object like a curbed island can flag a conflict
    (and push) far past where its real edge is) by just enough to clear it
    (capped at max_nudge so one bad data point can't fling the path any
    real distance), then eases that push in/out over blend_m of real path
    length using the same smoothstep already used elsewhere in this module
    -- an abrupt lateral snap would just trade one kink for another. Points
    ARE allowed to end up needing at least their own individually-computed
    push even after blending (never less)."""
    if not objects or len(pts) < 2:
        return pts
    cell = 15.0
    grid: Dict[Tuple[int, int], List[dict]] = {}
    for o in objects:
        grid.setdefault((int(o["x"] // cell), int(o["y"] // cell)), []).append(o)

    push: List[Optional[Tuple[float, float]]] = [None] * len(pts)
    for i, (x, y, _h) in enumerate(pts):
        cx, cy = int(x // cell), int(y // cell)
        best = None
        for dcx in (-1, 0, 1):
            for dcy in (-1, 0, 1):
                for o in grid.get((cx + dcx, cy + dcy), []):
                    clearance, ux, uy = object_clearance(x, y, o, ego_half_width, margin)
                    if clearance < 0 and (best is None or clearance < best[0]):
                        best = (clearance, ux, uy)
        if best is not None:
            clearance, ux, uy = best
            need = min(-clearance, max_nudge)
            push[i] = (ux * need, uy * need)

    if not any(push):
        return pts

    s = [0.0] * len(pts)
    for i in range(1, len(pts)):
        s[i] = s[i - 1] + math.hypot(pts[i][0] - pts[i - 1][0], pts[i][1] - pts[i - 1][1])

    runs = []
    i = 0
    while i < len(pts):
        if push[i] is None:
            i += 1
            continue
        j = i
        while j + 1 < len(pts) and push[j + 1] is not None:
            j += 1
        runs.append((i, j))
        i = j + 1

    out_dx = [0.0] * len(pts)
    out_dy = [0.0] * len(pts)
    for i0, j0 in runs:
        peak_dx = max((push[k][0] for k in range(i0, j0 + 1)), key=abs)
        peak_dy = max((push[k][1] for k in range(i0, j0 + 1)), key=abs)
        lo = i0
        while lo > 0 and s[i0] - s[lo] < blend_m:
            lo -= 1
        hi = j0
        while hi < len(pts) - 1 and s[hi] - s[j0] < blend_m:
            hi += 1
        for k in range(lo, hi + 1):
            if i0 <= k <= j0:
                ease = 1.0
            elif k < i0:
                ease = (s[k] - s[lo]) / max(1e-6, s[i0] - s[lo])
            else:
                ease = 1.0 - (s[k] - s[j0]) / max(1e-6, s[hi] - s[j0])
            ease = ease * ease * (3.0 - 2.0 * ease)
            dx, dy = peak_dx * ease, peak_dy * ease
            if push[k] is not None:
                # Guarantee at least this point's OWN required push gets
                # through. Comparing dx/dy per AXIS independently (the
                # previous approach) can under-serve a point whenever its
                # own push and the run's peak push point in different
                # directions -- routine for a long hazard chunked into
                # pieces (see OdrMap.offroad_lane_segments), where the
                # nearest chunk, and its orientation, shifts along the run:
                # the two per-axis maxima can combine into a vector that's
                # individually larger on EACH axis yet points enough off
                # this point's own away-from-hazard direction to still
                # leave it in conflict (verified on road 72 s~50-60: a
                # point needing (-0.46, +1.15) ended up pushed (-1.16,
                # +1.15) -- larger on both axes, but the wrong mix of them,
                # and still 0.93m into the hazard). Project the eased
                # vector onto the point's own direction and top up only
                # the shortfall, instead of picking components separately.
                own_dx, own_dy = push[k]
                own_mag = math.hypot(own_dx, own_dy)
                if own_mag > 1e-9:
                    ux, uy = own_dx / own_mag, own_dy / own_mag
                    along = dx * ux + dy * uy
                    if along < own_mag:
                        dx += (own_mag - along) * ux
                        dy += (own_mag - along) * uy
            if math.hypot(dx, dy) > math.hypot(out_dx[k], out_dy[k]):
                out_dx[k], out_dy[k] = dx, dy

    return [(x + out_dx[i], y + out_dy[i], h) for i, (x, y, h) in enumerate(pts)]


def _count_object_conflicts(pts: List[Tuple[float, float, float]], objects: List[dict],
                             ego_half_width: float = EGO_WIDTH_M / 2.0,
                             margin: float = 0.3) -> int:
    """How many path points still sit inside an object footprint.

    Bucketed on the same grid _nudge_once uses. The obvious nested loop is
    12252 points x 4395 objects per call and the iterative nudge calls this
    five times -- 275 s of startup, against 0.1 s for the nudge passes
    themselves."""
    cell = 20.0
    grid: dict = {}
    for o in objects:
        grid.setdefault((int(o["x"] // cell), int(o["y"] // cell)), []).append(o)
    bad = 0
    for x, y, _h in pts:
        cx, cy = int(x // cell), int(y // cell)
        hit = False
        for dcx in (-1, 0, 1):
            for dcy in (-1, 0, 1):
                for o in grid.get((cx + dcx, cy + dcy), ()):
                    clearance, _ux, _uy = object_clearance(x, y, o, ego_half_width, margin)
                    if clearance < 0.0:
                        hit = True
                        break
                if hit:
                    break
            if hit:
                break
        if hit:
            bad += 1
    return bad


def nudge_path_from_objects(pts: List[Tuple[float, float, float]], objects: List[dict],
                             ego_half_width: float = EGO_WIDTH_M / 2.0, margin: float = 0.3,
                             max_nudge: float = 2.0, blend_m: float = 15.0,
                             passes: int = 4) -> List[Tuple[float, float, float]]:
    """_nudge_once, repeated until it stops helping.

    One pass is not a fixed point. Each point is pushed clear of its
    NEAREST object, but the push is then smoothed over blend_m of path
    length, and the smoothing can carry a neighbouring point back into a
    DIFFERENT object -- or a point pushed out of object A lands inside
    object B, which pass one never looked at because A was nearer. On this
    route a single pass left 17 points still inside a footprint; four
    passes leave 8, and passes five onward change nothing, so the loop
    exits on its own rather than at the cap.

    A pass that makes things worse (it can, when a push moves a point into
    a tighter spot) is discarded and the best-so-far returned."""
    best = pts
    prev_bad = _count_object_conflicts(pts, objects, ego_half_width, margin)
    best_bad = prev_bad
    cur = pts
    for _ in range(max(1, passes)):
        if prev_bad == 0:
            break
        cur = _nudge_once(cur, objects, ego_half_width, margin, max_nudge, blend_m)
        bad = _count_object_conflicts(cur, objects, ego_half_width, margin)
        if bad < best_bad:
            best, best_bad = cur, bad
        # Compare against the PREVIOUS pass, not against best-so-far: doing
        # the latter after already updating best_bad made the test
        # `bad >= best_bad` trivially true, so the loop always ran exactly
        # one wasted extra pass before stopping.
        if bad >= prev_bad:
            break
        prev_bad = bad
    return best


# A sideways step this large between 2 m samples is a discontinuity, not
# curvature; the lateral part has to dominate or it is just a segment whose
# length is not a multiple of the sample step (13 such points on roads 1973
# and 2783, all of them straight).
# Used where a road's own width cannot be resolved: wide enough that an
# unresolved road makes the car wait longer for a crossing pedestrian, never
# less.
DEFAULT_ROAD_HALF_WIDTH_M = 12.0
# Judged on the LATERAL component alone, not on the total step.
#
# Roads 1259 and 209 meet with their lanes 2.4 m apart, almost square to the
# direction of travel, so the path steps sideways off the pavement and back
# -- a 92 degree kink followed by a 90 degree one, and the wedge between
# them is not road at all. The total step there is 2.2 m, under the 3.0 m
# this used to require, so the correction never ran.
#
# 1.0 m of sideways movement between 2 m samples cannot come from real
# curvature: even the tightest corner the car can drive (R = 5.65 m) gives
# 0.35 m, and the tightest the map contains gives 0.4 m. Anything above that
# is two pieces of road that do not line up.
JUMP_STEP_M = 2.0
JUMP_LATERAL_M = 1.0
JUMP_BLEND_M = 16.0


def ease_lateral_jumps(pts: List[Tuple[float, float, float]],
                        road_ids: List[str],
                        passes: int = 4) -> List[Tuple[float, float, float]]:
    """Spread any remaining sideways discontinuity over JUMP_BLEND_M.

    Runs AFTER the object nudge, not only inside path sampling. The nudge
    pushes each point away from its own nearest object and then smooths that
    push, but where objects sit close on both sides -- road 1603, whose lane
    geometry is already degenerate and which has scenery 0.28 m off the path
    -- neighbouring points can end up pushed different ways, and a 3.1 m step
    reappears in exactly the place sampling had just been fixed.

    Same rule as OdrMap.sample_lane_route's pass 3, applied to the finished
    polyline so it does not matter which stage produced the step.

    Repeated, because one pass is not enough: correcting the start of a run
    carries the offset to the far end of the blend window, where it can still
    land above the threshold. On road 1603 a single pass took the step from
    3.38 m to 3.08 m -- still 1.98 m of it sideways, still enough to put a
    wheel on the kerb, which is what beached the car there (roll -4.8 deg,
    full throttle and full lock commanded, zero speed). The loop stops as
    soon as a pass changes nothing."""
    out = list(pts)
    for _ in range(max(1, passes)):
        out, moved = _ease_lateral_jumps_once(out, road_ids)
        if not moved:
            break
    return out


def _ease_lateral_jumps_once(pts, road_ids):
    out = list(pts)
    moved = False
    i = 1
    while i < len(out):
        dx = out[i][0] - out[i - 1][0]
        dy = out[i][1] - out[i - 1][1]
        if math.hypot(dx, dy) <= JUMP_STEP_M:
            i += 1
            continue
        ph = out[i - 1][2]
        nx, ny = -math.sin(ph), math.cos(ph)
        if abs(dx * nx + dy * ny) <= JUMP_LATERAL_M:
            i += 1
            continue
        rid = road_ids[i] if i < len(road_ids) else None
        # correct toward the point we came from, decaying to nothing
        cx = out[i - 1][0] - out[i][0]
        cy = out[i - 1][1] - out[i][1]
        j, run = i, 0.0
        while (j + 1 < len(out) and run < JUMP_BLEND_M
               and (rid is None or (j < len(road_ids) and road_ids[j] == rid))):
            run += math.hypot(out[j + 1][0] - out[j][0], out[j + 1][1] - out[j][1])
            j += 1
        span = max(1, j - i)
        for k in range(i, j):
            f = (k - i + 1) / span
            ease = f * f * (3.0 - 2.0 * f)
            w = 1.0 - ease
            out[k] = (out[k][0] + cx * w, out[k][1] + cy * w, out[k][2])
        moved = True
        i = j
    return out, moved


def _lane_change_direction(m: OdrMap, segment: Tuple[str, float, float, int, int],
                            blend_window: Tuple[int, int, int],
                            min_lateral_shift_m: float = 1.2) -> Optional[str]:
    """Return the driver-relative side ("LEFT"/"RIGHT") of a map-planned
    lane change, by comparing the from/to lane's actual world positions
    (via chained_lane_id, so this is correct even where this map renumbers
    lanes across a section boundary) at the blend window's own midpoint.

    ``None`` means that the transition is a lane-id/section bookkeeping
    change, not a physical move into a neighboring lane.
    """
    road_id, s_from, s_to, lane_from, lane_to = segment
    n, first_k, last_k = blend_window
    mid_k = (first_k + last_k) / 2.0
    s_mid = s_from + (s_to - s_from) * (mid_k / n)
    road = m.roads[road_id]
    lane_from_mid = road.chained_lane_id(s_from, lane_from, s_mid)
    lane_to_mid = road.chained_lane_id(s_to, lane_to, s_mid)
    if lane_from_mid == lane_to_mid:
        return None
    from_x, from_y, heading = road.point_at(s_mid, lane_from_mid)
    to_x, to_y, _ = road.point_at(s_mid, lane_to_mid)
    if s_to < s_from:
        heading += math.pi
    dx, dy = to_x - from_x, to_y - from_y
    lateral_left_m = -dx * math.sin(heading) + dy * math.cos(heading)
    if abs(lateral_left_m) < min_lateral_shift_m:
        return None
    return "LEFT" if lateral_left_m >= 0.0 else "RIGHT"


# How far before a lane change the indicator should already be on.
# Three seconds at 30 km/h.
LANE_CHANGE_SIGNAL_LEAD_M = 25.0


def _lane_change_maneuvers(m: OdrMap, segs: List[Tuple[str, float, float, int, int]],
                            step: float, path: Optional[List[Tuple[float, float, float]]] = None,
                            max_net_heading_deg: float = 15.0) -> List[PathManeuver]:
    """Preserve each actual legal lane-change blend (OdrMap.
    lane_change_blend_window) as a dense-path index interval, so the turn
    signal can be tied to a real, map-planned lane change rather than
    re-deriving "is this a lane change" from path geometry alone."""
    maneuvers = []
    raw_start_idx = 0
    for segment in segs:
        road_id, s_from, s_to, lane_from, lane_to = segment
        n = max(1, int(abs(s_to - s_from) / step))
        blend_window = m.lane_change_blend_window(road_id, s_from, s_to, lane_from, lane_to, step)
        if blend_window is not None:
            _window_n, first_k, last_k = blend_window
            if last_k > first_k:
                direction = _lane_change_direction(m, segment, blend_window)
                start_idx = raw_start_idx + first_k
                end_idx = raw_start_idx + last_k
                is_straight_enough = True
                if path is not None and end_idx < len(path):
                    heading_delta = math.atan2(
                        math.sin(_path_heading(path, end_idx) - _path_heading(path, start_idx)),
                        math.cos(_path_heading(path, end_idx) - _path_heading(path, start_idx)),
                    )
                    is_straight_enough = abs(math.degrees(heading_delta)) <= max_net_heading_deg
                if direction is not None and is_straight_enough:
                    maneuvers.append(PathManeuver(
                        kind="LANE_CHANGE",
                        direction=direction,
                        start_idx=start_idx,
                        end_idx=end_idx,
                    ))
        raw_start_idx += n + 1
    # Anything the blend window missed.
    #
    # The maneuvers above come from OdrMap.lane_change_blend_window, which
    # finds where a change is legal and physically blendable. It returns
    # nothing for six of this route's 35 same-road lane transitions -- road
    # 418's 3 -> 4 among them -- and with no maneuver the indicator falls
    # back on a detector watching the plan move sideways, which on a curve
    # cannot tell a lane change from the road bending. Those six went
    # unsignalled.
    #
    # A lane id that changes while the road id does not IS a lane change,
    # whatever the blend window made of it, and it is owed a signal. The
    # window is placed by hand here: back far enough to light the lamp
    # before the movement starts, forward to where the change completes.
    lane_ids = _lane_per_point(segs, step)
    road_ids = _road_id_per_point(segs, step)
    covered = [(mv.start_idx, mv.end_idx) for mv in maneuvers]
    for i in range(1, min(len(lane_ids), len(road_ids))):
        if lane_ids[i] is None or lane_ids[i - 1] is None:
            continue
        if lane_ids[i] == lane_ids[i - 1] or road_ids[i] != road_ids[i - 1]:
            continue
        if any(a - 40 <= i <= b + 40 for a, b in covered):
            continue
        span = max(1, int(round(LANE_CHANGE_SIGNAL_LEAD_M / max(step, 0.1))))
        start_i = max(0, i - span)
        end_i = min(len(lane_ids) - 1, i + span // 2)
        direction = None
        if path is not None and end_i < len(path):
            ax, ay, ah = path[start_i]
            nx, ny = -math.sin(ah), math.cos(ah)
            lat = (path[end_i][0] - ax) * nx + (path[end_i][1] - ay) * ny
            direction = "LEFT" if lat >= 0.0 else "RIGHT"
        maneuvers.append(PathManeuver(
            kind="LANE_CHANGE",
            direction=direction or "LEFT",
            start_idx=start_i,
            end_idx=end_i,
        ))
        covered.append((start_i, end_i))

    return maneuvers


def _missing_dense_lane_changes(
    path: List[Tuple[float, float, float]],
    road_ids: Sequence[str],
    lanes: Sequence[int],
    existing: Sequence[PathManeuver],
    step: float,
) -> List[PathManeuver]:
    """Recover lane transitions at the last sample before a connector.

    Segment-based detection can lose a same-road lane change when the next
    sample starts a junction road. On v10 road 429 this hid lane 1 -> 2 at
    idx 111, so the indicator waited for the junction turn instead of coming
    on while entering the left-turn-only lane.
    """
    recovered: List[PathManeuver] = []
    limit = min(len(path), len(road_ids), len(lanes))
    lead_points = max(1, int(round(LANE_CHANGE_SIGNAL_LEAD_M / max(step, 0.1))))
    for index in range(1, limit):
        if road_ids[index] != road_ids[index - 1] or lanes[index] == lanes[index - 1]:
            continue
        if any(mv.kind == "LANE_CHANGE" and mv.start_idx <= index <= mv.end_idx
               for mv in existing):
            continue
        start = max(0, index - lead_points)
        base = max(0, start - 1)
        bx, by, bh = path[base]
        ex, ey, _ = path[index]
        lateral = -(ex - bx) * math.sin(bh) + (ey - by) * math.cos(bh)
        direction = "LEFT" if lateral >= 0.0 else "RIGHT"
        recovered.append(PathManeuver(
            kind="LANE_CHANGE", direction=direction,
            start_idx=start, end_idx=index,
        ))
    return recovered


def _segment_sample_spans(segs: List[Tuple[str, float, float, int, int]],
                          step: float) -> List[Tuple[int, int, Tuple[str, float, float, int, int]]]:
    """Map every lane-route segment to its inclusive dense-path index span."""
    spans = []
    start_idx = 0
    for segment in segs:
        _road_id, s_from, s_to, _lane_from, _lane_to = segment
        n = max(1, int(abs(s_to - s_from) / step))
        spans.append((start_idx, start_idx + n, segment))
        start_idx += n + 1
    return spans


def _path_heading(path: List[Tuple[float, float, float]], index: int) -> float:
    """Travel heading from the ordered dense path, independent of lane sign."""
    x, y, _ = path[index]
    before = index - 1
    while before >= 0 and math.hypot(x - path[before][0], y - path[before][1]) < 1e-3:
        before -= 1
    after = index + 1
    while after < len(path) and math.hypot(path[after][0] - x, path[after][1] - y) < 1e-3:
        after += 1
    if before >= 0 and after < len(path):
        return math.atan2(path[after][1] - path[before][1], path[after][0] - path[before][0])
    if after < len(path):
        return math.atan2(path[after][1] - y, path[after][0] - x)
    if before >= 0:
        return math.atan2(y - path[before][1], x - path[before][0])
    return 0.0


def _path_index_at_distance(path: List[Tuple[float, float, float]], start_idx: int,
                            distance_m: float, direction: int) -> int:
    """Walk an ordered path forward or backward by at least ``distance_m``."""
    index = start_idx
    covered_m = 0.0
    while 0 <= index + direction < len(path) and covered_m < distance_m:
        next_idx = index + direction
        covered_m += math.hypot(path[next_idx][0] - path[index][0], path[next_idx][1] - path[index][1])
        index = next_idx
    return index


def _path_distance(path: List[Tuple[float, float, float]], start_idx: int, end_idx: int) -> float:
    """Return polyline distance on an inclusive dense-path interval."""
    return sum(
        math.hypot(path[index][0] - path[index - 1][0], path[index][1] - path[index - 1][1])
        for index in range(start_idx + 1, end_idx + 1)
    )


def _heading_sweep(path: List[Tuple[float, float, float]], start_idx: int,
                   end_idx: int) -> Tuple[float, float]:
    """Return signed and absolute accumulated travel-heading changes."""
    previous_heading = _path_heading(path, start_idx)
    signed_sweep = 0.0
    absolute_sweep = 0.0
    for index in range(start_idx + 1, end_idx + 1):
        heading = _path_heading(path, index)
        step = math.atan2(math.sin(heading - previous_heading), math.cos(heading - previous_heading))
        signed_sweep += step
        absolute_sweep += abs(step)
        previous_heading = heading
    return signed_sweep, absolute_sweep


def _junction_groups(m: OdrMap, segs: List[Tuple[str, float, float, int, int]],
                     step: float) -> List[Tuple[int, int, Tuple[str, ...]]]:
    """Return contiguous junction-connector spans and their junction ids."""
    groups: List[Tuple[int, int, Tuple[str, ...]]] = []
    group_start = None
    group_end = None
    group_junction_ids: set[str] = set()
    for start_idx, end_idx, segment in _segment_sample_spans(segs, step):
        junction_id = m.roads[segment[0]].junction
        if junction_id != "-1":
            group_start = start_idx if group_start is None else group_start
            group_end = end_idx
            group_junction_ids.add(junction_id)
        elif group_start is not None and group_end is not None:
            groups.append((group_start, group_end, tuple(sorted(group_junction_ids))))
            group_start = None
            group_end = None
            group_junction_ids.clear()
    if group_start is not None and group_end is not None:
        groups.append((group_start, group_end, tuple(sorted(group_junction_ids))))
    return groups


def _roundabout_maneuvers(m: OdrMap, segs: List[Tuple[str, float, float, int, int]],
                          path: List[Tuple[float, float, float]], step: float,
                          exit_signal_lead_m: float = 10.0) -> List[PathManeuver]:
    """Use complete lane cycles and the selected route's departure from the ring."""
    maneuvers = []
    for traversal in roundabout_passes(m, segs, path, step):
        switch_idx = max(
            traversal.entry_idx + 1,
            traversal.previous_exit_idx,
            _path_index_at_distance(path, traversal.exit_idx, exit_signal_lead_m, -1),
        )
        switch_idx = min(switch_idx, traversal.exit_idx)
        maneuvers.extend((
            PathManeuver(
                kind=ROUNDABOUT_CIRCULATION, direction="LEFT",
                start_idx=traversal.entry_idx, end_idx=switch_idx,
                roundabout_id=traversal.ring_id, exit_idx=traversal.exit_idx,
            ),
            PathManeuver(
                kind=ROUNDABOUT_EXIT, direction="RIGHT",
                start_idx=switch_idx, end_idx=traversal.end_idx,
                roundabout_id=traversal.ring_id, exit_idx=traversal.exit_idx,
            ),
        ))
    return maneuvers


def _junction_offers_a_choice(m: OdrMap, connector_id: str) -> bool:
    """Could we have gone anywhere else, arriving as we did?

    A signal tells other road users which way we picked. Where the junction
    has one connector for the road we arrive on, we picked nothing -- the
    road bends and that is all. Signalling it is noise, and on this route it
    is 14 of the 70 recorded turns, including a 7 m-radius bend on road 797
    whose lane links are -1 to -1.

    Being a junction connector is not the test. Having an alternative is.
    """
    road = m.roads.get(connector_id)
    if road is None:
        return True
    jid = str(getattr(road, "junction", "-1"))
    if jid in ("-1", "None"):
        return True
    junction = m.junctions.get(jid)
    if junction is None:
        return True
    by_incoming: dict = {}
    for c in getattr(junction, "connections", ()) or ():
        inc = (c.get("incoming") if isinstance(c, dict)
               else getattr(c, "incoming_road", None))
        con = (c.get("connecting") if isinstance(c, dict)
               else getattr(c, "connecting_road", None))
        if inc is None or con is None:
            continue
        by_incoming.setdefault(str(inc), set()).add(str(con))
    for _inc, outs in by_incoming.items():
        if str(connector_id) in outs:
            return len(outs) > 1
    return True


def _junction_turn_maneuvers(m: OdrMap, segs: List[Tuple[str, float, float, int, int]],
                             path: List[Tuple[float, float, float]], step: float,
                             min_turn_angle_deg: float = 20.0) -> List[PathManeuver]:
    """Convert non-straight OpenDRIVE junction connector runs into turns."""
    maneuvers = []
    road_ids = _road_id_per_point(segs, step)
    for start_idx, end_idx, _junction_ids in _junction_groups(m, segs, step):
        mid = (start_idx + end_idx) // 2
        if mid < len(road_ids) and not _junction_offers_a_choice(m, road_ids[mid]):
            continue
        entry_idx = _path_index_at_distance(path, start_idx, 8.0, -1)
        exit_idx = _path_index_at_distance(path, end_idx, 8.0, 1)
        heading_delta = math.atan2(
            math.sin(_path_heading(path, exit_idx) - _path_heading(path, entry_idx)),
            math.cos(_path_heading(path, exit_idx) - _path_heading(path, entry_idx)),
        )
        if abs(math.degrees(heading_delta)) < min_turn_angle_deg:
            continue
        maneuvers.append(PathManeuver(
            kind="TURN",
            direction="LEFT" if heading_delta > 0.0 else "RIGHT",
            start_idx=start_idx,
            end_idx=end_idx,
        ))
    return maneuvers


def _road_id_per_point(segs: List[Tuple[str, float, float, int, int]],
                        step: float) -> List[str]:
    """Which road each dense-path point came from, using the same n+1
    points-per-segment arithmetic sample_lane_route itself samples with
    (Pass 2 replaces points 1:1, never changes the count, so the mapping
    holds through it). Lets a caller attach per-road information -- e.g.
    OdrMap.speed_limit_roads -- to the finished path without the path
    itself having to carry road identity in every tuple."""
    ids: List[str] = []
    for rid, s_from, s_to, _lane_from, _lane_to in segs:
        n = max(1, int(abs(s_to - s_from) / step))
        ids.extend([rid] * (n + 1))
    return ids


def _lane_per_point(segs: List[Tuple[str, float, float, int, int]],
                     step: float) -> List[int]:
    """Which lane id each dense-path point travels in, sampled the same way
    as _road_id_per_point. Needed to test the ego's lane against a signal's
    <validity> span (OdrMap.controller_allows_lane); a lane id means
    nothing without its road, so this is always read alongside
    _road_id_per_point."""
    lanes: List[int] = []
    for _rid, s_from, s_to, lane_from, lane_to in segs:
        n = max(1, int(abs(s_to - s_from) / step))
        # A lane-change segment carries two ids. Report the one at the far
        # end: the signal that matters is at the intersection the change
        # was made FOR, not the lane being left.
        lanes.extend([lane_from] * n + [lane_to])
    return lanes


def _road_edges_per_point(m: OdrMap, segs: List[Tuple[str, float, float, int, int]],
                           pts: List[Tuple[float, float, float]],
                           step: float) -> List[Tuple[float, float]]:
    """Signed lateral offset of the CARRIAGEWAY edges from each path point,
    as (left_m, right_m) with left positive.

    Driving lanes only -- where a crosswalk actually spans. It answers "has
    this pedestrian finished crossing", which competition rule 10 makes the
    condition for moving off again (a major violation, -6, to move earlier).

    Not the full paved width. That includes borders and sidewalks and runs
    to 41.7 m on this map, so holding until a pedestrian cleared it would
    mean waiting for them to walk well clear of a road they had already
    finished crossing -- and rule 8 penalises stopping without reason. The
    map's two explicit crosswalk objects are 6.2 m and 6.5 m wide, which is
    the carriageway, not the pavement.

    Falls back to a generous default where the road cannot be resolved, so
    an unknown road makes the car wait longer, never less."""
    out: List[Tuple[float, float]] = []
    k = 0
    for rid, s_from, s_to, _lf, _lt in segs:
        road = m.roads.get(rid)
        n = max(1, int(abs(s_to - s_from) / step))
        for j in range(n + 1):
            i = k + j
            if road is None or i >= len(pts):
                out.append((DEFAULT_ROAD_HALF_WIDTH_M, -DEFAULT_ROAD_HALF_WIDTH_M))
                continue
            s = s_from + (s_to - s_from) * (j / n)
            try:
                ids = [l for l in road.driving_lane_ids(s) if l != 0]
                if not ids:
                    raise ValueError("no driving lanes")
                offs = [road.lane_outer_offset(s, l) for l in ids]
                left_t, right_t = max(offs), min(offs)
                # A carriageway narrower than one lane means the widths went
                # degenerate at this s (this map does that where a lane
                # collapses to 0.02 m). Releasing a pedestrian yield on a
                # zero-width road would let the car move off while they are
                # still in front of it, so fall back to the wide default.
                if left_t - right_t < 2.5:
                    raise ValueError("degenerate carriageway")
                rx, ry, rh = road.xy_hdg(s)
            except Exception:
                out.append((DEFAULT_ROAD_HALF_WIDTH_M, -DEFAULT_ROAD_HALF_WIDTH_M))
                continue
            rnx, rny = -math.sin(rh), math.cos(rh)
            px, py, ph = pts[i]
            pnx, pny = -math.sin(ph), math.cos(ph)
            lx, ly = rx + rnx * left_t, ry + rny * left_t
            qx, qy = rx + rnx * right_t, ry + rny * right_t
            ld = (lx - px) * pnx + (ly - py) * pny
            rd = (qx - px) * pnx + (qy - py) * pny
            out.append((max(ld, rd), min(ld, rd)))
        k += n + 1
    return out


# The gravity feed-forward is a standing command, so a step in the grade is
# a step in the brake pedal. 95 of this route's points change grade by more
# than 3% across a single 2 m sample (the worst is 20.2%), which is an
# <elevationProfile> seam rather than a hill. Averaging over this much path
# keeps every real slope -- they run 18 to 46 m -- while taking the edge off
# a seam.
GRADE_SMOOTH_M = 10.0


def smooth_grades(grades: List[float], pts: List[Tuple[float, float, float]],
                   window_m: float = GRADE_SMOOTH_M) -> List[float]:
    """Moving average of the grade over window_m of path."""
    n = len(grades)
    if n < 3:
        return list(grades)
    ds = [0.0]
    for i in range(1, n):
        ds.append(ds[-1] + math.hypot(pts[i][0]-pts[i-1][0], pts[i][1]-pts[i-1][1]))
    out = [0.0] * n
    lo = hi = 0
    half = window_m / 2.0
    for i in range(n):
        while lo < i and ds[i] - ds[lo] > half:
            lo += 1
        while hi + 1 < n and ds[hi + 1] - ds[i] <= half:
            hi += 1
        out[i] = sum(grades[lo:hi+1]) / max(1, hi - lo + 1)
    return out


def rehead_from_geometry(pts: List[Tuple[float, float, float]]
                          ) -> List[Tuple[float, float, float]]:
    """Recompute every heading from the polyline the points actually form.

    The heading stored with each point comes from the map, through several
    passes that move the points afterwards, and the two drift apart. 316 of
    this route's points (2.6%) ended up carrying a heading that opposes the
    direction their own polyline runs -- mostly single points at a segment
    seam, where the stored heading belongs to one side and the step vector
    to the other.

    That is not a cosmetic mismatch. Everything downstream reads the
    heading: the curvature estimator turns a 180-degree step into a 2.6 m
    radius, so the speed profile slows for a corner that is not there and
    the lookahead collapses to its floor; GlobalPathController's heading
    gate rejects the point outright; and 160 of the 174 points that looked
    too tight for the car to turn were this, not geometry.

    Taking the direction from the geometry makes the mismatch impossible by
    construction. At 2 m sampling the polyline heading is within a degree of
    the map's own lane heading everywhere the two agree already."""
    n = len(pts)
    if n < 2:
        return list(pts)
    out = []
    for i in range(n):
        a = pts[i - 1] if i > 0 else pts[i]
        b = pts[i + 1] if i + 1 < n else pts[i]
        dx, dy = b[0] - a[0], b[1] - a[1]
        if math.hypot(dx, dy) < 1e-9:
            # duplicate points at a road seam: keep whichever neighbour has
            # a real direction rather than inventing one
            out.append(pts[i])
            continue
        out.append((pts[i][0], pts[i][1], math.atan2(dy, dx)))
    return out


def curvature_per_point(pts: List[Tuple[float, float, float]],
                         baseline_m: Optional[float] = None,
                         step: float = 2.0) -> List[float]:
    """Unsigned path curvature (1/m) at each point, over the same baseline
    curve_speed_limits uses. The controller shortens its lookahead where
    this is large -- see GlobalPathController.pure_pursuit_steer."""
    n = len(pts)
    if n == 0:
        return []
    if baseline_m is None:
        # same window curve_speed_limits measures over, so the speed cap and
        # the steering cap are reading the same corner
        baseline_m = CURVATURE_BASELINE_M
    half = max(1, int(round(baseline_m / max(step, 1e-6) / 2.0)))
    out = [0.0] * n
    for i in range(n):
        a, b = max(0, i - half), min(n - 1, i + half)
        if b <= a:
            continue
        dh = (pts[b][2] - pts[a][2] + math.pi) % (2.0 * math.pi) - math.pi
        arc = 0.0
        for k in range(a, b):
            arc += math.hypot(pts[k+1][0]-pts[k][0], pts[k+1][1]-pts[k][1])
        if arc > 1e-6:
            out[i] = abs(dh) / arc
    return out


def _lane_change_legal_per_point(m: OdrMap, segs: List[Tuple[str, float, float, int, int]],
                                  step: float) -> List[bool]:
    """May the car leave its lane here at all?

    Rule 6 scores a lane change over a solid line: one is a minor, two is a
    major. The map records it -- each lane's <roadMark> carries a laneChange
    attribute -- and OdrMap.lane_change_legal_at already reads it for the
    router's benefit. The local avoidance never consulted it, so it would
    swerve across a solid line to get round something.

    True means there is an adjacent lane our way that may legally be entered.
    """
    out: List[bool] = []
    for rid, s_from, s_to, lane_from, _lane_to in segs:
        road = m.roads.get(rid)
        n = max(1, int(abs(s_to - s_from) / step))
        forward = lane_from < 0
        for j in range(n + 1):
            s = s_from + (s_to - s_from) * (j / n)
            ok = False
            if road is not None:
                try:
                    here = road.chained_lane_id(s_from, lane_from, s)
                    ids = [l for l in road.driving_lane_ids(s)
                           if l != 0 and (l < 0) == forward and l != here]
                    for other in ids:
                        if abs(abs(other) - abs(here)) != 1:
                            continue          # not adjacent
                        if road.lane_change_legal_at(s, here, other):
                            ok = True
                            break
                except Exception:
                    ok = False
            out.append(ok)
    return out


def _lane_under(road, s: float, px: float, py: float, sec=None) -> Optional[int]:
    """The driving lane whose own width actually contains the point, or None.

    Beats deriving the lane from the route segment whenever the path has been
    moved since -- by a lane-change blend, an object nudge, or the easing
    passes -- because it asks where the point IS rather than where it was
    planned to be.
    """
    try:
        rx, ry, rh = road.xy_hdg(s)
    except Exception:
        return None
    nx, ny = -math.sin(rh), math.cos(rh)
    t = (px - rx) * nx + (py - ry) * ny
    if sec is None:
        sec = road.lane_section_at(s)
    if sec is None:
        return None
    best, bestd = None, 1e18
    for lid in road.driving_lane_ids(s):
        if lid == 0:
            continue
        try:
            c = road.lane_center_offset(s, lid, sec)
            half = sec.lanes[lid].width_at(s - sec.s) / 2.0
        except Exception:
            continue
        if c - half <= t <= c + half:
            return lid
        d = abs(t - c)
        if d < bestd:
            bestd, best = d, lid
    # not inside any lane (the path can sit a little outside on a nudge):
    # fall back to the nearest one rather than to a stale plan
    return best


def _adjacent_lane_offset_per_point(m: OdrMap,
                                     segs: List[Tuple[str, float, float, int, int]],
                                     pts: List[Tuple[float, float, float]],
                                     step: float) -> List[Tuple[Optional[float], Optional[float]]]:
    """Lateral offset from the path to the CENTRE of the neighbouring lane,
    as (left, right); None on a side with no lane going our way.

    An overtake should move into the next lane, not merely far enough
    sideways to miss what it is passing. Nudging by the minimum leaves
    margins of a few centimetres -- measured at 0.05 m beside a 2.5 m wide
    bus -- and on tight geometry it fails to clear at all. Aiming at the
    lane centre gives the same manoeuvre a real target, and a stable one:
    the offset stops depending on exactly where the obstacle sits.
    """
    out: List[Tuple[Optional[float], Optional[float]]] = []
    k = 0
    for rid, s_from, s_to, lane_from, _lane_to in segs:
        road = m.roads.get(rid)
        n = max(1, int(abs(s_to - s_from) / step))
        forward = lane_from < 0
        for j in range(n + 1):
            i2 = k + j
            if road is None or i2 >= len(pts):
                out.append((None, None))
                continue
            s = s_from + (s_to - s_from) * (j / n)
            left = right = None
            try:
                sec = road.lane_section_at(s)
                rx, ry, rh = road.xy_hdg(s)
                rnx, rny = -math.sin(rh), math.cos(rh)
                px, py, ph = pts[i2]
                pnx, pny = -math.sin(ph), math.cos(ph)
                # Which lane the PATH is in here, not which lane the segment
                # started in.
                #
                # chained_lane_id answers with the segment's lane_from, which
                # is wrong for the whole length of a lane-change blend -- and
                # a blend is exactly where an overtake is most likely to be
                # asked about. On road 72 at idx 137, mid-blend from -3 to -4,
                # the path was already sitting on lane -4's centre while this
                # still called it lane -3: it then offered "the lane to the
                # right" at -0.28 m, which is the lane the car is already in,
                # and "the lane to the left" at +5.72 m, which is two lanes
                # over. An overtake took the +5.72 m and drew the local path
                # as a V across the carriageway.
                here = _lane_under(road, s, px, py, sec)
                if here is None:
                    here = road.chained_lane_id(s_from, lane_from, s)
                for other in road.driving_lane_ids(s):
                    if other == 0 or (other < 0) != forward:
                        continue
                    if abs(abs(other) - abs(here)) != 1:
                        continue
                    t = road.lane_center_offset(s, other, sec)
                    qx, qy = rx + rnx * t, ry + rny * t
                    d = (qx - px) * pnx + (qy - py) * pny
                    if d > 0:
                        left = d if left is None else max(left, d)
                    else:
                        right = d if right is None else min(right, d)
            except Exception:
                pass
            out.append((left, right))
        k += n + 1
    return out


def _own_lane_bounds_per_point(m: OdrMap, segs: List[Tuple[str, float, float, int, int]],
                                pts: List[Tuple[float, float, float]],
                                step: float) -> List[Tuple[float, float]]:
    """(left, right) offsets of the ego's OWN lane only -- the limit where
    the boundary beside it is solid."""
    out: List[Tuple[float, float]] = []
    k = 0
    for rid, s_from, s_to, lane_from, _lane_to in segs:
        road = m.roads.get(rid)
        n = max(1, int(abs(s_to - s_from) / step))
        for j in range(n + 1):
            i2 = k + j
            if road is None or i2 >= len(pts):
                out.append((1.5, -1.5))
                continue
            s = s_from + (s_to - s_from) * (j / n)
            try:
                sec = road.lane_section_at(s)
                px0, py0, _ph0 = pts[i2]
                # the lane the path is actually in, not the one the segment
                # started in -- see _lane_under. Using the segment's lane made
                # the bounds describe the lane being left for the whole length
                # of a lane-change blend, and those same bounds are what an
                # overtake is allowed to move within.
                here = _lane_under(road, s, px0, py0, sec)
                if here is None:
                    here = road.chained_lane_id(s_from, lane_from, s)
                ln = sec.lanes.get(here)
                half = ln.width_at(s - sec.s) / 2.0
                centre = road.lane_center_offset(s, here, sec)
                rx, ry, rh = road.xy_hdg(s)
            except Exception:
                out.append((1.5, -1.5))
                continue
            rnx, rny = -math.sin(rh), math.cos(rh)
            px, py, ph = pts[i2]
            pnx, pny = -math.sin(ph), math.cos(ph)
            ds = []
            for t in (centre - half, centre + half):
                qx, qy = rx + rnx * t, ry + rny * t
                ds.append((qx - px) * pnx + (qy - py) * pny)
            out.append((max(ds), min(ds)))
        k += n + 1
    return out


def _own_side_bounds_per_point(m: OdrMap, segs: List[Tuple[str, float, float, int, int]],
                                pts: List[Tuple[float, float, float]],
                                step: float) -> List[Tuple[float, float]]:
    """(left, right) lateral offsets of the lanes on OUR side of the road.

    Not the carriageway, which includes the oncoming lanes: crossing into
    those is rule 4 (0.6 m for 0.6 s is a major), the same severity as
    mounting the kerb. So an avoidance may use the lanes going our way and
    nothing else -- if the only room is on the far side of the centre line,
    there is no room.

    Lane sign gives the direction: negative ids run with increasing s,
    positive against it, and the route's own lane id says which way this
    segment goes.
    """
    out: List[Tuple[float, float]] = []
    k = 0
    for rid, s_from, s_to, lane_from, _lane_to in segs:
        road = m.roads.get(rid)
        n = max(1, int(abs(s_to - s_from) / step))
        forward = lane_from < 0
        for j in range(n + 1):
            i = k + j
            if road is None or i >= len(pts):
                out.append((0.0, 0.0))
                continue
            s = s_from + (s_to - s_from) * (j / n)
            try:
                ids = [l for l in road.driving_lane_ids(s)
                       if l != 0 and (l < 0) == forward]
                if not ids:
                    raise ValueError("no lanes our way")
                offs = [road.lane_outer_offset(s, l) for l in ids]
                # the centre line side is the inner edge of the innermost lane
                inner = min(abs(l) for l in ids)
                sign = -1 if forward else 1
                centre_t = road.lane_offset_at(s)
                left_t, right_t = max(offs + [centre_t]), min(offs + [centre_t])
                rx, ry, rh = road.xy_hdg(s)
            except Exception:
                out.append((0.0, 0.0))
                continue
            rnx, rny = -math.sin(rh), math.cos(rh)
            px, py, ph = pts[i]
            pnx, pny = -math.sin(ph), math.cos(ph)
            lx, ly = rx + rnx * left_t, ry + rny * left_t
            qx, qy = rx + rnx * right_t, ry + rny * right_t
            ld = (lx - px) * pnx + (ly - py) * pny
            rd = (qx - px) * pnx + (qy - py) * pny
            out.append((max(ld, rd), min(ld, rd)))
        k += n + 1
    return out


def _lane_count_per_point(m: OdrMap, segs: List[Tuple[str, float, float, int, int]],
                           step: float) -> List[int]:
    """How many SAME-DIRECTION driving lanes exist at each dense-path point.

    A lane on the far side of the centreline is not somewhere to overtake
    into, so oncoming lanes are excluded by sign: negative ids run with
    increasing s, positive ids against it, and the route's own lane id says
    which way this segment is going.

    30.1% of this route has exactly one lane in its direction. That is what
    tells the controller when passing is not a manoeuvre it may consider at
    all -- without it the avoidance simply steers around the obstruction,
    which on a single-lane road means the oncoming lane or the kerb."""
    counts: List[int] = []
    for rid, s_from, s_to, lane_from, _lane_to in segs:
        road = m.roads.get(rid)
        n = max(1, int(abs(s_to - s_from) / step))
        if road is None:
            counts.extend([1] * (n + 1))
            continue
        forward = lane_from < 0
        for k in range(n + 1):
            s = s_from + (s_to - s_from) * (k / n)
            try:
                ids = [l for l in road.driving_lane_ids(s)
                       if l != 0 and (l < 0) == forward]
            except Exception:
                ids = []
            counts.append(max(1, len(ids)))
    return counts


def _grade_per_point(m: OdrMap, segs: List[Tuple[str, float, float, int, int]],
                     step: float) -> List[float]:
    """Road grade (dz/ds) at each dense-path point, signed in the direction
    of TRAVEL: +0.05 means the ego is climbing a 5% slope there.

    Road.grade_at is defined along increasing s, so a segment the route
    traverses backwards (s_to < s_from, which is every positive-lane-id
    segment) has the sign of its grade flipped -- without that, every
    return leg of the route would read its hills exactly inverted and the
    gravity feed-forward would push the wrong way on both."""
    grades: List[float] = []
    for rid, s_from, s_to, _lane_from, _lane_to in segs:
        road = m.roads.get(rid)
        n = max(1, int(abs(s_to - s_from) / step))
        if road is None:
            grades.extend([0.0] * (n + 1))
            continue
        sign = 1.0 if s_to >= s_from else -1.0
        for k in range(n + 1):
            s = s_from + (s_to - s_from) * (k / n)
            grades.append(sign * road.grade_at(s))
    return grades


# Comfortable lateral acceleration in a corner: ~0.3g. Brisk but not
# aggressive -- the tyre limit is several times this, so the cap is about
# tracking the geometry, not about grip.
# Lateral acceleration the corner speed profile is allowed to plan for.
#
# 3.0 put the plan exactly on the limit for the whole of every corner, which
# leaves the car nothing. Measured through road 2939's R = 6.2 m bend, the
# planned lateral accel sat at 3.00 m/s^2 from entry to exit while the
# steering needed 92% of full lock at the apex; the car left that corner
# 0.59 m wide, against rule 5's 0.5 m major. There is no penalty for taking
# a corner slower -- rule 1 caps speed, it does not require it -- so the
# plan gives up some margin here rather than spending it on the scoreboard.
CURVE_LAT_ACCEL_MPS2 = 2.3
# How hard the approach may decelerate, used to walk the cap BACKWARDS
# along the path so the car is already slow when the corner starts.
CURVE_DECEL_MPS2 = 2.0
# Never propose less than this.
#
# It used to be 20 km/h, on the reasoning that a lower cap would be sampling
# noise. The curvature is measured over CURVATURE_BASELINE_M of path, which
# already rejects that, and the floor was instead overriding real geometry:
# 344 of the 401 path points tighter than R=12 m sat at the floor, and 328
# points (2.7% of the route) were being asked for more lateral acceleration
# than CURVE_LAT_ACCEL_MPS2 allows -- up to 16 m/s^2, which is 1.6 g and
# simply does not happen. The car ran wide instead, which is what rules 3,
# 4 and 5 score.
#
# At 8 km/h nothing on this route exceeds the budget (worst case lands
# exactly on 3.00 m/s^2) and the floor is not even binding -- the tightest
# geometry asks for 8.6 km/h. It costs 1.6 minutes on a 36-minute route,
# and completion time is only a tie-break in the ranking.
CURVE_MIN_SPEED_MPS = 8.0 / 3.6
# Curvature is measured over a window this long rather than between
# adjacent 2 m samples, where heading quantisation alone yields phantom
# radii tight enough to command a near-stop on a straight road.
CURVATURE_BASELINE_M = 10.0


# How far BEFORE a posted zone the car should already be down to its limit.
#
# The limit is recorded per road, so without this the target steps from 60
# to 30 at the exact point the road id changes. curve_speed_limits' backward
# pass does make that step reachable -- 60 to 30 is spread over ~52 m at
# 2 m/s^2 -- but "reachable" only means the car CAN be at 30 by the line if
# it tracks the profile exactly, and a proportional controller never does:
# simulated on this route's first 30 zone it crossed the line at 34.3 km/h
# and stayed over the limit for the next stretch. Starting the zone early
# gives the tracking lag somewhere to happen that is not inside the zone.
ZONE_LEAD_IN_M = 35.0
# ...and aim slightly under the posted number, for the same reason: a target
# set exactly at the limit turns any lag at all into a violation.
#
# Kept at 2. Raising it to 4 was treating the symptom: it slows the car
# everywhere a limit is posted, and the exceedances are not spread evenly
# over the route at all. Five of the six speed findings sit on slopes whose
# median steepness is 14.2%, against 1.3% for the route as a whole -- a
# tenfold concentration. That is a gradient problem to be fixed where the
# gradient is handled, not paid for with two km/h everywhere.
ZONE_MARGIN_MPS = 2.0 / 3.6


# A stretch shorter than this, with the SAME posted limit at both ends, is
# taken to be one continuous zone rather than two.
#
# The limit is read off pavement markings, and pavement markings are not
# painted inside an intersection: the unmarked stretches on this route are
# junction connecting roads (368/815/824, 1139/1145/1182/1244/304,
# 3288/3291/3307 ...), 1268 m of them, sitting between two 30 markings. A
# school zone plainly does not stop at the intersection and resume after it.
#
# Erring long is the cheap direction. Driving at 30 where 60 was allowed is
# not scored at all; rule 2 scores 1 km/h over a protected-zone limit as a
# minor and 5 km/h over as a major.
ZONE_GAP_FILL_M = 300.0


# How close a painted limit has to be to a path point for it to apply.
#
# The per-road lookup misses a zone whose marking sits on a neighbouring
# road id -- the opposite carriageway, or a side road at the same junction.
# 392 m of this route runs within 30 m of a painted 30 while carrying no
# limit at all; at 50 m it is 1358 m, which starts sweeping in roads that
# merely pass nearby, so the radius stays at the tighter end.
ZONE_PROXIMITY_M = 30.0


def apply_zone_proximity(limits: List[float], pts: List[Tuple[float, float, float]],
                          markings: List[Tuple[float, float, float]],
                          radius: float = ZONE_PROXIMITY_M) -> List[float]:
    """Apply a painted limit to every path point near it, whatever road it
    was recorded on. Only ever lowers a limit."""
    if not markings or not pts:
        return list(limits)
    cell = max(radius, 1.0)
    grid: dict = {}
    for mx, my, mv in markings:
        grid.setdefault((int(mx // cell), int(my // cell)), []).append((mx, my, mv))
    out = list(limits)
    r2 = radius * radius
    for i, (px, py, _h) in enumerate(pts):
        cx, cy = int(px // cell), int(py // cell)
        best = None
        for a in (-1, 0, 1):
            for b in (-1, 0, 1):
                for mx, my, mv in grid.get((cx + a, cy + b), ()):
                    if (mx - px) ** 2 + (my - py) ** 2 <= r2:
                        if best is None or mv < best:
                            best = mv
        if best is not None and best < out[i]:
            out[i] = best
    return out


def fill_zone_gaps(limits: List[float], pts: List[Tuple[float, float, float]],
                    default_mps: float,
                    max_gap_m: float = ZONE_GAP_FILL_M) -> List[float]:
    """Carry a posted limit across the unmarked stretches inside a zone."""
    n = len(limits)
    if n < 3:
        return list(limits)
    ds = [0.0]
    for i in range(1, n):
        ds.append(ds[-1] + math.hypot(pts[i][0]-pts[i-1][0], pts[i][1]-pts[i-1][1]))
    out = list(limits)
    i = 0
    while i < n:
        if out[i] >= default_mps - 1e-9:
            i += 1
            continue
        v = out[i]
        # end of this marked run
        j = i
        while j + 1 < n and abs(out[j+1] - v) < 1e-9:
            j += 1
        # next run with the SAME limit, if it starts close enough
        # walk forward over EMPTY points only; a posted limit in between
        # means these are two different zones, not one with a hole in it
        k = j + 1
        while (k < n and ds[k] - ds[j] <= max_gap_m
               and abs(out[k] - v) > 1e-9
               and out[k] >= default_mps - 1e-9):
            k += 1
        if k < n and ds[k] - ds[j] <= max_gap_m and abs(out[k] - v) < 1e-9:
            for q in range(j + 1, k):
                # Only write where there is nothing already.
                #
                # This pass exists because markings are not painted inside an
                # intersection, so an unmarked stretch between two identical
                # zones is one zone. A stretch that carries its OWN posted
                # limit is not unmarked, and is therefore not a gap -- in
                # either direction.
                #
                # It used to say `min(out[q], v)`, which stopped a 50 bridge
                # raising a 30 inside it but allowed the mirror image: road
                # 2806 is posted 50, sits between two 30 zones, and had its
                # own limit written down to 30. The car drove a 50 road at a
                # 28 km/h target.
                #
                # "Untouched unless it is at the default" says both halves at
                # once and needs no rule about which way the write goes.
                if out[q] >= default_mps - 1e-9:
                    out[q] = v
            i = k
        else:
            i = j + 1
    return out


def apply_zone_lead_in(limits: List[float], pts: List[Tuple[float, float, float]],
                        default_mps: float,
                        lead_m: float = ZONE_LEAD_IN_M,
                        margin_mps: float = ZONE_MARGIN_MPS) -> List[float]:
    """Start each posted zone early, and aim under its number.

    A forward-looking running minimum over lead_m of path: every point takes
    the lowest posted limit found within that distance ahead of it, so the
    target is already at the zone's value before the zone begins. The margin
    is applied only where a limit is actually posted -- the default cruise
    speed is a choice, not a legal number, and does not need shaving."""
    n = len(limits)
    if n == 0:
        return []
    out = list(limits)
    j = 0
    run = 0.0
    # two-pointer sweep: j is the far end of the lead-in window from i
    for i in range(n):
        if j < i:
            j, run = i, 0.0
        while j + 1 < n and run < lead_m:
            run += math.hypot(pts[j+1][0]-pts[j][0], pts[j+1][1]-pts[j][1])
            j += 1
        out[i] = min(limits[i:j+1])
        # advance the window start for the next i
        if i + 1 < n:
            run -= math.hypot(pts[i+1][0]-pts[i][0], pts[i+1][1]-pts[i][1])
            run = max(0.0, run)
    # The default is also the conservative cruise ceiling. Posted 50/60
    # roads must not raise a 48 km/h policy target back above that ceiling.
    return [min(default_mps, v - margin_mps if v < default_mps - 1e-9 else v)
            for v in out]


def derate_steep_descents(limits: List[float], grades: List[float],
                           clamp: float, gain: float) -> List[float]:
    """Lower the target where gravity cannot be fully cancelled.

    The feed-forward is clamped at `clamp` so a map artifact cannot command
    a standing brake (see controller.MAX_GRADE_FOR_CONTROL). On the 59
    points of this route steeper than that, the uncancelled part is real
    acceleration the proportional term has to absorb as speed error --
    1.25 m/s^2 at the steepest -25.5%, which settles as 1.8 km/h over the
    limit. Rule 1 allows 1 km/h.

    Rather than raise the clamp and take the harsh braking back, take the
    known residual off the target: the controller then arrives at the limit
    instead of above it, and still brakes only as much as it needs to."""
    out = list(limits)
    for i, g in enumerate(grades):
        if g >= -clamp:
            continue
        residual = 9.81 * math.sin(math.atan(-g)) - 9.81 * math.sin(math.atan(clamp))
        if residual > 0.0 and gain > 1e-6:
            out[i] = max(0.0, out[i] - residual / gain)
    return out


def curve_speed_limits(pts: List[Tuple[float, float, float]],
                        base: List[float],
                        step: float = 2.0) -> List[float]:
    """Lower each point's target speed to what its corner geometry allows.

    Without this the controller entered every 90-degree turn at the posted
    limit and pure pursuit could not hold the line -- it cut the corner and
    left the lane. The map carries no curve advisory speeds, so the cap is
    derived: v = sqrt(a_lat / kappa), with kappa estimated from the heading
    change over CURVATURE_BASELINE_M of path.

    The backward pass matters as much as the cap. A cap that applies only
    AT the apex arrives too late to be reachable -- the car would have to
    brake at several g. Walking v^2 = v_next^2 + 2*a*ds backwards turns
    each apex cap into an approach profile the car can actually follow."""
    n = len(pts)
    if n == 0:
        return []
    out = list(base) if len(base) == n else [(base[0] if base else 0.0)] * n
    half = max(1, int(round(CURVATURE_BASELINE_M / max(step, 1e-6) / 2.0)))
    for i in range(n):
        a = max(0, i - half)
        b = min(n - 1, i + half)
        if b <= a:
            continue
        dh = pts[b][2] - pts[a][2]
        dh = (dh + math.pi) % (2.0 * math.pi) - math.pi
        arc = 0.0
        for k in range(a, b):
            arc += math.hypot(pts[k + 1][0] - pts[k][0], pts[k + 1][1] - pts[k][1])
        if arc < 1e-6:
            continue
        kappa = abs(dh) / arc
        if kappa < 1e-6:
            continue
        v = math.sqrt(CURVE_LAT_ACCEL_MPS2 / kappa)
        out[i] = min(out[i], max(CURVE_MIN_SPEED_MPS, v))
    for i in range(n - 2, -1, -1):
        ds = math.hypot(pts[i + 1][0] - pts[i][0], pts[i + 1][1] - pts[i][1])
        reachable = math.sqrt(out[i + 1] ** 2 + 2.0 * CURVE_DECEL_MPS2 * ds)
        out[i] = min(out[i], reachable)
    return out


# A corner is eased sideways inside its own lane when it leaves the steering
# too little room, not merely when it is impossible.
#
# "Can the car turn this?" is the wrong question. Measured live on road
# 2939's R = 6.25 m bend -- comfortably inside the R = 5.65 m the car can
# hold -- the command sat at FULL LOCK for 1.4 s, because holding the curve
# alone needs 92% of the available steering and nothing was left to correct
# the cross-track error with. The car left that corner 0.59 m wide, against
# rule 5's 0.5 m major. Twenty-three corners on this route are like that;
# only seven are actually unturnable.
#
# So the trigger is a fraction of full lock, and the target is a lower one.
# Measured: widening the trigger to 0.75 changed nothing. Every one of the
# 23 low-margin corners was REJECTED because the easing made it tighter, not
# looser -- these are 25-40 m junction connectors where the corner is the
# whole road, and the corridor is only 0.56-1.06 m wider than the car, so
# there is no room to take a wider line. Only two corners on the route have
# room (3.61 m and 2.52 m). The rest have to be answered by slowing down,
# which is a control problem, not a geometry one.
CURVE_EASE_TRIGGER_FRAC = 1.00    # ease only what the steering cannot hold
CURVE_EASE_TARGET_FRAC = 0.65     # and try to bring it under this
# How much of the way to the chord a point moves per pass. Small, because
# the pass runs repeatedly and each move changes its neighbours' curvature.
CURVE_EASE_GAIN = 0.30
CURVE_EASE_PASSES = 80
# Room kept between the eased path and the edge of our own side. Easing a
# corner into the kerb trades one major for another.
CURVE_EASE_KEEP_M = 0.25
# Nothing moves further than this from where the lane centre put it.
CURVE_EASE_MAX_M = 1.20
# How far either side of an offending point the correction is spread. The
# displacement has to go to zero gradually or the easing is itself a kink.
CURVE_EASE_HALO = 8
# Tightest circle the car can hold: wheelbase / tan(max steer), for the
# HyundaiIoniq6_23 VTD uses. Kept here rather than imported from controller
# so path generation does not depend on the control layer.
WHEELBASE_FOR_PATH_M = 2.944
PATH_MIN_TURN_R_M = WHEELBASE_FOR_PATH_M / math.tan(0.48)


def _region_quality(pts, lo, hi, step):
    """(worst curvature, worst heading step) inside [lo, hi).

    Both, because easing a corner can buy curvature with a kink. It did: a
    version judged on curvature alone re-drew idx 376..394, which spans the
    road 1259 -> 209 seam, moved one side of the seam and not the other, and
    left 78 and 90 degree steps in the polyline -- far worse than the tight
    corner it had just relaxed."""
    sub = rehead_from_geometry(list(pts[max(0, lo - 12):hi + 12]))
    if len(sub) < 3:
        return 0.0, 0.0
    worst_step = 0.0
    for a, b in zip(sub, sub[1:]):
        d = abs((b[2] - a[2] + math.pi) % (2.0 * math.pi) - math.pi)
        worst_step = max(worst_step, d)
    return max(curvature_per_point(sub, step=step)), worst_step


def ease_tight_curves(pts: List[Tuple[float, float, float]],
                      bounds: Sequence[Tuple[float, float]],
                      r_min: float,
                      road_ids: Optional[Sequence[str]] = None,
                      step: float = 2.0) -> List[Tuple[float, float, float]]:
    """Relax corners the steering cannot follow, staying inside our own lane.

    The lane centre is not always drivable. Corners on this route ask for a
    radius below the car's own minimum -- R = 4.43 m on road 550, R = 5.40 m
    on road 1259 -- against a limit of 5.65 m at full lock. The car
    understeers through them and runs wide: measured live, 1.00 m off the
    path at idx 387, with the clearance monitor reading 0.02 m to the kerb
    immediately after. Rule 5 scores 0.5 m onto the pavement as a major.

    Each corner is eased on its own and the result is KEPT ONLY IF IT IS
    BETTER. That is not caution, it is what the measurements forced: eased
    globally, this pass fixed road 1259 while making road 2128 tighter
    (5.63 -> 5.35 m) and inventing a new tight point on road 2777, for a net
    of seven unturnable points before and seven after plus two extra heading
    discontinuities. A pass that trades one defect for another has not
    earned its place, so each corner now has to pay for itself.

    Points move only along the original path normal, never along it, so the
    2 m spacing every downstream consumer assumes is preserved and no point
    overtakes its neighbour. Displacement is tapered over a halo, because
    moving only the offending points leaves a step beside each one. Each is
    clamped to our own side of the road less half the car and
    CURVE_EASE_KEEP_M, so the result is legal by construction.

    The halo also stops at a road boundary. A corner sitting near one had
    its halo spill onto the next road, whose points are governed by their own
    lane bounds and did not move with it, leaving 78 and 90 degree steps at
    the seam -- and since the accept test rejects any easing that adds a
    step, one corner near a boundary could veto itself entirely. Confining
    the halo to a single road removes the seam from the problem instead of
    letting it decide the answer.
    """
    n = len(pts)
    if n < 3:
        return list(pts)
    half = EGO_WIDTH_M / 2.0 + CURVE_EASE_KEEP_M
    # curvature the steering can hold at a given fraction of full lock:
    # delta = atan(L * kappa), so kappa = tan(delta) / L
    steer_max = math.atan(WHEELBASE_FOR_PATH_M / r_min)
    limit_k = math.tan(steer_max * CURVE_EASE_TRIGGER_FRAC) / WHEELBASE_FOR_PATH_M
    target_k = math.tan(steer_max * CURVE_EASE_TARGET_FRAC) / WHEELBASE_FOR_PATH_M

    base = rehead_from_geometry(list(pts))
    kap = curvature_per_point(base, step=step)
    runs = []
    for i in range(1, n - 1):
        if kap[i] <= limit_k:
            continue
        if runs and i - runs[-1][1] <= 2 * CURVE_EASE_HALO:
            runs[-1][1] = i
        else:
            runs.append([i, i])
    if not runs:
        return list(pts)

    def same_road_span(a, b):
        """Widest [lo, hi) around the run that stays on one road."""
        lo_i = max(1, a - CURVE_EASE_HALO)
        hi_i = min(n - 1, b + CURVE_EASE_HALO + 1)
        if not road_ids:
            return lo_i, hi_i
        rid = road_ids[a] if a < len(road_ids) else None
        while lo_i < a and (lo_i >= len(road_ids) or road_ids[lo_i] != rid):
            lo_i += 1
        while hi_i > b + 1 and (hi_i - 1 >= len(road_ids)
                                or road_ids[hi_i - 1] != rid):
            hi_i -= 1
        return lo_i, hi_i

    out = [list(q) for q in pts]
    for a, b in runs:
        lo_i, hi_i = same_road_span(a, b)
        if hi_i - lo_i < 3:
            continue
        before, before_step = _region_quality([tuple(q) for q in out], lo_i, hi_i, step)

        trial = [list(q) for q in out]
        offs = {}
        for _ in range(CURVE_EASE_PASSES):
            tk = curvature_per_point(rehead_from_geometry(
                [(q[0], q[1], q[2]) for q in trial]), step=step)
            hot = [i for i in range(lo_i, hi_i) if tk[i] > target_k]
            if not hot:
                break
            w = {}
            for i in hot:
                for j in range(max(lo_i, i - CURVE_EASE_HALO),
                               min(hi_i, i + CURVE_EASE_HALO + 1)):
                    t = 1.0 - abs(j - i) / float(CURVE_EASE_HALO + 1)
                    if t > w.get(j, 0.0):
                        w[j] = t
            moved = False
            for i, wi in w.items():
                mx = (trial[i - 1][0] + trial[i + 1][0]) / 2.0
                my = (trial[i - 1][1] + trial[i + 1][1]) / 2.0
                ox, oy, oh = pts[i]
                nx, ny = -math.sin(oh), math.cos(oh)
                left, right = bounds[i] if i < len(bounds) else (0.0, 0.0)
                blo, bhi = right + half, left - half
                if blo > bhi:                 # lane narrower than the car
                    continue
                blo = max(blo, -CURVE_EASE_MAX_M)
                bhi = min(bhi, CURVE_EASE_MAX_M)
                cur = offs.get(i, 0.0)
                want = (((mx - trial[i][0]) * nx + (my - trial[i][1]) * ny)
                        * CURVE_EASE_GAIN * wi)
                new_off = max(blo, min(bhi, cur + want))
                if abs(new_off - cur) < 1e-4:
                    continue
                offs[i] = new_off
                trial[i] = [ox + nx * new_off, oy + ny * new_off, oh]
                moved = True
            if not moved:
                break

        after, after_step = _region_quality([tuple(q) for q in trial], lo_i, hi_i, step)
        if after < before * 0.98 and after_step <= before_step + 1e-3:
            out = trial
    return [(q[0], q[1], q[2]) for q in out]


# The car is a 4.85 x 1.89 m box, not a point. Its front overhang sweeps
# outside the lane in any tight turn by roughly overhang^2 / 2R -- 0.86 m at
# the 8.4 m radius of road 1601's connector -- and the lane there is 2.9 m
# wide, so a path that is a perfect lane centre still puts a corner on the
# footway. Measured: following the global path exactly, the body was
# 0.56-0.74 m off the driving lanes at five consecutive points there, and
# rule 5 scores 0.5 m as a major.
EGO_FRONT_OVERHANG_FIT_M = 3.808
EGO_REAR_OVERHANG_FIT_M = 1.04
# Only corners matter; on a straight the box tracks the centre line exactly.
# 60 m radius is where overhang^2/2R first reaches about 0.12 m.
# OFF by default, and it must stay off until the surface test underneath it
# is trustworthy.
#
# The pass itself is sound in principle -- the car is a box, the lane centre
# is a line, and on road 1601's 2.9 m connector at R = 8.4 m the body puts a
# corner 0.74 m onto the footway even when the path is followed exactly
# (measured, and validated at 0 false positives on straight sections). What
# is not sound is the fast surface lookup written to make it affordable:
# checked against the slow analytic version on 60 path-centre points, it
# still disagrees on 4 of them, once by 4.76 m. Moving the path on a
# measurement that wrong would be worse than leaving it alone.
#
# It also costs 37 s of a 15 minute competition slot, so it is not something
# to leave running speculatively.
BODY_FIT_ENABLED = False
BODY_FIT_R_M = 60.0
BODY_FIT_PASSES = 60
BODY_FIT_GAIN = 0.35
BODY_FIT_HALO = 6
BODY_FIT_KEEP_M = 0.10
BODY_FIT_MAX_M = 1.20


class _DrivingSurface:
    """Where the driving lanes are, answerable for any world point.

    Every road near the point is asked, not just the nearest one: at a
    junction the connector's own lanes are a thin ribbon across a wide paved
    area, and a corner hanging over the junction is still on tarmac. Asking
    one road called an excursion 3.3 m that was really 0.74 m; asking all of
    them, and only their DRIVING lanes, is the measurement rule 5 is about.
    Validated on straight sections of the route, where it must read zero.

    The index stores SAMPLES, not just which roads are nearby. A first
    version stored road ids and then re-scanned each candidate road end to
    end to find s -- 76 curve evaluations per road per corner, and with four
    corners over a path of twelve thousand points that put four and a half
    minutes on startup. The competition allows fifteen for everything, so
    that alone would have been disqualifying. Keeping (s, x, y) in the cell
    turns the projection into a nearest-sample lookup.
    """

    CELL = 8.0
    SAMPLE_M = 2.0

    def __init__(self, m: OdrMap):
        self.m = m
        self.grid: Dict[Tuple[int, int], list] = {}
        for rid, road in m.roads.items():
            s = 0.0
            while s <= road.length:
                try:
                    x, y, _h = road.xy_hdg(s)
                except Exception:
                    break
                self.grid.setdefault((int(x // self.CELL), int(y // self.CELL)),
                                     []).append((rid, s, x, y))
                s += self.SAMPLE_M
        self._lane_cache: Dict[Tuple[str, int], Optional[Tuple[float, float]]] = {}

    def _edges(self, rid: str, s: float) -> Optional[Tuple[float, float]]:
        """(inner, outer) t of the driving lanes, cached per metre of s."""
        key = (rid, int(s))
        hit = self._lane_cache.get(key, 0)
        if hit != 0:
            return hit
        road = self.m.roads.get(rid)
        out = None
        if road is not None:
            try:
                ids = [l for l in road.driving_lane_ids(s) if l != 0]
                if ids:
                    outs = [road.lane_outer_offset(s, l) for l in ids]
                    out = (min(outs), max(outs))
            except Exception:
                out = None
        self._lane_cache[key] = out
        return out

    def off(self, px: float, py: float) -> float:
        """Metres outside the driving lanes of every road nearby; 0 if on one.

        One sample PER ROAD -- the nearest -- not every sample in the cells.
        Judging each sample on its own let a road's correct sample be
        discarded for being a metre too far along while a neighbouring road's
        happened to qualify, and the point was then measured against the
        wrong reference line: 12% of path-centre points came back 1.0-1.6 m
        off the road when they were exactly on it.
        """
        cx, cy = int(px // self.CELL), int(py // self.CELL)
        nearest: Dict[str, Tuple[float, float]] = {}
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                for (rid, s, sx, sy) in self.grid.get((cx + dx, cy + dy), ()):
                    d = (sx - px) ** 2 + (sy - py) ** 2
                    if d > 400.0:
                        continue
                    prev = nearest.get(rid)
                    if prev is None or d < prev[0]:
                        nearest[rid] = (d, s)
        best = 9e9
        for rid, (_d, s) in nearest.items():
            e = self._edges(rid, s)
            if e is None:
                continue
            road = self.m.roads[rid]
            try:
                rx, ry, rh = road.xy_hdg(s)
            except Exception:
                continue
            nx, ny = -math.sin(rh), math.cos(rh)
            t = (px - rx) * nx + (py - ry) * ny
            lo_e, hi_e = e
            if lo_e <= t <= hi_e:
                return 0.0
            best = min(best, lo_e - t if t < lo_e else t - hi_e)
        return best if best < 9e8 else 0.0


def _body_corners(x, y, h):
    """The four corners of the real footprint at a pose.

    Asymmetric fore and aft: the pose VTD reports is the REAR AXLE, not the
    centre of the car, so the box runs 3.808 m forward of it and 1.04 m back.
    """
    c, s = math.cos(h), math.sin(h)
    hw = EGO_WIDTH_M / 2.0
    return [(x + dx * c - dy * s, y + dx * s + dy * c)
            for dx, dy in ((EGO_FRONT_OVERHANG_FIT_M, hw),
                           (EGO_FRONT_OVERHANG_FIT_M, -hw),
                           (-EGO_REAR_OVERHANG_FIT_M, hw),
                           (-EGO_REAR_OVERHANG_FIT_M, -hw))]


def fit_vehicle_body(m: OdrMap,
                     pts: List[Tuple[float, float, float]],
                     bounds: Sequence[Tuple[float, float]],
                     curvature: Sequence[float],
                     step: float = 2.0) -> List[Tuple[float, float, float]]:
    """Shift the path so the CAR BODY stays on the driving lanes, not just
    the point that represents it.

    Everything before this treats the path as a line. The lane centre is the
    right line for a point and the wrong one for a box: in a tight corner the
    front overhang swings wide and the inside rear cuts in, and on road
    1601's 2.9 m connector there is not room for both -- following the lane
    centre exactly put a corner 0.74 m onto the footway, which rule 5 scores
    as a major.

    Each offending point is solved on its OWN, by scanning offsets and taking
    the one that puts the body furthest onto the road. An earlier version
    pushed a whole neighbourhood in one direction, which cancelled itself out
    wherever adjacent points wanted opposite corrections -- at road 1601 they
    did, one wanting -0.40 m and the next +0.80 m, and nothing moved. The
    per-point answers are then smoothed so the result is still a line a car
    can steer, and clamped to our own side of the road so the cure cannot
    become a centre-line crossing.
    """
    n = len(pts)
    if n < 3 or not BODY_FIT_ENABLED:
        return list(pts)
    surface = _DrivingSurface(m)

    def body_off(x, y, h):
        return max(surface.off(px, py) for (px, py) in _body_corners(x, y, h))

    def shifted(i, off):
        x, y, h = pts[i]
        nx, ny = -math.sin(h), math.cos(h)
        return x + nx * off, y + ny * off, h

    # only corners can put the body off the road; a straight tracks exactly
    hot = []
    for i in range(1, n - 1):
        if curvature[i] <= 1.0 / BODY_FIT_R_M:
            continue
        if body_off(*pts[i]) > 0.0:
            hot.append(i)
    if not hot:
        return list(pts)

    # the best offset for each offending point, judged on its own
    want = {}
    for i in hot:
        left, right = bounds[i] if i < len(bounds) else (0.0, 0.0)
        lo = max(right + BODY_FIT_KEEP_M, -BODY_FIT_MAX_M)
        hi = min(left - BODY_FIT_KEEP_M, BODY_FIT_MAX_M)
        if lo > hi:
            continue
        best_off, best_v = 0.0, body_off(*pts[i])
        o = lo
        while o <= hi + 1e-9:
            v = body_off(*shifted(i, o))
            if v < best_v - 1e-3:
                best_v, best_off = v, o
            o += 0.05
        if best_off != 0.0:
            want[i] = best_off

    if not want:
        print("[path] vehicle body off the driving lanes at %d point(s); no "
              "lateral position inside the lane fixes any of them" % len(hot))
        return list(pts)

    # spread each answer over its neighbours and average, so the path stays a
    # line rather than a set of independent jumps
    acc = [0.0] * n
    wsum = [0.0] * n
    for i, off in want.items():
        for j in range(max(1, i - BODY_FIT_HALO), min(n - 1, i + BODY_FIT_HALO + 1)):
            w = 1.0 - abs(j - i) / float(BODY_FIT_HALO + 1)
            acc[j] += off * w
            wsum[j] += w
    out = [list(q) for q in pts]
    moved = 0
    for j in range(n):
        if wsum[j] <= 0.0:
            continue
        off = acc[j] / wsum[j]
        left, right = bounds[j] if j < len(bounds) else (0.0, 0.0)
        lo = max(right + BODY_FIT_KEEP_M, -BODY_FIT_MAX_M)
        hi = min(left - BODY_FIT_KEEP_M, BODY_FIT_MAX_M)
        if lo > hi:
            continue
        off = max(lo, min(hi, off))
        if abs(off) < 1e-3:
            continue
        x, y, h = pts[j]
        nx, ny = -math.sin(h), math.cos(h)
        out[j] = [x + nx * off, y + ny * off, h]
        moved += 1

    before = sum(1 for i in hot if body_off(*pts[i]) > 0.0)
    after = sum(1 for i in hot if body_off(*tuple(out[i])) > 0.0)
    worst_b = max(body_off(*pts[i]) for i in hot)
    worst_a = max(body_off(*tuple(out[i])) for i in hot)
    print("[path] vehicle body off the driving lanes at %d point(s), worst "
          "%.2f m -> %d point(s), worst %.2f m (%d path points shifted)"
          % (before, worst_b, after, worst_a, moved))
    return [(q[0], q[1], q[2]) for q in out]


# How far the route is carried on PAST the final waypoint.
#
# The route ends on a finish line marked by two cones on a stop line, and the
# run counts as complete only once the REAR AXLE is through it. VTD reports
# the ego pose at the rear axle, so the car has to physically drive past the
# last waypoint -- stopping on it is a did-not-finish.
#
# base_speed_command takes the target speed to zero over the last 8 m of the
# path, so wherever the path ends is where the car stops. Without this the
# route happened to overshoot the final waypoint by 11.75 m because the last
# lane segment ran on, but that is luck, not design: the competition route
# arrives on a USB on the day and may end anywhere in its lane.
# The CSV endpoint can precede the physical finish cones. On v13 the
# 30 m run-out ended about 4 m before them. Use up to 40 m of mapped lane;
# extend_segs_past_finish still clips at the actual road endpoint.
FINISH_RUN_OUT_M = 40.0


def extend_segs_past_finish(m: OdrMap,
                            segs: List[Tuple[str, float, float, int, int]]
                            ) -> List[Tuple[str, float, float, int, int]]:
    """Push the last route segment on past the final waypoint.

    Done at the SEGMENT level, not on the finished polyline: every per-point
    series -- road id, grade, lane, lane count, road edges, curvature, own
    side, change legality, adjacent lane -- is generated from these segments
    with its own point count, so extending the polyline alone would leave all
    of them one run-out shorter than the path and silently misaligned.

    Left alone when the lane simply runs out; inventing geometry past the end
    of a road would be worse than stopping early.
    """
    if not segs:
        return segs
    rid, s_from, s_to, lane_from, lane_to = segs[-1]
    road = m.roads.get(rid)
    if road is None:
        return segs
    forward = s_to >= s_from
    have = (road.length - s_to) if forward else s_to
    if have <= 1.0:
        print("[path] the final lane ends at the last waypoint; no run-out "
              "available past the finish line")
        return segs
    run = min(FINISH_RUN_OUT_M, have)
    new_to = s_to + run if forward else s_to - run
    print("[path] carrying the route %.1f m past the final waypoint so the rear "
          "axle crosses the finish line before the car stops" % run)
    return list(segs[:-1]) + [(rid, s_from, new_to, lane_from, lane_to)]



# How far either side of an off-surface run the correction is feathered out.
# Long enough that the path bends rather than steps; short enough that a
# correction on one road cannot reach across a junction into the next.
SURFACE_PULL_HALO = 6
# Below this there is nothing worth moving, and moving it would only add
# noise to a path several passes have already settled.
SURFACE_PULL_MIN_M = 0.06
# A correction larger than this is not a lane that ran out, it is the path
# being somewhere else entirely -- leave it alone and let it be reported.
SURFACE_PULL_MAX_M = 3.0


def pull_inside_surface(pts, bounds, road_ids, step=2.0,
                        halo=SURFACE_PULL_HALO):
    """Move points that sit outside the driving surface back onto it.

    Where a lane ends, the path has to leave it for one that survives. That
    transition is generated as a blend starting AT the point the lane dies
    (see OdrMap.sample_lane_route pass 2), so its first several metres are
    still on ground the car cannot use: on road 72 the path ran 1.26 m
    outside the driving lanes for six points, and item 5 scored a major
    every lap for it. There are 157 lane-disappearance sites on this map, so
    fixing the one by hand fixes very little.

    A driver merges before the lane runs out. This does the same thing after
    the fact: it finds every point whose BODY would not fit inside the
    surface, works out the smallest lateral move that makes it fit, and
    feathers that move into the neighbours so the path bends into the
    surviving lane instead of stepping into it.

    It is deliberately not a smoothing pass. Points that already fit are
    never touched, so it cannot draw over a map defect the way the Hermite
    bridging did -- it can only ever reduce how far the path is off the
    road.
    """
    n = len(pts)
    if n == 0 or len(bounds) < n:
        return list(pts)
    half = EGO_WIDTH_M / 2.0
    need = [0.0] * n
    for i in range(n):
        left, right = bounds[i]
        if left - right < EGO_WIDTH_M:
            # the surface itself is narrower than the car: the best available
            # answer is the middle of it, not a fit that does not exist
            d = (left + right) / 2.0
        elif right + half > 0.0:
            d = right + half          # off to the right: move left
        elif left - half < 0.0:
            d = left - half           # off to the left: move right
        else:
            continue
        if SURFACE_PULL_MIN_M < abs(d) <= SURFACE_PULL_MAX_M:
            need[i] = d

    if not any(need):
        return list(pts)

    # feather each correction into its neighbours, without crossing a road
    shift = [0.0] * n
    for i, d in enumerate(need):
        if d == 0.0:
            continue
        for k in range(max(0, i - halo), min(n, i + halo + 1)):
            if road_ids and k < len(road_ids) and i < len(road_ids) \
                    and road_ids[k] != road_ids[i]:
                continue
            f = 1.0 - abs(k - i) / float(halo + 1)
            w = f * f * (3.0 - 2.0 * f)
            v = d * w
            if abs(v) > abs(shift[k]):
                shift[k] = v

    out = []
    for i, (x, y, h) in enumerate(pts):
        if shift[i] == 0.0:
            out.append((x, y, h))
            continue
        nx, ny = -math.sin(h), math.cos(h)
        out.append((x + nx * shift[i], y + ny * shift[i], h))
    return out


def build_global_path_with_maneuvers(
    m: OdrMap, waypoints: List[Tuple[float, float]], step: float = 2.0,
) -> Tuple[
    List[Tuple[float, float, float]],
    List[PathManeuver],
    List[str],
    List[float],
    List[int],
    List[int],
    List[Tuple[float, float]],
    List[float],
    List[Tuple[float, float]],
    List[bool],
    List[Tuple[float, float]],
    List[Tuple[Optional[float], Optional[float]]],
]:
    """Build a dense GlobalPath, route-derived maneuver intervals for
    turn-signal planning (see PathManeuver / turn_signal_controller), the
    per-point road id (see _road_id_per_point), the per-point road grade
    signed along travel (see _grade_per_point), and a vehicle-width-safe
    same-direction corridor for local planning.

    Routes at the lane level (OdrMap.lane_route_multi): which lane to use is
    decided by minimizing cost across the WHOLE remaining route, not just the
    next waypoint, so a lane change gets made in advance of a turn several
    waypoints away instead of scrambling at the last road.

    No curve-fitting is applied over map defects -- see HANDOFF.md for why
    interpolation (Hermite-curve gap bridging) was removed: it drew over
    real discontinuities instead of fixing them, and made spotting genuine
    map defects (like road 429's lane-numbering jump) harder, not easier.
    The only correction left is nudge_path_from_objects, a safety nudge
    away from real obstacles, not a smoothing pass. Real-width off-road lane
    strips are NOT handled here -- see sample_lane_route's Pass 2 docstring
    for why keeping the path off one of those belongs in path generation
    itself (freezing the lane-substitution blend's start point) rather
    than a correction bolted on afterward; a first attempt at the latter
    (representing each strip as an avoidance object) fixed nothing there
    while creating two dozen new false conflicts against ordinary curving
    sidewalks map-wide, from approximating a curve with straight chunks."""
    segs = m.lane_route_multi(waypoints)
    segs = extend_segs_past_finish(m, segs)
    dense = m.sample_lane_route(segs, step=step)
    # Nudge, smooth, nudge. Measured against every other ordering on this
    # route: nudge alone leaves 9 object conflicts, 30 kinks and a 2.76 m
    # lateral teleport; smoothing first and nudging after leaves 28 kinks;
    # smoothing after nudging fixes the geometry but pushes 3 points back
    # into scenery (11 conflicts). Re-running a short nudge on the smoothed
    # path settles both -- 6 conflicts, 24 kinks, worst lateral step 2.20 m.
    # A further easing pass after that changes nothing, so the sequence
    # stops here.
    static_objects = relevant_static_objects(m.map_objects)
    point_roads = _road_id_per_point(segs, step)
    dense = nudge_path_from_objects(dense, static_objects, passes=4)
    dense = ease_lateral_jumps(dense, point_roads)
    dense = nudge_path_from_objects(dense, static_objects, passes=2)
    # Corners the steering cannot follow, eased inside our own lane. Needs
    # the lane bounds, which are derived from the path, so they are taken
    # here and recomputed for real at the return -- easing moves a point by
    # under a metre, far too little to change which road section it is on.
    dense = ease_tight_curves(
        dense, _own_side_bounds_per_point(m, segs, dense, step),
        PATH_MIN_TURN_R_M, road_ids=point_roads, step=step)
    # A short nudge again: easing is blind to scenery, and the pass before it
    # is the only thing that keeps the path out of static map objects.
    dense = nudge_path_from_objects(dense, static_objects, passes=1)
    # Everything above keeps the path away from things ON the road. This is
    # the one pass that asks whether the path is on the road at all. Twice,
    # because the bounds are measured relative to the path and move with it;
    # a second look catches what the first one's feathering shifted.
    for _ in range(2):
        moved = pull_inside_surface(
            dense, _own_side_bounds_per_point(m, segs, dense, step),
            point_roads, step=step)
        if moved == dense:
            break
        dense = moved
    # and once more away from scenery, since the pull is blind to it
    dense = nudge_path_from_objects(dense, static_objects, passes=1)
    # Now put the actual car on the line and see whether it fits. Everything
    # above reasons about a point; this is the only pass that reasons about
    # the 4.85 x 1.89 m box that has to follow it.
    dense = fit_vehicle_body(
        m, dense, _own_side_bounds_per_point(m, segs, dense, step),
        curvature_per_point(rehead_from_geometry(dense), step=step), step=step)
    # Carry it past the finish before anything reads the geometry, so every
    # per-point series below covers the run-out too and the arrays stay the
    # same length as the path.
    # Last, once nothing else will move a point again.
    dense = rehead_from_geometry(dense)
    roundabouts = _roundabout_maneuvers(m, segs, dense, step)
    junction_turns = [
        maneuver
        for maneuver in _junction_turn_maneuvers(m, segs, dense, step)
        if not any(
            max(maneuver.start_idx, roundabout.start_idx) <= min(maneuver.end_idx, roundabout.end_idx)
            for roundabout in roundabouts
        )
    ]
    turn_maneuvers = junction_turns + roundabouts
    point_lanes = _lane_per_point(segs, step)
    lane_changes = [
        maneuver
        for maneuver in _lane_change_maneuvers(m, segs, step, dense)
        if not any(
            max(maneuver.start_idx, turn.start_idx) <= min(maneuver.end_idx, turn.end_idx)
            for turn in turn_maneuvers
        )
    ]
    lane_changes.extend(_missing_dense_lane_changes(
        dense, point_roads, point_lanes, lane_changes, step))
    maneuvers = lane_changes + turn_maneuvers
    maneuvers.sort(key=lambda maneuver: maneuver.start_idx)
    return (dense, maneuvers,
            _road_id_per_point(segs, step), smooth_grades(_grade_per_point(m, segs, step), dense),
            point_lanes, _lane_count_per_point(m, segs, step),
            _road_edges_per_point(m, segs, dense, step),
            curvature_per_point(dense, step=step),
            _own_side_bounds_per_point(m, segs, dense, step),
            _lane_change_legal_per_point(m, segs, step),
            _own_lane_bounds_per_point(m, segs, dense, step),
            _adjacent_lane_offset_per_point(m, segs, dense, step))


def build_global_path(m: OdrMap, waypoints: List[Tuple[float, float]],
                       step: float = 2.0) -> List[Tuple[float, float, float]]:
    """Build the dense GlobalPath without exposing maneuver metadata --
    prefer build_global_path_with_maneuvers when a caller needs turn-signal
    planning too, this is kept for callers (the __main__ block below,
    ad-hoc scripts) that only want the polyline."""
    dense = build_global_path_with_maneuvers(m, waypoints, step)[0]
    return dense


def path_length(pts: List[Tuple[float, float, float]]) -> float:
    total = 0.0
    for a, b in zip(pts, pts[1:]):
        total += math.hypot(b[0] - a[0], b[1] - a[1])
    return total


if __name__ == "__main__":
    import sys
    from pathlib import Path
    _data = Path(__file__).parent / "data"
    _default_xodr = _data / "HL_FMA_VTD_LivingLab.xodr"
    _default_route = _data / "route_example.csv"
    if not _default_xodr.exists():
        _default_xodr = "/home/a/VIRES/VTD.2025.2/Runtime/Tools/RodDistro_0925131035_Rod2025.2/DefaultProject/Odr/HL_FMA_VTD_LivingLab.xodr"
        _default_route = "/home/a/Downloads/OneDrive_2026-08-19/route_example.csv"
    xodr = sys.argv[1] if len(sys.argv) > 1 else str(_default_xodr)
    csv_path = sys.argv[2] if len(sys.argv) > 2 else str(_default_route)

    m = OdrMap(xodr)
    wps = load_route_csv(csv_path)
    print(f"loaded {len(wps)} waypoints from {csv_path}")
    dense = build_global_path(m, wps)
    print(f"dense path: {len(dense)} points, length={path_length(dense):.1f}m")
    print("first 3:", dense[:3])
    print("last 3:", dense[-3:])
