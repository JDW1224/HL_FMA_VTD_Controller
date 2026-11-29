"""Stateful turn-signal planning for an ordered dense GlobalPath."""
from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Any, Optional, Sequence


OFF = 0
LEFT = 1
RIGHT = 2

LANE_CHANGE = "LANE_CHANGE"
TURN = "TURN"
ROUNDABOUT_CIRCULATION = "ROUNDABOUT_CIRCULATION"
ROUNDABOUT_EXIT = "ROUNDABOUT_EXIT"


def _wrap_pi(angle: float) -> float:
    """Normalize radians to [-pi, pi]."""
    return (angle + math.pi) % (2.0 * math.pi) - math.pi


def _xy(point: Any) -> tuple[float, float]:
    if hasattr(point, "x"):
        return float(point.x), float(point.y)
    return float(point[0]), float(point[1])


def _maneuver_value(maneuver: Any, name: str, default: Any = None) -> Any:
    if isinstance(maneuver, dict):
        return maneuver.get(name, default)
    return getattr(maneuver, name, default)


@dataclass(frozen=True)
class _ManeuverCandidate:
    kind: str
    direction: str
    start_idx: int
    end_idx: int
    heading_change_deg: float
    source: str
    target_offset_m: Optional[float] = None
    boundary_point: Optional[tuple[float, float]] = None
    boundary_heading: Optional[float] = None

    @property
    def label(self) -> str:
        if self.source == "LOCAL_PATH":
            return f"LOCAL_{self.kind}_{self.direction}"
        return f"{self.kind}_{self.direction}"

    @property
    def signature(self) -> tuple[str, str, int, int]:
        return self.kind, self.direction, self.start_idx, self.end_idx


@dataclass
class TurnSignalDebug:
    signal: int = OFF
    state: str = "OFF"
    active_maneuver: str = "OFF"
    candidate_maneuver: str = "OFF"
    candidate_distance_m: Optional[float] = None
    heading_change_deg: float = 0.0
    candidate_elapsed_s: float = 0.0
    settle_elapsed_s: float = 0.0
    cancel_elapsed_s: float = 0.0
    completion_aligned: bool = False


class PathTurnSignalPlanner:
    """Keep a turn indicator on from a confirmed maneuver to completion.

    The state progresses through ``OFF`` -> ``CANDIDATE_*`` ->
    ``LANE_CHANGE_*``/``TURN_*``/``ROUNDABOUT_CIRCULATION_LEFT``/
    ``ROUNDABOUT_EXIT_RIGHT`` -> ``SETTLING`` -> ``OFF``.  A new direction is
    never substituted while one is active, except for the adjacent, route
    metadata-backed roundabout exit phase.  This prevents brief route seams or
    an opposite turn beyond an intersection from flipping a lit indicator.
    """

    def __init__(
        self,
        *,
        left_value: int = LEFT,
        right_value: int = RIGHT,
        off_value: int = OFF,
        candidate_confirm_duration_s: float = 0.30,
        min_on_duration_s: float = 0.80,
        settle_duration_s: float = 0.70,
        post_maneuver_distance_m: float = 4.0,
        lane_change_lead_min_m: float = 14.0,
        lane_change_lead_speed_gain: float = 1.0,
        lane_change_lead_max_m: float = 28.0,
        local_lane_change_min_lateral_m: float = 0.50,
        local_nudge_max_lateral_m: float = 2.60,
        local_lane_change_excursion_m: float = 2.00,
        local_lane_change_min_span_m: float = 6.0,
        local_lane_change_lead_max_m: float = 24.0,
        turn_lead_min_m: float = 18.0,
        turn_lead_speed_gain: float = 1.2,
        turn_lead_max_m: float = 35.0,
        turn_search_distance_m: float = 80.0,
        turn_min_angle_deg: float = 20.0,
        turn_min_rate_deg_per_m: float = 1.0,
        turn_max_span_m: float = 55.0,
        local_straight_window_m: float = 8.0,
        local_straight_angle_deg: float = 4.0,
        cancel_confirm_duration_s: float = 0.5,
        completion_lateral_tolerance_m: float = 0.25,
        completion_heading_tolerance_deg: float = 3.0,
    ) -> None:
        self.left_value = left_value
        self.right_value = right_value
        self.off_value = off_value
        self.candidate_confirm_duration_s = candidate_confirm_duration_s
        self.min_on_duration_s = min_on_duration_s
        self.settle_duration_s = settle_duration_s
        self.post_maneuver_distance_m = post_maneuver_distance_m
        self.lane_change_lead_min_m = lane_change_lead_min_m
        self.lane_change_lead_speed_gain = lane_change_lead_speed_gain
        self.lane_change_lead_max_m = lane_change_lead_max_m
        self.local_lane_change_min_lateral_m = local_lane_change_min_lateral_m
        # Sideways movement that is NOT a lane change, when nothing says a
        # lane change was intended. The local planner nudges around an
        # obstacle by up to 2.0 m while staying in its own lane, and at the
        # 0.50 m threshold above every one of those was signalled as a lane
        # change -- the indicator came on for a swerve the car was not making
        # a lane change for. A lane is about 3 m here, so anything under this
        # is a nudge unless the controller says otherwise.
        self.local_nudge_max_lateral_m = local_nudge_max_lateral_m
        # How far from the global path the manoeuvre has to END UP before it
        # counts as a lane change, as opposed to how far it travels sideways.
        #
        # From the teammate's fix, and it catches a case the travel test
        # cannot: a correction that swings from one side of the lane to the
        # other -- say -1.2 m to +1.2 m -- moves 2.4 m sideways while never
        # leaving its own lane. Measuring the endpoint instead of the delta
        # tells a lane change from a wobble. Kept independent of intent,
        # because even a committed overtake must actually reach the next lane
        # for the indicator to be telling the truth.
        self.local_lane_change_excursion_m = local_lane_change_excursion_m
        self.local_lane_change_min_span_m = local_lane_change_min_span_m
        self.local_lane_change_lead_max_m = local_lane_change_lead_max_m
        self.turn_lead_min_m = turn_lead_min_m
        self.turn_lead_speed_gain = turn_lead_speed_gain
        self.turn_lead_max_m = turn_lead_max_m
        self.turn_search_distance_m = turn_search_distance_m
        self.turn_min_angle = math.radians(turn_min_angle_deg)
        self.turn_min_rate_deg_per_m = turn_min_rate_deg_per_m
        self.turn_max_span_m = turn_max_span_m
        self.local_straight_window_m = local_straight_window_m
        self.local_straight_angle = math.radians(local_straight_angle_deg)
        self.cancel_confirm_duration_s = cancel_confirm_duration_s
        self.completion_lateral_tolerance_m = completion_lateral_tolerance_m
        self.completion_heading_tolerance = math.radians(completion_heading_tolerance_deg)
        self._cancel_since: Optional[float] = None
        self._ego_pose: Optional[tuple[float, float, float]] = None
        self._last_cursor: Optional[int] = None
        self._last_time: Optional[float] = None

        self.signal = off_value
        self.state = "OFF"
        self._active: Optional[_ManeuverCandidate] = None
        self._pending: Optional[_ManeuverCandidate] = None
        self._pending_since: Optional[float] = None
        self._on_since: Optional[float] = None
        self._settle_since: Optional[float] = None
        self._path_key: Optional[tuple[int, int, float, float, float, float]] = None
        self._path_xy: list[tuple[float, float]] = []
        self._path_s: list[float] = []
        self._path_heading: list[float] = []
        self.debug = TurnSignalDebug(signal=off_value)

    def reset(self) -> None:
        self.signal = self.off_value
        self.state = "OFF"
        self._active = None
        self._pending = None
        self._pending_since = None
        self._on_since = None
        self._settle_since = None
        self._cancel_since = None
        self._last_cursor = None
        self._last_time = None
        self.debug = TurnSignalDebug(signal=self.off_value)

    def update(
        self,
        *,
        speed_mps: float,
        path: Sequence[Any],
        cursor: int,
        maneuvers: Sequence[Any] = (),
        local_path: Optional[Sequence[Any]] = None,
        local_path_start_idx: Optional[int] = None,
        lane_change_intent: bool = False,
        now_s: Optional[float] = None,
        ego_pose: Optional[tuple[float, float, float]] = None,
        local_plan_available: bool = True,
    ) -> int:
        """Return the current indicator command for one controller tick.

        ``cursor`` is the closest/current path point, not the Pure Pursuit
        lookahead point.  ``maneuvers`` may contain the ``PathManeuver``
        records generated by ``route_loader.build_global_path_with_maneuvers``.
        """
        if len(path) < 3:
            self.reset()
            return self.signal

        self._prepare_path_cache(path)
        cursor = max(0, min(int(cursor), len(path) - 1))
        now = time.monotonic() if now_s is None else now_s
        if ((self._last_time is not None and now < self._last_time)
                or (self._last_cursor is not None
                    and self._path_s[self._last_cursor] - self._path_s[cursor] > 10.0)):
            self.reset()
        self._last_cursor = cursor
        self._last_time = now
        self._ego_pose = ego_pose
        if cursor >= len(path) - 2:
            self.reset()
            return self.signal

        route_candidate = self._find_candidate(cursor, max(speed_mps, 0.0), maneuvers)
        local_candidate = self._next_local_lane_change(
            cursor,
            max(speed_mps, 0.0),
            local_path if local_plan_available else None,
            local_path_start_idx,
            lane_change_intent,
        )
        # The executed local curve includes global lane changes too; no
        # overtake-intent latch is needed to recognise a painted crossing.
        boundary_candidate = self._boundary_crossing_candidate(
            cursor, speed_mps,
            local_path if local_plan_available and local_path is not None else path[cursor:])
        candidate = self._select_candidate(route_candidate, local_candidate)
        if boundary_candidate is not None and (candidate is None
                or (candidate.kind == LANE_CHANGE and candidate.source != "LOCAL_PATH")
                or (candidate.kind != LANE_CHANGE
                    and boundary_candidate.start_idx < candidate.start_idx)):
            candidate = boundary_candidate
        if self._active is not None and self._active.source == 'LOCAL_PATH':
            if self._local_plan_supports_active(cursor, local_path, local_path_start_idx, local_plan_available, local_candidate):
                self._cancel_since = None
            else:
                if self._cancel_since is None:
                    self._cancel_since = now
                if now - self._cancel_since >= self.cancel_confirm_duration_s:
                    self.reset()
        if self._active is None:
            self._advance_candidate(candidate, now)
        else:
            self._advance_active(cursor, candidate, now)

        self._update_debug(cursor, candidate, now)
        return self.signal

    def set_lane_boundaries(self, boundaries):
        # Index the same physical white dashed boundaries drawn by the map.
        self._boundary_cells = {}
        for boundary in boundaries:
            if boundary.get("type") != "broken" or boundary.get("color") not in ("white", "standard"):
                continue
            pts = boundary.get("pts", [])
            visible = boundary.get("vis", [True] * len(pts))
            for i, (a, b) in enumerate(zip(pts, pts[1:])):
                if not (visible[i] and visible[i + 1]):
                    continue
                if not 0.01 < math.hypot(b[0]-a[0], b[1]-a[1]) <= 3.0:
                    continue  # no artificial section-seam jump
                for x in range(math.floor(min(a[0], b[0])/10), math.floor(max(a[0], b[0])/10)+1):
                    for y in range(math.floor(min(a[1], b[1])/10), math.floor(max(a[1], b[1])/10)+1):
                        self._boundary_cells.setdefault((x, y), []).append((a, b))

    def _boundary_crossing_candidate(self, cursor, speed, points):
        cells = getattr(self, "_boundary_cells", {})
        if not cells or not points:
            return None
        lead = min(self.lane_change_lead_max_m,
                   self.lane_change_lead_min_m + self.lane_change_lead_speed_gain * max(0.0, speed))
        travelled = 0.0
        for pa, pb in zip(points, points[1:]):
            ax, ay = _xy(pa); bx, by = _xy(pb)
            ux, uy = bx-ax, by-ay
            length = math.hypot(ux, uy)
            if travelled > lead:
                break
            for cx in range(math.floor(min(ax,bx)/10), math.floor(max(ax,bx)/10)+1):
                for cy in range(math.floor(min(ay,by)/10), math.floor(max(ay,by)/10)+1):
                    for a,b in cells.get((cx,cy), ()):
                        vx,vy=b[0]-a[0],b[1]-a[1]
                        den=ux*vy-uy*vx
                        if abs(den)<1e-8:
                            continue
                        wx,wy=a[0]-ax,a[1]-ay
                        t=(wx*vy-wy*vx)/den
                        q=(wx*uy-wy*ux)/den
                        if not (0.0 <= t <= 1.0 and 0.0 <= q <= 1.0):
                            continue
                        # Parallel contact is not crossing. Orient the
                        # boundary with travel to resolve left versus right.
                        if ux*vx+uy*vy < 0:
                            vx,vy=-vx,-vy
                        cross=vx*uy-vy*ux
                        if abs(cross) < 0.02 * max(length*math.hypot(vx,vy),1e-6):
                            continue
                        hit=(ax+t*ux,ay+t*uy)
                        end_search=min(len(self._path_xy),cursor+80)
                        index=min(range(cursor,end_search),key=lambda k: math.hypot(
                            self._path_xy[k][0]-hit[0],self._path_xy[k][1]-hit[1]))
                        return _ManeuverCandidate(
                            kind=LANE_CHANGE, direction="LEFT" if cross>0 else "RIGHT",
                            start_idx=index, end_idx=index,
                            heading_change_deg=0.0, source="ROAD_BOUNDARY",
                            boundary_point=hit, boundary_heading=math.atan2(vy, vx))
            travelled += length
        return None

    def _select_candidate(
        self,
        route_candidate: Optional[_ManeuverCandidate],
        local_candidate: Optional[_ManeuverCandidate],
    ) -> Optional[_ManeuverCandidate]:
        if local_candidate is not None and (
            route_candidate is None or route_candidate.kind == LANE_CHANGE
        ):
            return local_candidate
        return route_candidate or local_candidate

    def _prepare_path_cache(self, path: Sequence[Any]) -> None:
        first_x, first_y = _xy(path[0])
        last_x, last_y = _xy(path[-1])
        key = (id(path), len(path), first_x, first_y, last_x, last_y)
        if key == self._path_key:
            return

        self.reset()

        xy = [_xy(point) for point in path]
        path_s = [0.0]
        for (x0, y0), (x1, y1) in zip(xy, xy[1:]):
            path_s.append(path_s[-1] + math.hypot(x1 - x0, y1 - y0))

        headings = []
        for index, (x, y) in enumerate(xy):
            before = index - 1
            while before >= 0 and math.hypot(x - xy[before][0], y - xy[before][1]) < 1e-3:
                before -= 1
            after = index + 1
            while after < len(xy) and math.hypot(xy[after][0] - x, xy[after][1] - y) < 1e-3:
                after += 1
            if before >= 0 and after < len(xy):
                headings.append(math.atan2(xy[after][1] - xy[before][1], xy[after][0] - xy[before][0]))
            elif after < len(xy):
                headings.append(math.atan2(xy[after][1] - y, xy[after][0] - x))
            elif before >= 0:
                headings.append(math.atan2(y - xy[before][1], x - xy[before][0]))
            else:
                headings.append(0.0)

        self._path_key = key
        self._path_xy = xy
        self._path_s = path_s
        self._path_heading = headings

    def _advance_candidate(self, candidate: Optional[_ManeuverCandidate], now: float) -> None:
        if candidate is None:
            self._clear_pending()
            return
        if self._pending is None or not self._same_candidate(self._pending, candidate):
            self._pending = candidate
            self._pending_since = now
            self.state = f"CANDIDATE_{candidate.label}"
            return
        if self._pending_since is None or now < self._pending_since:
            self._pending_since = now
            return
        if now - self._pending_since >= self.candidate_confirm_duration_s:
            self._activate(candidate, now)

    def _activate(self, candidate: _ManeuverCandidate, now: float) -> None:
        self._active = candidate
        self._pending = None
        self._pending_since = None
        self._on_since = now
        self._settle_since = None
        self._cancel_since = None
        self.signal = self.left_value if candidate.direction == "LEFT" else self.right_value
        self.state = candidate.label

    def _same_candidate(self, pending: _ManeuverCandidate, candidate: _ManeuverCandidate) -> bool:
        if pending.kind != candidate.kind or pending.direction != candidate.direction:
            return False
        if pending.source == "ROUTE_METADATA" or candidate.source == "ROUTE_METADATA":
            return pending.signature == candidate.signature
        intervals_overlap = max(pending.start_idx, candidate.start_idx) <= min(pending.end_idx, candidate.end_idx)
        if intervals_overlap:
            return True
        start_gap_m = abs(self._path_s[pending.start_idx] - self._path_s[candidate.start_idx])
        end_gap_m = abs(self._path_s[pending.end_idx] - self._path_s[candidate.end_idx])
        return start_gap_m <= 8.0 and end_gap_m <= 12.0

    def _advance_active(
        self,
        cursor: int,
        candidate: Optional[_ManeuverCandidate],
        now: float,
    ) -> None:
        if self._active is None:
            return
        if self._should_switch_roundabout_exit(cursor, candidate):
            self._activate(candidate, now)
            return
        if self.state != "SETTLING" and self._maneuver_complete(cursor):
            if (
                candidate is not None
                and not self._same_candidate(self._active, candidate)
            ):
                self.reset()
                self._advance_candidate(candidate, now)
                return
            self.state = "SETTLING"
            self._settle_since = None

        if self.state != "SETTLING":
            return
        if not self._tracking_aligned(cursor):
            self.state = self._active.label
            self._settle_since = None
            return
        if self._active.source == "PATH_GEOMETRY" and self._active.kind == TURN and not self._locally_straight(cursor):
            self._settle_since = None
            return
        if self._settle_since is None or now < self._settle_since:
            self._settle_since = now
            return
        on_elapsed = now - self._on_since if self._on_since is not None else 0.0
        settle_s = 0.25 if self._active.kind == LANE_CHANGE else self.settle_duration_s
        if on_elapsed >= self.min_on_duration_s and now - self._settle_since >= settle_s:
            self.reset()

    def _local_plan_supports_active(self, cursor, local_path, local_start, available, candidate) -> bool:
        active = self._active
        if active is None or active.target_offset_m is None:
            return True
        if not available or local_path is None or local_start is None:
            return False
        if cursor >= active.end_idx and self._tracking_aligned(cursor):
            return True
        if candidate is not None:
            if (candidate.direction != active.direction and cursor < active.end_idx
                    and candidate.start_idx < active.end_idx):
                return False
            if (candidate.direction == active.direction and candidate.target_offset_m is not None
                    and abs(candidate.target_offset_m - active.target_offset_m) <= self.completion_lateral_tolerance_m):
                return True
        target_idx = max(cursor, active.end_idx)
        local_idx = target_idx - local_start
        if not 0 <= local_idx < len(local_path):
            return False
        for index in range(local_idx, len(local_path)):
            global_idx = local_start + index
            if global_idx >= len(self._path_xy):
                break
            point_x, point_y = _xy(local_path[index])
            ref_x, ref_y = self._path_xy[global_idx]
            heading = self._path_heading[global_idx]
            offset = -(point_x - ref_x) * math.sin(heading) + (point_y - ref_y) * math.cos(heading)
            if abs(offset - active.target_offset_m) <= self.completion_lateral_tolerance_m:
                return True
        return False

    def _tracking_aligned(self, cursor: int) -> bool:
        if self._ego_pose is None or self._active is None:
            return self._ego_pose is None
        ego_x, ego_y, ego_heading = self._ego_pose
        if self._active.source == "ROAD_BOUNDARY" and self._active.boundary_point is not None:
            # Once the route has progressed beyond the painted crossing and
            # Ego is tracking the new global lane, the change is complete.
            # OpenDRIVE boundary point order is not guaranteed to follow our
            # travel direction; relying only on its signed side can therefore
            # keep an indicator latched for the rest of the road.
            if cursor >= self._active.start_idx + 2:
                ref_x, ref_y = self._path_xy[cursor]
                ref_heading = self._path_heading[cursor]
                ref_offset = (-(ego_x-ref_x)*math.sin(ref_heading)
                              +(ego_y-ref_y)*math.cos(ref_heading))
                if (abs(ref_offset) <= 0.5
                        and abs(_wrap_pi(ego_heading-ref_heading)) <= math.radians(5.0)):
                    return True
            # Completion is relative to the crossed boundary, not the old
            # global lane. Wait until the entire 1.89 m body is across it.
            bx, by = self._active.boundary_point
            h = self._active.boundary_heading
            lateral = -(ego_x-bx)*math.sin(h)+(ego_y-by)*math.cos(h)
            sign = 1.0 if self._active.direction == "LEFT" else -1.0
            return (sign*lateral >= 1.89/2.0 + 0.15
                    and abs(_wrap_pi(ego_heading-h)) <= math.radians(5.0))
        ref_x, ref_y = self._path_xy[cursor]
        heading = self._path_heading[cursor]
        offset = -(ego_x - ref_x) * math.sin(heading) + (ego_y - ref_y) * math.cos(heading)
        target_offset = self._active.target_offset_m or 0.0
        return (abs(offset - target_offset) <= self.completion_lateral_tolerance_m
                and abs(_wrap_pi(ego_heading - heading)) <= self.completion_heading_tolerance)

    def _should_switch_roundabout_exit(
        self,
        cursor: int,
        candidate: Optional[_ManeuverCandidate],
    ) -> bool:
        active = self._active
        return (
            active is not None
            and active.source == "ROUTE_METADATA"
            and active.kind == ROUNDABOUT_CIRCULATION
            and active.direction == "LEFT"
            and candidate is not None
            and candidate.source == "ROUTE_METADATA"
            and candidate.kind == ROUNDABOUT_EXIT
            and candidate.direction == "RIGHT"
            and candidate.start_idx == active.end_idx
            and cursor >= candidate.start_idx
        )

    def _find_candidate(
        self,
        cursor: int,
        speed_mps: float,
        maneuvers: Sequence[Any],
    ) -> Optional[_ManeuverCandidate]:
        route_maneuver = self._next_route_maneuver(cursor, speed_mps, maneuvers)
        if route_maneuver is not None:
            return route_maneuver
        if maneuvers:
            return None
        return None  # No turn inference from an ordinary road bend.

    def _next_route_maneuver(
        self,
        cursor: int,
        speed_mps: float,
        maneuvers: Sequence[Any],
    ) -> Optional[_ManeuverCandidate]:
        best: Optional[_ManeuverCandidate] = None
        best_distance = float("inf")
        for maneuver in maneuvers:
            kind = _maneuver_value(maneuver, "kind")
            if kind not in (LANE_CHANGE, TURN, ROUNDABOUT_CIRCULATION, ROUNDABOUT_EXIT):
                continue
            direction = _maneuver_value(maneuver, "direction")
            if direction not in ("LEFT", "RIGHT"):
                continue
            try:
                start_idx = int(_maneuver_value(maneuver, "start_idx"))
                end_idx = int(_maneuver_value(maneuver, "end_idx"))
            except (TypeError, ValueError):
                continue
            if start_idx < 0 or end_idx <= start_idx or end_idx >= len(self._path_s) or cursor > end_idx:
                continue
            distance = self._distance_to_index(cursor, start_idx)
            if kind == ROUNDABOUT_EXIT:
                lead_m = 0.0
            elif kind == LANE_CHANGE:
                lead_m = min(
                    self.lane_change_lead_max_m,
                    self.lane_change_lead_min_m + self.lane_change_lead_speed_gain * speed_mps,
                )
            else:
                lead_m = min(
                    self.turn_lead_max_m,
                    self.turn_lead_min_m + self.turn_lead_speed_gain * speed_mps,
                )
            is_current_roundabout_exit = kind == ROUNDABOUT_EXIT and cursor >= start_idx
            is_better_candidate = (
                distance < best_distance
                or (
                    is_current_roundabout_exit
                    and abs(distance - best_distance) <= 1e-6
                )
            )
            if distance > lead_m or not is_better_candidate:
                continue
            heading_change = self._maximum_heading_excursion(start_idx, end_idx)
            best = _ManeuverCandidate(
                kind=kind,
                direction=direction,
                start_idx=start_idx,
                end_idx=end_idx,
                heading_change_deg=heading_change,
                source="ROUTE_METADATA",
            )
            best_distance = distance
        return best

    def _next_geometry_turn(self, cursor: int, speed_mps: float) -> Optional[_ManeuverCandidate]:
        search_end = self._index_at_distance(cursor, self.turn_search_distance_m)
        if search_end <= cursor + 2:
            return None

        previous_heading = self._path_heading[cursor]
        run_start: Optional[int] = None
        run_end: Optional[int] = None
        run_delta = 0.0
        run_direction = 0
        last_turn_idx: Optional[int] = None
        noise_angle = math.radians(0.2)
        reverse_noise_angle = math.radians(1.0)

        for index in range(cursor + 1, search_end + 1):
            step = _wrap_pi(self._path_heading[index] - previous_heading)
            previous_heading = self._path_heading[index]
            segment_m = self._path_s[index] - self._path_s[index - 1]
            if segment_m <= 1e-3 or abs(step) > math.radians(20.0):
                continue
            if abs(step) <= noise_angle:
                if run_start is not None and last_turn_idx is not None and self._distance_to_index(last_turn_idx, index) > 4.0:
                    candidate = self._geometry_run_candidate(
                        cursor, speed_mps, run_start, run_end or last_turn_idx, run_delta, search_end,
                    )
                    if candidate is not None:
                        return candidate
                    run_start = None
                    run_end = None
                    run_delta = 0.0
                    run_direction = 0
                    last_turn_idx = None
                continue
            step_direction = 1 if step > 0.0 else -1
            if run_start is None:
                run_start = index - 1
                run_end = index
                run_delta = step
                run_direction = step_direction
                last_turn_idx = index
                continue
            if step_direction == run_direction:
                run_end = index
                run_delta += step
                last_turn_idx = index
                continue
            if abs(step) <= reverse_noise_angle:
                continue
            candidate = self._geometry_run_candidate(
                cursor, speed_mps, run_start, run_end or index - 1, run_delta, search_end,
            )
            if candidate is not None:
                return candidate
            run_start = index - 1
            run_end = index
            run_delta = step
            run_direction = step_direction
            last_turn_idx = index

        if run_start is None or run_end is None:
            return None
        return self._geometry_run_candidate(cursor, speed_mps, run_start, run_end, run_delta, search_end)

    def _next_local_lane_change(
        self,
        cursor: int,
        speed_mps: float,
        local_path: Optional[Sequence[Any]],
        local_path_start_idx: Optional[int],
        lane_change_intent: bool = False,
    ) -> Optional[_ManeuverCandidate]:
        if not lane_change_intent or local_path is None or local_path_start_idx is None:
            return None
        local_start = int(local_path_start_idx)
        if local_start < 0 or local_start >= len(self._path_xy):
            return None
        point_count = min(len(local_path), len(self._path_xy) - local_start)
        if point_count < 3:
            return None

        offsets = []
        for local_idx in range(point_count):
            x, y = _xy(local_path[local_idx])
            ref_x, ref_y = self._path_xy[local_start + local_idx]
            heading = self._path_heading[local_start + local_idx]
            offsets.append(-(x - ref_x) * math.sin(heading) + (y - ref_y) * math.cos(heading))

        lead_m = min(
            self.local_lane_change_lead_max_m,
            self.lane_change_lead_min_m + self.lane_change_lead_speed_gain * speed_mps,
        )
        run_start = 0
        run_end = 0
        direction_sign = 0
        runs = []
        for index in range(1, point_count):
            change = offsets[index] - offsets[index - 1]
            if abs(change) < 0.015:
                continue
            step_sign = 1 if change > 0.0 else -1
            if direction_sign and step_sign != direction_sign:
                runs.append((run_start, run_end, direction_sign))
                run_start = index - 1
            elif not direction_sign:
                run_start = index - 1
            direction_sign = step_sign
            run_end = index
        if direction_sign:
            runs.append((run_start, run_end, direction_sign))
        # An avoidance swerve is not a lane change and must not be indicated
        # as one. Below, "intent" is the controller's own overtake latch --
        # the only thing that knows the manoeuvre is aimed at the next lane
        # rather than merely around something. Without it, the movement has
        # to be worth most of a lane before it counts.
        threshold = (self.local_lane_change_min_lateral_m if lane_change_intent
                     else max(self.local_lane_change_min_lateral_m,
                              self.local_nudge_max_lateral_m))
        for first_idx, last_idx, direction in runs:
            lateral_change = offsets[last_idx] - offsets[first_idx]
            if abs(lateral_change) + 1e-6 < threshold:
                continue
            # ...and it has to end somewhere a lane change would end. offsets
            # are measured ahead of the car, so this is where the manoeuvre
            # is GOING, not how far it has already gone -- the indicator
            # still comes on before the car moves.
            excursion_m = max(abs(offsets[first_idx]), abs(offsets[last_idx]))
            if excursion_m + 1e-6 < self.local_lane_change_excursion_m:
                continue
            start_idx = local_start + first_idx
            end_idx = local_start + last_idx
            if end_idx <= cursor:
                continue
            span_m = self._path_s[end_idx] - self._path_s[start_idx]
            if span_m + 1e-6 < self.local_lane_change_min_span_m:
                continue
            if self._distance_to_index(cursor, start_idx) > lead_m:
                return None
            return _ManeuverCandidate(
                kind=LANE_CHANGE,
                direction="LEFT" if direction > 0 else "RIGHT",
                start_idx=start_idx,
                end_idx=end_idx,
                heading_change_deg=math.degrees(math.atan2(lateral_change, max(span_m, 1e-3))),
                source="LOCAL_PATH",
                target_offset_m=offsets[last_idx],
            )
        return None

    def _geometry_run_candidate(
        self,
        cursor: int,
        speed_mps: float,
        start_idx: int,
        end_idx: int,
        heading_delta: float,
        search_end: int,
    ) -> Optional[_ManeuverCandidate]:
        if abs(heading_delta) < self.turn_min_angle:
            return None
        turn_span_m = self._path_s[end_idx] - self._path_s[start_idx]
        if turn_span_m <= 1e-3 or turn_span_m > self.turn_max_span_m:
            return None
        rate_deg_per_m = abs(math.degrees(heading_delta)) / turn_span_m
        if rate_deg_per_m < self.turn_min_rate_deg_per_m:
            return None
        lead_m = min(
            self.turn_lead_max_m,
            self.turn_lead_min_m + self.turn_lead_speed_gain * speed_mps,
        )
        if self._distance_to_index(cursor, start_idx) > lead_m:
            return None
        return _ManeuverCandidate(
            kind=TURN,
            direction="LEFT" if heading_delta > 0.0 else "RIGHT",
            start_idx=start_idx,
            end_idx=self._first_straight_index(end_idx, search_end),
            heading_change_deg=math.degrees(heading_delta),
            source="PATH_GEOMETRY",
        )

    def _first_straight_index(self, start_idx: int, search_end: int) -> int:
        for index in range(start_idx, search_end + 1):
            if self._distance_to_index(index, search_end) < self.local_straight_window_m:
                break
            if self._locally_straight(index):
                return index
        return search_end

    def _maneuver_complete(self, cursor: int) -> bool:
        if self._active is None:
            return False
        if self._active.kind == LANE_CHANGE:
            if self._active.source == "ROAD_BOUNDARY":
                return self._tracking_aligned(cursor)
            # Reaching the planned lane and aligning completes a local
            # change; the tail of the planning window is not its endpoint.
            threshold = (self._active.start_idx if self._active.source == "LOCAL_PATH"
                         else self._active.end_idx)
            return cursor >= threshold and self._tracking_aligned(cursor)
        if cursor < self._active.end_idx:
            return False
        return (self._path_s[cursor] - self._path_s[self._active.end_idx]
                >= self.post_maneuver_distance_m and self._tracking_aligned(cursor))

    def _locally_straight(self, cursor: int) -> bool:
        end_idx = self._index_at_distance(cursor, self.local_straight_window_m)
        if end_idx <= cursor:
            return False
        heading_delta = _wrap_pi(self._path_heading[end_idx] - self._path_heading[cursor])
        return abs(heading_delta) <= self.local_straight_angle

    def _maximum_heading_excursion(self, start_idx: int, end_idx: int) -> float:
        base_heading = self._path_heading[start_idx]
        peak = 0.0
        for index in range(start_idx + 1, end_idx + 1):
            delta = _wrap_pi(self._path_heading[index] - base_heading)
            if abs(delta) > abs(peak):
                peak = delta
        return math.degrees(peak)

    def _index_at_distance(self, start_idx: int, distance_m: float) -> int:
        target_s = self._path_s[start_idx] + distance_m
        index = start_idx
        while index + 1 < len(self._path_s) and self._path_s[index] < target_s:
            index += 1
        return index

    def _distance_to_index(self, cursor: int, index: int) -> float:
        if index <= cursor:
            return 0.0
        return self._path_s[index] - self._path_s[cursor]

    def _clear_pending(self) -> None:
        self._pending = None
        self._pending_since = None
        self.state = "OFF"

    def _update_debug(
        self,
        cursor: int,
        candidate: Optional[_ManeuverCandidate],
        now: float,
    ) -> None:
        active = self._active
        pending = self._pending
        shown = active or pending or candidate
        candidate_elapsed = 0.0
        if self._pending_since is not None:
            candidate_elapsed = max(0.0, now - self._pending_since)
        settle_elapsed = 0.0
        if self._settle_since is not None:
            settle_elapsed = max(0.0, now - self._settle_since)
        self.debug = TurnSignalDebug(
            signal=self.signal,
            state=self.state,
            active_maneuver=active.label if active is not None else "OFF",
            candidate_maneuver=pending.label if pending is not None else "OFF",
            candidate_distance_m=(self._distance_to_index(cursor, shown.start_idx) if shown is not None else None),
            heading_change_deg=shown.heading_change_deg if shown is not None else 0.0,
            candidate_elapsed_s=candidate_elapsed,
            settle_elapsed_s=settle_elapsed,
            cancel_elapsed_s=max(0.0, now - self._cancel_since) if self._cancel_since is not None else 0.0,
            completion_aligned=self._tracking_aligned(cursor) if active is not None else False,
        )
