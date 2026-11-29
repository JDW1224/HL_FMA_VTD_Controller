#!/usr/bin/env python3
"""Minimal OpenDRIVE (.xodr) reader: geometry evaluation, lane sampling,
nearest-point snapping, and a road-graph for shortest-path routing.

Pure stdlib (xml.etree + math) -- no numpy/scipy dependency so it runs
anywhere Python3 does. The one optional exception is road/junction
CONNECTIVITY (predecessor/successor links, junction connections): if the
compiled `esmini_rm` extension (see esmini_rm_bind/) is importable, it's
used instead of this file's own XML reading for that specific piece --
see _apply_esmini_connectivity's docstring for why.
"""
from __future__ import annotations

import math
import re
import heapq
import os
import sys
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

try:
    import esmini_rm  # compiled extension, see esmini_rm_bind/CMakeLists.txt
except ImportError:
    esmini_rm = None

# Ego vehicle (HyundaiIoniq6_23), from Data/Distros/Distro/Config/Players/
# Vehicles/HyundaiIoniq6_23.xml: DistLeft=0.943 DistRight=0.943 (-> width),
# DistFront=3.808 DistRear=1.04 (-> length). Used to keep the lane-level
# router off lanes/maneuvers the real car physically doesn't fit in.
EGO_WIDTH_M = 0.943 + 0.943
EGO_LENGTH_M = 3.808 + 1.04
EGO_WIDTH_MARGIN_M = 0.3  # side clearance buffer beyond the bare vehicle width


ARROW_MOVEMENTS = {
    "RM_537_ST":  frozenset({"straight"}),
    "RM_537_LT":  frozenset({"left"}),
    "RM_537_RT":  frozenset({"right"}),
    "RM_538_SLT": frozenset({"straight", "left"}),
    "RM_538_SRT": frozenset({"straight", "right"}),
    "RM_539_LUT": frozenset({"left", "uturn"}),
    "RM_539_UT":  frozenset({"uturn"}),
}
# Cost for a movement the painted arrow forbids -- steep enough that any
# legal alternative wins, finite so a misclassified turn can never make a
# route impossible. Blocking outright was tried and left road 1602
# unreachable: the heading-based classification agrees with the paint on
# 399 of 416 transitions, and the junction table, not this, is what actually
# defines connectivity.
ARROW_VIOLATION_PENALTY = 300.0
ARROW_STRAIGHT_MAX_RAD = math.radians(35)
ARROW_UTURN_MIN_RAD = math.radians(150)


def movement_kind(heading_in: float, heading_out: float) -> str:
    """Classify a road-to-road transition as straight / left / right / uturn."""
    d = (heading_out - heading_in + math.pi) % (2.0 * math.pi) - math.pi
    if abs(d) <= ARROW_STRAIGHT_MAX_RAD:
        return "straight"
    if abs(d) >= ARROW_UTURN_MIN_RAD:
        return "uturn"
    return "left" if d > 0 else "right"


def relevant_static_objects(map_objects: List[dict]) -> List[dict]:
    """Filter OdrMap.map_objects down to the ones actually worth treating as
    a ground-level obstacle for path clearance -- shared by route_loader's
    path correction and server.py's diagnostic so the two can't drift apart.

    Excludes: height<=5cm (verified map-wide: type "none"/2720 objects and
    "crosswalk"/2 are ALL exactly height=0 -- flat road-mark paint, not
    something a car needs to go around) and type=="pole" (1226 objects,
    1035 street lights + 184 traffic-signal mast arms named
    "ExtensionArm10m" + 7 real ground posts -- verified the non-post ones
    report a large radius (1.6-5.1m) for equipment mounted 7-8m up, not a
    ground-level trunk; treating it as one produced false conflicts).

    Also excludes type=="tree" (1948 objects) for the same reason: their
    width/length is the CANOPY (median 7.3x7.3m) at a median height of
    11.9m, not the trunk a car could actually hit. They accounted for 33 of
    the 39 path conflicts on route_all -- all overhead clearance the ego
    passes harmlessly under, and letting them push the path sideways moved
    it off true pavement for no reason."""
    # objects our <repeat> expansion put inside a driving lane are not
    # real roadside furniture -- see OdrMap._flag_objects_in_driving_lanes
    map_objects = [o for o in map_objects if not o.get("in_driving_lane")]
    return [o for o in map_objects
            if o["radius"] > 0 and o["height"] > 0.05 and o["type"] not in ("pole", "tree")]


def object_clearance(x: float, y: float, o: dict, ego_half_width: float, margin: float
                      ) -> Tuple[float, float, float]:
    """Signed clearance (negative = conflict) from world point (x,y) to a
    static object's actual oriented footprint (length x width, rotated by
    hdg), plus a unit vector pointing away from its nearest edge -- shared
    by route_loader.nudge_path_from_objects (the correction) and server.py's
    find_object_conflicts (the after-the-fact check), so the two clearance
    models can't drift apart the way they used to.

    Both callers previously treated every object as a plain circle of
    radius max(width,length)/2 -- harmless for anything roughly square, but
    badly oversized for anything elongated. Verified on road 72's ~13.5m x
    1.9m curbed traffic island: its circle-radius (6.8m) flagged a conflict
    out to nearly 7m from its CENTER in every direction, including straight
    off its long axis where the real edge is only ~1m away. Correcting
    THAT with a lateral push had nowhere safe to go on this narrow road and
    shoved the GlobalPath across a real off-road strip on the opposite side
    instead -- fixing one hazard by causing a worse one, purely because the
    footprint model was wrong, not because the correction logic was.
    Comparing against the true rotated rectangle doesn't have this
    failure mode: a point can only be close to it near an actual edge.

    (x,y) starting INSIDE the footprint is a genuinely signed distance,
    not zero: reported clearance is d_signed - ego_half_width - margin
    where d_signed is NEGATIVE penetration depth (distance to the nearest
    wall) rather than 0, so the caller's "how far to push" (-clearance)
    correctly includes crossing that wall, not just the margin beyond it.
    A point sitting exactly on an object's own center is the case a live,
    moving scenario object can actually produce (a static xodr object the
    router already routes around normally can't) -- verified live: without
    this, nudge_path_from_objects computed a push distance that still left
    the point short of the object's edge by exactly its own half-width,
    reporting an avoidable 0.3m cone as un-clearable within a swerve cap
    that was otherwise comfortably more than enough."""
    dx0, dy0 = x - o["x"], y - o["y"]
    c, s = math.cos(o["hdg"]), math.sin(o["hdg"])
    lx = dx0 * c + dy0 * s
    ly = -dx0 * s + dy0 * c
    half_l, half_w = o["length"] / 2.0, o["width"] / 2.0
    dx = max(abs(lx) - half_l, 0.0)
    dy = max(abs(ly) - half_w, 0.0)
    if dx > 1e-9 or dy > 1e-9:
        d_signed = math.hypot(dx, dy)
        wx, wy = math.copysign(dx, lx), math.copysign(dy, ly)
    else:
        # inside -- signed distance is the negative gap to whichever wall
        # is actually nearer, not a meaningless zero.
        pen_l, pen_w = half_l - abs(lx), half_w - abs(ly)
        if pen_l < pen_w:
            d_signed, wx, wy = -pen_l, math.copysign(pen_l, lx or 1.0), 0.0
        else:
            d_signed, wx, wy = -pen_w, 0.0, math.copysign(pen_w, ly or 1.0)
    mag = math.hypot(wx, wy)
    wx, wy = (wx / mag, wy / mag) if mag > 1e-9 else (1.0, 0.0)
    return d_signed - ego_half_width - margin, wx * c - wy * s, wx * s + wy * c


def clamp_lateral_from_offroad_lanes(road: "Road", s: float, x: float, y: float,
                                      min_clear: float) -> Tuple[float, float]:
    """Push (x,y) -- assumed already on `road` at s -- off any real-width
    (>=1m), non-driving lane in the section it falls in, so it keeps at
    least min_clear from it, rather than however close an eased blend
    curve happens to leave it.

    Used by sample_lane_route's Pass 2 (see its docstring) for the
    lane-substitution blend: freezing that blend's start at the car's own
    last real position (instead of the dying lane's own, which is where
    this whole problem started) already stops it from tracing back down
    the dead lane's centerline, but the curve still spends its first
    several meters *near* that lane while easing away from it -- close
    enough, on road 72's ~3m-wide "none" strip, to still leave under 4cm
    of clearance at the point the substitution begins, verified as still
    enough to trigger VTD's real off-road respawn in practice. This clamp
    makes the clearance a hard geometric guarantee at every point along
    the blend instead of something the easing curve eventually gets to."""
    sec = road.lane_section_at(s)
    if sec is None:
        return x, y
    rx, ry, hdg = road.xy_hdg(s)
    nx, ny = -math.sin(hdg), math.cos(hdg)
    t = (x - rx) * nx + (y - ry) * ny
    adj = t
    ds = s - sec.s
    for lid, lane in sec.lanes.items():
        if lid == 0 or lane.type == "driving":
            continue
        w = lane.width_at(ds)
        if w < 1.0:
            continue
        c = road.lane_center_offset(s, lid, sec)
        lo_t, hi_t = c - w / 2.0, c + w / 2.0
        if lo_t - min_clear < adj < hi_t + min_clear:
            adj = min(adj, lo_t - min_clear) if t <= c else max(adj, hi_t + min_clear)
    if adj == t:
        return x, y
    return rx + nx * adj, ry + ny * adj


# <object><repeat distance=...> spacing at or below this counts as
# "continuous" (OpenDRIVE's own convention for a fence/wall/guardrail
# rather than discrete posts) -- chunked into pieces this long instead of
# one long straight run, since the road curves under a long fence the same
# way it does under a lane line (see sample_lane_boundaries's own chaining
# for why a single long straight approximation goes wrong).
OBJECT_REPEAT_CONTINUOUS_STEP_M = 4.0


def expand_object_repeat(o_elem, rep_elem, road: "Road") -> List[dict]:
    """<object><repeat>: this one object recurs along a stretch of road
    instead of sitting at a single point -- a fence, guardrail, or row of
    poles/trees. distance>0 means discrete copies that far apart along s;
    distance<=0 means a CONTINUOUS run, chunked here at
    OBJECT_REPEAT_CONTINUOUS_STEP_M instead of placed as one shape.
    t/width/height are linearly interpolated across [s, s+length] from
    the repeat's own *Start/*End attributes (falling back to the base
    object's own t/width/height when a repeat doesn't override them).

    Verified map-wide: 168 <object> elements declare one (fences, orange/
    white poles, traffic-island barriers, tree rows -- exactly the
    roadside hazards relevant_static_objects cares about), and NONE of it
    was being placed: only the base object's own single point ever made it
    into map_objects, so a fence's continuation past its first meter was
    invisible to every clearance check in this file (~3900 additional
    instances implied map-wide, entirely missing before this)."""
    s0 = float(rep_elem.get("s") if rep_elem.get("s") is not None else o_elem.get("s"))
    length = float(rep_elem.get("length") or 0.0)
    if length <= 0:
        return []
    distance = float(rep_elem.get("distance") or 0.0)
    t0 = float(o_elem.get("t") or 0.0)
    t_start = float(rep_elem.get("tStart") if rep_elem.get("tStart") is not None else t0)
    t_end = float(rep_elem.get("tEnd") if rep_elem.get("tEnd") is not None else t_start)
    w0 = float(o_elem.get("width") or 0.0)
    w_start = float(rep_elem.get("widthStart") if rep_elem.get("widthStart") is not None else w0)
    w_end = float(rep_elem.get("widthEnd") if rep_elem.get("widthEnd") is not None else w_start)
    h0 = float(o_elem.get("height") or 0.0)
    h_start = float(rep_elem.get("heightStart") if rep_elem.get("heightStart") is not None else h0)
    h_end = float(rep_elem.get("heightEnd") if rep_elem.get("heightEnd") is not None else h_start)
    own_length = float(o_elem.get("length") or 0.0)
    ohdg = float(o_elem.get("hdg") or 0.0)
    obj_type = o_elem.get("type") or "none"
    obj_subtype = o_elem.get("subtype") or ""

    continuous = distance <= 1e-6
    step = OBJECT_REPEAT_CONTINUOUS_STEP_M if continuous else distance
    n = max(1, round(length / step))

    out = []
    for i in range(n + 1):
        ds = min(i * step, length)
        frac = ds / length
        s = s0 + ds
        t = t_start + frac * (t_end - t_start)
        w = w_start + frac * (w_end - w_start)
        h = h_start + frac * (h_end - h_start)
        rx, ry, rhdg = road.xy_hdg(s)
        nx, ny = -math.sin(rhdg), math.cos(rhdg)
        x, y = rx + nx * t, ry + ny * t
        # a continuous run's own "length" is the chunk span itself, so
        # adjacent chunks meet edge to edge; a discrete copy's is the base
        # object's own real footprint (e.g. one pole's depth), not the gap
        # between copies.
        seg_len = step if continuous else (own_length or w or 1.0)
        out.append({
            "x": x, "y": y, "type": obj_type, "subtype": obj_subtype,
            "radius": max(w, seg_len) / 2.0, "height": h,
            "width": w, "length": seg_len, "hdg": rhdg + ohdg,
        })
    return out


def normalize_angle(a: float) -> float:
    while a > math.pi:
        a -= 2 * math.pi
    while a < -math.pi:
        a += 2 * math.pi
    return a


# --------------------------------------------------------------------------
# Geometry primitives: given (x0,y0,hdg0) at s=0 of a segment, evaluate
# (x,y,hdg) at local offset ds along that segment.
# --------------------------------------------------------------------------

def _line_xy(ds: float) -> Tuple[float, float, float]:
    return ds, 0.0, 0.0


def _arc_xy(ds: float, curvature: float) -> Tuple[float, float, float]:
    if abs(curvature) < 1e-12:
        return ds, 0.0, 0.0
    r = 1.0 / curvature
    ang = ds * curvature
    x = r * math.sin(ang)
    y = r * (1.0 - math.cos(ang))
    return x, y, ang


def _poly3_xy(ds: float, a: float, b: float, c: float, d: float, steps: int = 50) -> Tuple[float, float, float]:
    # local v(u) = a + b*u + c*u^2 + d*u^3 ; u is local-x, v is local-y offset.
    # ds is arc length along the curve, NOT u -- once the curve bends, a unit
    # of u covers MORE than a unit of arc length (sqrt(1+v'(u)^2) per du), so
    # u must be found by walking arc length up to ds, not set equal to it.
    # (Previous version computed that per-step length and then discarded it,
    # silently treating u==ds for every poly3 segment -- wrong wherever c or
    # d is non-negligible: verified 333 of 571 poly3 geometries in this map
    # have curvature significant enough to matter.)
    def v(u: float) -> float:
        return a + b * u + c * u * u + d * u * u * u

    def dv(u: float) -> float:
        return b + 2 * c * u + 3 * d * u * u

    if ds <= 0:
        return 0.0, v(0.0), math.atan2(dv(0.0), 1.0)

    u = 0.0
    traveled = 0.0
    du = ds / steps
    for _ in range(steps):
        seg_len = math.hypot(du, dv(u + du * 0.5) * du)  # midpoint-slope linearization of this step
        if traveled + seg_len >= ds:
            frac = (ds - traveled) / seg_len if seg_len > 1e-12 else 0.0
            u += du * frac
            traveled = ds
            break
        traveled += seg_len
        u += du
    x = u
    y = v(u)
    hdg = math.atan2(dv(u), 1.0)
    return x, y, hdg


def _spiral_xy(ds: float, curv_start: float, curv_end: float, length: float, steps: int = 60) -> Tuple[float, float, float]:
    """Euler spiral, numerically integrated (robust for curvStart != 0)."""
    if length <= 1e-9:
        return 0.0, 0.0, 0.0
    curv_dot = (curv_end - curv_start) / length
    n = max(4, int(steps * max(ds, 1e-6) / max(length, 1e-6)))
    n = min(n, 200)
    dt = ds / n
    x = y = theta = 0.0
    t = 0.0
    for i in range(n):
        t_mid = t + dt * 0.5
        curv_mid = curv_start + curv_dot * t_mid
        theta_mid = theta + curv_start * dt * 0.5 + curv_dot * t_mid * dt * 0.5
        x += math.cos(theta_mid) * dt
        y += math.sin(theta_mid) * dt
        theta += curv_mid * dt
        t += dt
    return x, y, theta


@dataclass
class GeomSeg:
    s: float
    x: float
    y: float
    hdg: float
    length: float
    kind: str
    params: dict

    def eval(self, s_global: float) -> Tuple[float, float, float]:
        ds = max(0.0, min(s_global - self.s, self.length))
        if self.kind == "line":
            lx, ly, lh = _line_xy(ds)
        elif self.kind == "arc":
            lx, ly, lh = _arc_xy(ds, self.params["curvature"])
        elif self.kind == "poly3":
            lx, ly, lh = _poly3_xy(ds, self.params["a"], self.params["b"], self.params["c"], self.params["d"])
        elif self.kind == "spiral":
            lx, ly, lh = _spiral_xy(ds, self.params["curvStart"], self.params["curvEnd"], self.length)
        else:
            lx, ly, lh = _line_xy(ds)
        cos_h, sin_h = math.cos(self.hdg), math.sin(self.hdg)
        gx = self.x + lx * cos_h - ly * sin_h
        gy = self.y + lx * sin_h + ly * cos_h
        gh = self.hdg + lh
        return gx, gy, gh


@dataclass
class LaneWidth:
    sOffset: float
    a: float
    b: float
    c: float
    d: float

    def eval(self, ds: float) -> float:
        return self.a + self.b * ds + self.c * ds * ds + self.d * ds * ds * ds


@dataclass
class RoadMark:
    sOffset: float
    type: str   # "solid" / "broken" / "none" / "solid solid" / ...
    color: str  # "yellow" / "standard" (= white) / ...
    laneChange: Optional[str] = None  # "none" / "both" / "increase" / "decrease"


@dataclass
class Lane:
    id: int
    type: str
    widths: List[LaneWidth]
    road_marks: List[RoadMark] = field(default_factory=list)
    pred_id: Optional[int] = None  # <lane><link><predecessor id=.../>, own lane-section or cross-road
    succ_id: Optional[int] = None  # <lane><link><successor id=.../>, own lane-section or cross-road

    def width_at(self, s_in_section: float) -> float:
        w = None
        for lw in self.widths:
            if lw.sOffset <= s_in_section:
                w = lw
        if w is None:
            return 0.0
        return max(0.0, w.eval(s_in_section - w.sOffset))

    def mark_at(self, s_in_section: float) -> Optional["RoadMark"]:
        m = None
        for rm in self.road_marks:
            if rm.sOffset <= s_in_section:
                m = rm
        return m

    def fits_ego(self, min_width: float) -> bool:
        """True if the car fits in this lane ANYWHERE along it.

        This used to ask whether the lane was wide enough over its WHOLE
        length, which reads as the careful choice and is the wrong question.
        A dedicated turn lane opens out of nothing: road 310's lane -2 runs
        0.00 -> 2.80 m, road 1845's runs 0.00 -> 2.98. Measured at its start
        every one of them is zero wide, so every one was struck out of
        all_driving_lane_ids -- and a lane the router does not believe in has
        no node, cannot be changed into, and cannot feed the turn it exists
        to serve. That accounted for all 76 unreachable turns on the
        competition route, including the left turn at road 429 that sent the
        path 580 m round a 37 m hop.

        A driver does not enter a turn lane where it is 5 cm wide; they enter
        it once it has opened. So the test is whether it ever opens.

        This does let in the mirror case -- a lane that starts wide and
        tapers away, of which this map has 128. Entering one is fine; staying
        in it to the end is not, and that is a question about where the lane
        is usable, which this answers nothing about. See the note in
        all_driving_lane_ids.
        """
        return bool(self.widths) and any(w.a >= min_width for w in self.widths)


@dataclass
class LaneOffset:
    """<lanes><laneOffset>: shifts the whole lane set sideways from the
    reference line -- a cubic poly3 in s, same shape as LaneWidth but a
    distinct OpenDRIVE concept (road-wide shift vs. per-lane width)."""
    s: float
    a: float
    b: float
    c: float
    d: float

    def eval(self, ds: float) -> float:
        return self.a + self.b * ds + self.c * ds * ds + self.d * ds * ds * ds


@dataclass
class Elevation:
    """<elevationProfile><elevation>: the reference line's height, a cubic
    poly3 in s (1261 records over 651 roads in this map, real gradients up
    to a few percent). slope() is its analytic derivative dz/ds, i.e. the
    road grade -- signed unambiguously by construction (positive = climbing
    in increasing-s direction), which is why control reads grade from here
    rather than from the ego's reported pitch, whose sign convention can't
    be verified without driving a known slope."""
    s: float
    a: float
    b: float
    c: float
    d: float

    def eval(self, ds: float) -> float:
        return self.a + self.b * ds + self.c * ds * ds + self.d * ds * ds * ds

    def slope(self, ds: float) -> float:
        return self.b + 2.0 * self.c * ds + 3.0 * self.d * ds * ds


@dataclass
class LaneSection:
    s: float
    lanes: Dict[int, Lane]  # includes lane 0 (center)


@dataclass
class Road:
    id: str
    length: float
    junction: str
    predecessor: Optional[dict]
    successor: Optional[dict]
    geoms: List[GeomSeg]
    lane_sections: List[LaneSection]
    lane_offsets: List[LaneOffset] = field(default_factory=list)
    elevations: List[Elevation] = field(default_factory=list)
    _through_cache: Optional[frozenset] = field(default=None, repr=False, compare=False)

    def lane_section_index_at(self, s: float) -> int:
        """Which lane section covers this s."""
        k = 0
        for i, sec in enumerate(self.lane_sections):
            if sec.s <= s + 1e-9:
                k = i
            else:
                break
        return k

    def lane_offset_at(self, s: float) -> float:
        seg = None
        for lo in self.lane_offsets:
            if lo.s <= s:
                seg = lo
            else:
                break
        return seg.eval(s - seg.s) if seg is not None else 0.0

    def _elevation_seg(self, s: float) -> Optional["Elevation"]:
        seg = None
        for ev in self.elevations:
            if ev.s <= s:
                seg = ev
            else:
                break
        return seg

    def elevation_at(self, s: float) -> float:
        seg = self._elevation_seg(s)
        return seg.eval(s - seg.s) if seg is not None else 0.0

    def grade_at(self, s: float) -> float:
        """Road grade (dz/ds) at s in the increasing-s direction: +0.03 means
        a 3% climb. Roads with no <elevationProfile> report flat."""
        seg = self._elevation_seg(s)
        return seg.slope(s - seg.s) if seg is not None else 0.0

    def xy_hdg(self, s: float) -> Tuple[float, float, float]:
        s = max(0.0, min(s, self.length))
        seg = self.geoms[0]
        for g in self.geoms:
            if g.s <= s:
                seg = g
            else:
                break
        return seg.eval(s)

    def lane_section_at(self, s: float) -> Optional[LaneSection]:
        if not self.lane_sections:
            return None
        sec = self.lane_sections[0]
        for ls in self.lane_sections:
            if ls.s <= s:
                sec = ls
            else:
                break
        return sec

    def chained_lane_id(self, s_from: float, lane_id: int, s_target: float) -> int:
        """Follow succ_id/pred_id links section-by-section from the lane
        section containing s_from to the one containing s_target, returning
        the id that names the SAME physical lane there.

        Needed because this map renumbers lanes across some internal
        section boundaries -- verified heavily on road 429 at s=92.01,
        where essentially every driving lane's number shifts by one (e.g.
        the section before it has a lane 2 whose real successor is the next
        section's lane 1, while that next section's OWN "lane 2" is
        actually the successor of the previous section's lane 3). Every
        caller in this file that samples a lane_id across a whole road (or
        whole segment) span previously just re-queried the same raw number
        in every section it crossed, silently switching to a DIFFERENT
        physical lane at every one of these renumbering boundaries. See
        sample_lane_boundaries's docstring for the mark-rendering side of
        the identical bug -- this is the routing/geometry-sampling side.

        If the chain breaks (a real dead end: no successor/predecessor,
        i.e. the lane genuinely starts or ends at that section) or a
        section lookup fails, returns whatever id was reached so far --
        callers already fall back to the nearest real driving lane
        (_resolve_driving_lane) when an id doesn't name one at the target s,
        which is exactly the right behavior for a genuine dead end."""
        sec_from = self.lane_section_at(s_from)
        sec_to = self.lane_section_at(s_target)
        if sec_from is None or sec_to is None or sec_from is sec_to:
            return lane_id
        idx_from = self.lane_sections.index(sec_from)
        idx_to = self.lane_sections.index(sec_to)
        cur = lane_id
        if idx_to > idx_from:
            for i in range(idx_from, idx_to):
                lane = self.lane_sections[i].lanes.get(cur)
                if lane is None or lane.succ_id is None:
                    return cur
                cur = lane.succ_id
        else:
            for i in range(idx_from, idx_to, -1):
                lane = self.lane_sections[i].lanes.get(cur)
                if lane is None or lane.pred_id is None:
                    return cur
                cur = lane.pred_id
        return cur

    def driving_lane_ids(self, s: float) -> List[int]:
        sec = self.lane_section_at(s)
        if sec is None:
            return []
        return [lid for lid, ln in sec.lanes.items()
                if ln.type == "driving" and ln.fits_ego(EGO_WIDTH_M + EGO_WIDTH_MARGIN_M)]

    def _driving_ids_at_section(self, index: int, forward: Optional[bool] = None) -> "frozenset[int]":
        if not self.lane_sections:
            return frozenset()
        sec = self.lane_sections[index]
        return frozenset(lid for lid, ln in sec.lanes.items()
                          if ln.type == "driving"
                          and lid != 0
                          and (forward is None or (lid < 0) == forward)
                          and ln.fits_ego(EGO_WIDTH_M + EGO_WIDTH_MARGIN_M))

    def entry_lane_ids(self, forward: bool) -> "frozenset[int]":
        """Driving lanes usable to ENTER this road while traveling in the
        given direction -- e.g. a dedicated turn lane that only appears
        partway along the road (common right before a junction) can't be
        entered from elsewhere, only reached by a lane change once it
        exists; forward travel enters at s=0, backward at s=length. Lanes
        narrower than the ego vehicle (+ margin) are excluded.

        Filtered to lanes whose SIGN matches the travel direction. A road is
        driven in increasing s on a negative lane and decreasing s on a
        positive one, so the lane a road is entered on decides which end the
        traversal starts from. Without the filter this returned both signs,
        and _lane_neighbors could answer a link whose contactPoint is
        "start" (the ego arrives at s=0) with a positive lane, which is then
        traversed from s=length -- road 1821 -> 1818 did exactly that and
        put a 96.79m teleport in the path, the far end of a 96m road."""
        return self._driving_ids_at_section(0 if forward else -1, forward)

    def exit_lane_ids(self, forward: bool) -> "frozenset[int]":
        """Driving lanes usable to EXIT this road (continue to the next
        road/junction) while traveling in the given direction. Sign-filtered
        the same way as entry_lane_ids."""
        return self._driving_ids_at_section(-1 if forward else 0, forward)

    def exit_lane_from(self, lane_id: int, forward: bool) -> Optional[int]:
        """The id naming the SAME physical lane at this road's exit section,
        starting from lane_id wherever it first exists in travel order.

        A raw id comparison against exit_lane_ids is wrong on this map: road
        2110's single driving lane is -1 in section 0 but -2 in section 1, so
        entering at -1 looked like a dead end and cut the whole downstream
        network out of the routing graph.

        Deliberately a superset of the raw check, never a replacement. When
        the succ/pred chain breaks we fall back to the raw id if that is
        itself a usable exit lane: the chain also breaks for the 120 lanes
        that legitimately appear only partway along a road (dedicated turn
        lanes, mostly), and those are reachable by a lane change even though
        nothing upstream feeds them. Returns None only when neither the
        chained nor the raw id names a usable driving lane at the exit."""
        raw = lane_id if lane_id in self.exit_lane_ids(forward) else None
        n = len(self.lane_sections)
        if n == 0:
            return raw
        order = list(range(n)) if forward else list(range(n - 1, -1, -1))
        start = next((k for k, i in enumerate(order)
                      if lane_id in self.lane_sections[i].lanes), None)
        if start is None:
            return raw
        cur = lane_id
        for k in range(start, len(order) - 1):
            lane = self.lane_sections[order[k]].lanes.get(cur)
            nxt = (lane.succ_id if forward else lane.pred_id) if lane else None
            if nxt is None:
                return raw
            cur = nxt
        ln = self.lane_sections[order[-1]].lanes.get(cur)
        if ln is None or ln.type != "driving" or not ln.fits_ego(EGO_WIDTH_M + EGO_WIDTH_MARGIN_M):
            return raw
        return cur

    def all_driving_lane_ids(self) -> "frozenset[int]":
        """Every driving lane id that exists anywhere along this road and is
        wide enough for the ego vehicle -- the pool a same-road lane change
        can target.

        "Wide enough" now means wide enough somewhere (see Lane.fits_ego), so
        turn lanes that open from zero are in the pool. The pool says which
        lanes EXIST; it does not say over what stretch of road each one can
        be driven. A lane that tapers to nothing is in here too, and the
        graph will happily route into one and off the end of it. Bounding
        each lane by the s range where it is actually wide enough is the
        proper next step.
        """
        if self._through_cache is not None:
            return self._through_cache
        ids: set = set()
        for sec in self.lane_sections:
            ids |= {lid for lid, ln in sec.lanes.items()
                    if ln.type == "driving" and ln.fits_ego(EGO_WIDTH_M + EGO_WIDTH_MARGIN_M)}
        self._through_cache = frozenset(ids)
        return self._through_cache

    # ---------------------------------------------------------------- lanes as strips
    #
    # A lane is a strip of road between two lateral offsets. Its NUMBER is a
    # label OpenDRIVE may change at any section boundary, and does: road 429
    # renumbers three times, so lane 2 near the start and lane 2 near the end
    # are different pieces of tarmac. Every attempt to follow a lane by its id
    # has had to work around that, and the workarounds are what hid 76 of the
    # route's turns.
    #
    # The strip does not move. Following it means asking, at each boundary,
    # which strip on the far side covers the same ground. Checked against the
    # 1,143 boundaries where the map records a successor of its own, this
    # reproduces 1,140 of them -- 99.7% -- and the three it does not are
    # sideways shifts where the overlap is under half a lane width, which the
    # minimum below rejects.
    #
    # So it can be trusted where the map says nothing, which is the case that
    # matters: 90 of those 92 boundaries are a lane tapering to nothing, and a
    # strip with no width has nothing to overlap. The lane ends, correctly,
    # with no successor invented for it.
    STRIP_MIN_OVERLAP_M = 1.6
    STRIP_MIN_WIDTH_M = 0.05

    def lane_band(self, sec, lid: int, s: float):
        """(inner, outer) lateral offsets of a lane at station s."""
        ln = sec.lanes.get(lid)
        if ln is None:
            return None
        ds = max(0.0, s - sec.s)
        edge = self.lane_offset_at(s)
        step = 1 if lid > 0 else -1
        i = step
        while True:
            w = sec.lanes[i].width_at(ds) if i in sec.lanes else 0.0
            if i == lid:
                return (edge, edge + w) if lid > 0 else (edge - w, edge)
            edge = edge + w if lid > 0 else edge - w
            i += step
            if abs(i) > 40:
                return None

    def lane_successor_by_strip(self, k: int, lid: int):
        """Which lane in section k+1 occupies the ground lane lid leaves off.

        None when the lane has tapered away, or when nothing on the far side
        covers enough of it to be the same lane.
        """
        secs = self.lane_sections
        if not (0 <= k < len(secs) - 1):
            return None
        here, there = secs[k], secs[k + 1]
        s = there.s
        a = self.lane_band(here, lid, s - 1e-4)
        if a is None or abs(a[1] - a[0]) < self.STRIP_MIN_WIDTH_M:
            return None
        best, best_ov = None, 0.0
        for lid2, ln2 in there.lanes.items():
            if lid2 == 0 or ln2.type != "driving":
                continue
            b = self.lane_band(there, lid2, s + 1e-4)
            if b is None:
                continue
            lo = max(min(a), min(b))
            hi = min(max(a), max(b))
            ov = max(0.0, hi - lo)
            if ov > best_ov:
                best, best_ov = lid2, ov
        if best is None or best_ov < min(self.STRIP_MIN_OVERLAP_M,
                                         abs(a[1] - a[0]) * 0.6):
            return None
        return best

    def lane_predecessor_by_strip(self, k: int, lid: int):
        """The same, looking back into section k-1."""
        secs = self.lane_sections
        if not (0 < k < len(secs)):
            return None
        here, prev = secs[k], secs[k - 1]
        s = here.s
        a = self.lane_band(here, lid, s + 1e-4)
        if a is None or abs(a[1] - a[0]) < self.STRIP_MIN_WIDTH_M:
            return None
        best, best_ov = None, 0.0
        for lid2, ln2 in prev.lanes.items():
            if lid2 == 0 or ln2.type != "driving":
                continue
            b = self.lane_band(prev, lid2, s - 1e-4)
            if b is None:
                continue
            lo = max(min(a), min(b))
            hi = min(max(a), max(b))
            ov = max(0.0, hi - lo)
            if ov > best_ov:
                best, best_ov = lid2, ov
        if best is None or best_ov < min(self.STRIP_MIN_OVERLAP_M,
                                         abs(a[1] - a[0]) * 0.6):
            return None
        return best

    def lane_change_legal_at(self, s: float, lane_from: int, lane_to: int) -> bool:
        """Whether crossing from lane_from into the (adjacent) lane_to is
        legal at s, per lane_from's own roadMark laneChange attribute (the
        line actually crossed moving out of lane_from). Verified map-wide:
        1764 of 2999 lane-boundary roadMarks are laneChange="none" -- real
        data, not decoration, and the router previously ignored it entirely
        (e.g. road 72's -3->-4 change was planned across a stretch marked
        solid/none for ~150 of its 230m). Missing mark/attribute -> allow;
        there's no data to contradict the routing graph with in that case.

        The mark for the boundary BETWEEN two adjacent lanes lives on the
        inner one (smaller |id|), since a lane's roadMark describes its own
        outer edge. Reading lane_from's mark therefore only found the right
        line when moving outward; moving inward it read the line on the far
        side of lane_from and answered about a boundary that isn't being
        crossed. That made the function disagree with itself on 582 of 1044
        adjacent-pair checks map-wide purely from argument order, even
        though a painted line is the same line whichever way you cross it.
        Consequence: a legal change could be rejected everywhere along a
        road, and sample_lane_route would then silently leave the car on
        its original lane while the router assumed the change happened --
        the two disagreed at the next road boundary and the path jumped
        sideways by a lane width (road 2813 -> 3096, a 90 degree kink).
        The increase/decrease direction semantics are kept, but they are
        now anchored to the lane that actually owns the mark."""
        # Never inside an intersection. 도로교통법 제14조 제5항 forbids changing
        # lanes in one, and the connecting roads that make up a junction carry
        # no <roadMark> at all -- so the "no mark, no evidence, allow it" rule
        # below turns every intersection into a place the planner thinks it
        # may freely change lanes. That is what put lane changes in the middle
        # of junctions on the global path.
        if str(getattr(self, "junction", "-1")) not in ("-1", "None"):
            return False
        sec = self.lane_section_at(s)
        if sec is None:
            return True
        inner = lane_from if abs(lane_from) <= abs(lane_to) else lane_to
        if inner not in sec.lanes:
            return True
        mark = sec.lanes[inner].mark_at(s - sec.s)
        if mark is None or mark.laneChange is None:
            return True
        lc = mark.laneChange
        if lc == "none":
            return False
        if lc == "both":
            return True
        outward = abs(lane_to) > abs(lane_from)
        if lc == "increase":
            return outward
        if lc == "decrease":
            return not outward
        return True

    def legal_lane_change_run(self, lane_from: int, lane_to: int, step: float = 1.0) -> float:
        """Longest contiguous stretch (m) where lane_from and lane_to are
        both real driving lanes AND the change between them is legal --
        used to decide whether a same-road lane-change edge should be
        offered at all (see OdrMap._lane_neighbors), not just whether it's
        physically possible somewhere on the road."""
        best = cur = s = 0.0
        n = max(1, int(self.length / step))
        for _ in range(n + 1):
            sc = min(s, self.length)
            ok = (OdrMap._is_driving_lane_at(self, sc, lane_from)
                  and OdrMap._is_driving_lane_at(self, sc, lane_to)
                  and self.lane_change_legal_at(sc, lane_from, lane_to))
            cur = cur + step if ok else 0.0
            best = max(best, cur)
            s += step
        return best

    def lane_center_offset(self, s: float, lane_id: int, sec: Optional["LaneSection"] = None) -> float:
        """Signed lateral offset (t) of the given lane's centerline at s,
        measured from the road's reference line (lane 0 sits exactly at the
        laneOffset shift; other lanes accumulate width from there).

        `sec` lets a caller that already knows which LaneSection it means
        pin it explicitly, instead of this re-deriving it from `s` via
        lane_section_at -- needed at s values that sit exactly ON a section
        boundary, where lane_section_at's own `ls.s <= s` scan is genuinely
        ambiguous and (being written to match ROAD-wide queries, where the
        NEW section is correctly what applies from its own start onward)
        resolves to the NEXT section. That's correct for an arbitrary query,
        but wrong for a caller sampling section i's own points up to and
        including its endpoint s_end (== section i+1's start) -- verified:
        this exact aliasing made sample_lane_boundaries/sample_lane_polygons
        silently pull section i+1's width table for section i's own last
        point, producing an artificial jump (up to 6.8m on road 429) that
        looked identical in shape to the real cross-section width-jump
        defect elsewhere in this map, but was purely a sampling bug."""
        base = self.lane_offset_at(s)
        if lane_id == 0:
            return base
        if sec is None:
            sec = self.lane_section_at(s)
        if sec is None:
            return base
        ds = s - sec.s
        if lane_id > 0:
            ids = sorted([i for i in sec.lanes if i > 0])
            off = base
            for i in ids:
                w = sec.lanes[i].width_at(ds)
                if i == lane_id:
                    return off + w / 2.0
                off += w
        elif lane_id < 0:
            ids = sorted([i for i in sec.lanes if i < 0], reverse=True)
            off = base
            for i in ids:
                w = sec.lanes[i].width_at(ds)
                if i == lane_id:
                    return off - w / 2.0
                off -= w
        return base

    def point_at(self, s: float, lane_id: int = 0) -> Tuple[float, float, float]:
        x, y, hdg = self.xy_hdg(s)
        t = self.lane_center_offset(s, lane_id)
        nx, ny = -math.sin(hdg), math.cos(hdg)
        return x + nx * t, y + ny * t, hdg

    def lane_outer_offset(self, s: float, lane_id: int, sec: Optional["LaneSection"] = None) -> float:
        """t of this lane's outer edge (the boundary away from the reference
        line) -- this is the line its own <roadMark> describes. `sec`: see
        lane_center_offset."""
        if sec is None:
            sec = self.lane_section_at(s)
        if sec is None or lane_id not in sec.lanes:
            return self.lane_offset_at(s)
        ds = s - sec.s
        half_w = sec.lanes[lane_id].width_at(ds) / 2.0
        center = self.lane_center_offset(s, lane_id, sec)
        return center + (half_w if lane_id > 0 else -half_w)

    def lane_extents(self, s: float) -> Tuple[float, float]:
        """Signed lateral offset (t) of the leftmost and rightmost paved edges
        from the reference line at s -- sums every lane on each side
        regardless of type (driving, border, sidewalk, ...), and includes the
        laneOffset shift, so both are usable directly as t-values for drawing
        the road as a filled ribbon instead of a single centerline stroke."""
        base = self.lane_offset_at(s)
        sec = self.lane_section_at(s)
        if sec is None:
            return base, base
        ds = s - sec.s
        left = base + sum(ln.width_at(ds) for lid, ln in sec.lanes.items() if lid > 0)
        right = base - sum(ln.width_at(ds) for lid, ln in sec.lanes.items() if lid < 0)
        return left, right


@dataclass
class Junction:
    id: str
    connections: List[dict]  # incomingRoad, connectingRoad, contactPoint, laneLinks


class OdrMap:
    def __init__(self, path: str):
        self.roads: Dict[str, Road] = {}
        self.junctions: Dict[str, Junction] = {}
        self.signals: Dict[int, Tuple[str, float, float]] = {}  # signal id -> (road_id, s, t)
        self.signal_types = {}  # signal id -> (OpenDRIVE type, subtype)
        self.signal_validity: Dict[int, Tuple[int, int]] = {}  # signal id -> (fromLane, toLane), if declared
        self.controllers: Dict[int, List[int]] = {}  # controller id -> [member signal ids]
        self.stop_lines: List[dict] = []  # [{x, y, hdg}] from <object name="*StopLine*">, world-resolved
        # Advance-warning diamonds for a pedestrian crossing, world-resolved.
        #
        # Not crossings themselves. Rm_Warning_Crosswalk_JPN_03 is the
        # Japanese diamond mark (ひし形) painted 30 m and 50 m ahead of a
        # crossing, and its 5.00 x 1.50 m footprint is that standard exactly.
        # This map has 400 of them and only 2 objects actually typed
        # "crosswalk", so the diamonds are the only usable evidence of where
        # the crossings are -- worth drawing, and worth being ready to stop
        # at, but they must not be labelled as the crossing.
        self.crossing_warnings: List[dict] = []
        # Pedestrian crossings, world-resolved.
        #
        # Only 2 objects in this map carry type="crosswalk", which is why an
        # earlier pass concluded there were almost none. The real crossings
        # are 183 objects named RM_532_<width>_<span>, the Korean road-marking
        # code: 6 or 8 m along the road (the crossing's own width) by 6 to 30
        # m across it (the carriageway). Identified by geometry rather than by
        # the name -- their long axis runs across the road at 0 degrees to it,
        # and they sit a median 4.4-7.8 m from a stop line, where arrows and
        # text markings sit 14.7 m away and run along the road.
        #
        # RM_532_6_6 is excluded: at 6 x 6 m it is square, so the axis test
        # cannot tell a crossing from a box marking, and 14 wrong entries
        # would be worse than 14 missing ones for a rule that stops the car.
        self.crosswalks: List[dict] = []
        self.map_objects: List[dict] = []  # [{x, y, type, subtype, radius}], world-resolved static scenery
        # road ids carrying a "30" speed-limit road-marking object (name
        # "roadmark_speed_30.flt" / "30.flt") -- see controller.py's
        # DEFAULT_TARGET_SPEED_MPS docstring for why this exists at all:
        # no <road><type><speed> element appears anywhere in this map (zero
        # of them), but this painted marking does, on 36 of 643 driving
        # roads, scattered across the map's whole extent rather than one
        # localized area -- read as periodic reminders of one map-wide
        # 30 km/h zone (the map is a controlled "LivingLab" test course),
        # not 36 individually slower roads amid an unposted-default rest.
        self.speed_limit_roads: set = set()   # roads with a painted 30 (viewer tint)
        # road id -> posted speed in m/s, from painted pavement markings. The
        # map has TWO marking families and only one was ever read: 36 roads
        # carry roadmark_speed_30/30.flt, and a separate 16 carry RM_517_50
        # -- the Korean pavement code for a posted limit, "_50" being the
        # number painted. They do not overlap, so those 16 roads were being
        # driven at the 60km/h default with a 50 painted on them.
        self.road_speed_limits: dict = {}
        # World position of every painted speed marking, as (x, y, mps).
        # The per-road dict above cannot express a zone whose marking sits
        # on a neighbouring road id -- the opposite carriageway, or a side
        # road at the same junction -- and 392 m of this route is within
        # 30 m of a painted 30 while carrying no limit at all.
        self.speed_markings: list = []
        # (road_id, exit lane id) -> movements the painted arrows permit.
        self.lane_arrows: dict = {}
        self.arrow_markings = []
        self._arrow_exit_distance = {}
        self._load(path)
        self._load_manual_zones(path)
        self._flag_objects_in_driving_lanes()
        self._sample_cache: Dict[str, List[Tuple[float, float, float]]] = {}

    # -- loading ------------------------------------------------------
    def _flag_objects_in_driving_lanes(self) -> None:
        """Mark map objects that our own <repeat> expansion dropped inside a
        driving lane, so they stop being treated as obstacles.

        The file declares 117 objects of type "obstacle"; expanding their
        <repeat> elements produces 3634. 1414 of the 4395 static hazards end
        up sitting INSIDE the driving lanes -- railings 14 m into the
        carriageway of road 1927, 15 m traffic islands 14 m into road 2806.
        Nothing like that is in the simulator; a real fence or island is at
        the roadside by definition. They are artefacts of the expansion, and
        they were pushing the global path around and raising obstacle
        conflicts against scenery that does not exist.

        Flagged rather than deleted, so the viewer can still be pointed at
        them and the count stays visible at startup.
        """
        cell = 25.0
        grid: dict = {}
        for rid, road in self.roads.items():
            s = 0.0
            while s <= road.length:
                try:
                    x, y, _h = road.xy_hdg(s)
                except Exception:
                    break
                grid.setdefault((int(x // cell), int(y // cell)), set()).add(rid)
                s += 5.0

        def driving_span(road, s):
            try:
                ids = [l for l in road.driving_lane_ids(s) if l != 0]
            except Exception:
                return None
            if not ids:
                return None
            edges = []
            for l in ids:
                try:
                    edges.append(road.lane_outer_offset(s, l))
                    edges.append(road.lane_center_offset(s, l))
                except Exception:
                    pass
            return (min(edges), max(edges)) if edges else None

        n = 0
        for o in self.map_objects:
            o["in_driving_lane"] = False
            cx, cy = int(o["x"] // cell), int(o["y"] // cell)
            cand = set()
            for dx in (-1, 0, 1):
                for dy in (-1, 0, 1):
                    cand |= grid.get((cx + dx, cy + dy), set())
            best = None
            for rid in cand:
                road = self.roads.get(rid)
                if road is None:
                    continue
                # project onto this road cheaply
                bs, bd = None, 1e18
                s = 0.0
                step = max(1.0, road.length / 60.0)
                while s <= road.length:
                    try:
                        x, y, _h = road.xy_hdg(s)
                    except Exception:
                        break
                    d = (x - o["x"]) ** 2 + (y - o["y"]) ** 2
                    if d < bd:
                        bd, bs = d, s
                    s += step
                if bs is None or bd > 900.0:
                    continue
                if best is None or bd < best[0]:
                    best = (bd, road, bs)
            if best is None:
                continue
            _bd, road, s = best
            sp = driving_span(road, s)
            if sp is None:
                continue
            try:
                rx, ry, rh = road.xy_hdg(s)
            except Exception:
                continue
            nx, ny = -math.sin(rh), math.cos(rh)
            t = (o["x"] - rx) * nx + (o["y"] - ry) * ny
            if sp[0] <= t <= sp[1]:
                o["in_driving_lane"] = True
                n += 1
        self.n_objects_in_driving_lane = n
        if n:
            print("[map] %d map object(s) sit inside a driving lane -- "
                  "expansion artefacts, not treated as obstacles" % n)

    def _load_manual_zones(self, xodr_path: str) -> None:
        """Zones recorded by hand, for surfaces that exist only in the 3D
        model. See data/manual_speed_zones.json for why they have to be."""
        import json as _json
        p = os.path.join(os.path.dirname(os.path.abspath(xodr_path)),
                          "manual_speed_zones.json")
        if not os.path.exists(p):
            return
        try:
            with open(p, encoding="utf-8") as f:
                data = _json.load(f)
        except Exception as exc:
            print("[map] manual_speed_zones.json unreadable: %s" % exc)
            return
        n = 0
        for entry in data.get("roads", []):
            rid = str(entry.get("road"))
            kmh = float(entry.get("kmh", 30))
            if rid not in self.roads:
                print("[map] manual zone names road %s, which this map does not have" % rid)
                continue
            mps = kmh / 3.6
            prev = self.road_speed_limits.get(rid)
            if prev is None or mps < prev:
                self.road_speed_limits[rid] = mps
                n += 1
            # give it a position too, so proximity marking picks up the
            # neighbouring roads the way a painted marking would
            road = self.roads[rid]
            for f in (0.15, 0.5, 0.85):
                try:
                    x, y, _h = road.xy_hdg(road.length * f)
                except Exception:
                    continue
                self.speed_markings.append((x, y, mps))
        if n:
            print("[map] %d manual speed zone(s) applied" % n)

    def _load(self, path: str) -> None:
        for _, elem in ET.iterparse(path, events=("end",)):
            if elem.tag == "road":
                rid = elem.get("id")
                self.roads[rid] = self._parse_road(elem)
                sigs = elem.find("signals")
                if sigs is not None:
                    for sig in sigs.findall("signal"):
                        sid = int(sig.get("id"))
                        self.signal_types[sid] = (sig.get("type"), sig.get("subtype"))
                        # <positionRoad> overrides where the signal ACTUALLY sits when
                        # it's listed under a road other than the one it controls
                        # (common at junctions) -- verified map-wide: 183 of 646
                        # signals carry one, and every single one points at a
                        # DIFFERENT road than its parent, averaging 48m off (up to
                        # 293m) from what using the parent road's own s/t gives.
                        # Ignoring it, as the previous version of this parser did,
                        # silently mis-places over a quarter of the map's signals.
                        pr = sig.find("positionRoad")
                        if pr is not None:
                            self.signals[sid] = (pr.get("roadId"), float(pr.get("s")), float(pr.get("t")))
                        else:
                            self.signals[sid] = (rid, float(sig.get("s")), float(sig.get("t")))
                        # <validity fromLane="" toLane=""> restricts which lanes
                        # this signal actually governs -- 148 of 646 signals
                        # declare one. Parsed and exposed (controller_records)
                        # but NOT yet enforced in the live braking decision:
                        # doing that needs the control loop to know ego's own
                        # current (road, lane), which server.py doesn't track
                        # today (GlobalPathController only tracks a position
                        # along the path, not a lane identity) -- a separate
                        # piece of work from parsing the data itself.
                        validity = sig.find("validity")
                        if validity is not None:
                            self.signal_validity[sid] = (int(validity.get("fromLane")), int(validity.get("toLane")))
                objs = elem.find("objects")
                if objs is not None:
                    road = self.roads[rid]
                    for o in objs.findall("object"):
                        name = o.get("name") or ""
                        os_, ot, ohdg = float(o.get("s")), float(o.get("t")), float(o.get("hdg") or 0.0)
                        rx, ry, rhdg = road.xy_hdg(os_)
                        nx, ny = -math.sin(rhdg), math.cos(rhdg)
                        x, y = rx + nx * ot, ry + ny * ot
                        width = float(o.get("width") or 0.0)
                        length = float(o.get("length") or 0.0)
                        if "StopLine" in name:
                            # width is the stop line's own span across the lane
                            # (e.g. "Rm_StopLine_300cm_JPN_01.flt" -> 3.0m); kept
                            # for drawing it as an actual bar, not just a point.
                            self.stop_lines.append({"x": x, "y": y, "hdg": rhdg + ohdg, "width": width or 3.0})
                            continue
                        if name.startswith("RM_532_") and not name.startswith("RM_532_6_6"):
                            self.crosswalks.append(
                                {"x": x, "y": y, "hdg": rhdg + ohdg,
                                 "length": length or 6.0, "width": width or 8.0,
                                 "road": rid})
                            continue
                        if "Warning_Crosswalk" in name:
                            self.crossing_warnings.append(
                                {"x": x, "y": y, "hdg": rhdg + ohdg,
                                 "length": length or 5.0, "width": width or 1.5})
                            continue
                        # Static map scenery (trees, poles, buildings, obstacles,
                        # ...) -- not something the routing graph plans around
                        # (routing already stays on real driving lanes), but real
                        # roadside geometry the path shouldn't come near if a real
                        # map defect ever pushes it off true pavement. width/length -> radius for a rough
                        # footprint; objects without either get radius 0 (never
                        # trips the clearance check, e.g. type="none" markers).
                        # width/length/hdg (world-resolved) also kept as-is for
                        # drawing the real oriented footprint instead of a circle.
                        mv = ARROW_MOVEMENTS.get(name[:-4] if name.endswith(".flt") else name)
                        if mv:
                            lid = self._lane_at_offset(road, os_, ot)
                            exit_lid = None
                            aligned = lid is not None and math.cos(ohdg) * (1 if lid < 0 else -1) > math.cos(math.pi/4)
                            if aligned:
                                exit_s = road.length if lid < 0 else 0.0
                                exit_lid = self._strict_lane_link(road, os_, lid, exit_s)
                            rec = {"id": o.get("id"), "road": rid, "s": os_, "t": ot,
                                   "x": x, "y": y, "hdg": rhdg+ohdg, "lane": lid,
                                   "exitLane": exit_lid, "movements": sorted(mv), "model": name,
                                   "mapped": exit_lid is not None}
                            self.arrow_markings.append(rec)
                            if exit_lid is not None:
                                key = (rid, exit_lid)
                                distance = abs(exit_s-os_)
                                # The marking nearest this exit governs. Do not
                                # union instructions from other lane sections.
                                if distance < self._arrow_exit_distance.get(key, float("inf")):
                                    self._arrow_exit_distance[key] = distance
                                    self.lane_arrows[key] = set(mv)
                        m_rm = re.match(r"RM_517_(\d+)\.flt$", name)
                        if m_rm:
                            self.road_speed_limits[rid] = float(m_rm.group(1)) / 3.6
                            self.speed_markings.append(
                                (x, y, float(m_rm.group(1)) / 3.6))
                        # NOT name == "30.flt": that is not a speed marking.
                        # Its two instances sit 22.5m off the centreline of
                        # road 1184 and measure 15x14m -- a building-sized
                        # object well clear of the carriageway -- and the same
                        # road also carries a "70.flt". A real painted limit is
                        # 2x2.2m (roadmark_speed_30) or 5x0.84m (RM_517_50) and
                        # sits within a lane. Matching on the bare number put
                        # road 1184 in the 30 zone on the strength of a
                        # building's model name.
                        if "roadmark_speed" in name:
                            self.road_speed_limits[rid] = 30.0 / 3.6
                            self.speed_markings.append((x, y, 30.0 / 3.6))
                            # painted "30" on the pavement -- the ONLY
                            # speed information this map carries at all (no
                            # <road><type><speed> element exists anywhere in
                            # it, verified). Recorded per road so the
                            # controller can slow for it; the marking itself
                            # is flat paint, so it deliberately still falls
                            # through to map_objects' own height filter
                            # rather than becoming an obstacle.
                            self.speed_limit_roads.add(rid)
                        rep = o.find("repeat")
                        if rep is not None:
                            self.map_objects.extend(expand_object_repeat(o, rep, road))
                            continue
                        radius = max(width, length) / 2.0
                        self.map_objects.append({
                            "x": x, "y": y, "type": o.get("type") or "none",
                            "subtype": o.get("subtype") or "", "radius": radius,
                            "height": float(o.get("height") or 0.0),
                            "width": width, "length": length, "hdg": rhdg + ohdg,
                        })
                elem.clear()
            elif elem.tag == "controller":
                # NOTE: <junction> elements also nest empty <controller id=.../>
                # references (just a type attribute, no <control> children) --
                # those share this tag name and would clobber the real
                # top-level definition if parse order put them second, so only
                # ever record non-empty member lists.
                members = [int(c.get("signalId")) for c in elem.findall("control")]
                if members:
                    self.controllers[int(elem.get("id"))] = members
                elem.clear()
            elif elem.tag == "junction":
                jid = elem.get("id")
                conns = []
                for c in elem.findall("connection"):
                    lls = [(int(ll.get("from")), int(ll.get("to"))) for ll in c.findall("laneLink")]
                    conns.append({
                        "incomingRoad": c.get("incomingRoad"),
                        "connectingRoad": c.get("connectingRoad"),
                        "contactPoint": c.get("contactPoint"),
                        "laneLinks": lls,
                    })
                self.junctions[jid] = Junction(id=jid, connections=conns)
                elem.clear()

        self._apply_esmini_connectivity(path)

    def _apply_esmini_connectivity(self, path: str) -> None:
        """Replace this file's own XML-derived predecessor/successor/junction
        data with esmini's (the reference engine drawtonomy itself compiles
        to WASM -- see esmini_rm_bind/), if the compiled extension is
        importable. Everything else (geometry, lane widths, the Dijkstra
        router) is untouched -- this only changes where connectivity comes
        from.

        Why this matters, concretely verified against this map: this file's
        own reading of raw <junction><connection> XML only sees ONE
        direction of each connection when the map author only specified it
        one way -- 499 <connection> elements total, and 7 real driving
        transitions with no matching one at all (e.g. road 1139's
        predecessor points at junction 14, but junction 14's raw XML never
        lists incomingRoad=1139). esmini's RoadManager runs a
        `CheckConnections`/`CheckJunctionConnection` pass after loading that
        derives the missing REVERSE connection from the connecting road's
        own <link> data (swapping each laneLink's from/to) wherever the
        connecting road's other end still points back to the same junction
        -- 499 connections in the XML become 995 after that pass on this
        map, and all 7 gaps above are among them. That's almost certainly
        why the reference viewer shows this map as fully connected: it's
        not a rendering trick, it's a real, intentional completion pass in
        the reference engine. _lane_neighbors's own geometric fallback
        (GEOMETRIC_LINK_TOLERANCE_M) stays in place regardless -- it covers
        a different, smaller set of gaps esmini doesn't touch either: roads
        with no <link> element at all (e.g. 4738, 4740), which
        CheckConnections skips outright since there's no link to check.
        """
        if esmini_rm is None:
            return
        devnull_fd = os.open(os.devnull, os.O_WRONLY)
        saved_out, saved_err = os.dup(1), os.dup(2)
        try:
            os.dup2(devnull_fd, 1)  # esmini's own logger writes straight to
            os.dup2(devnull_fd, 2)  # the fd, not Python's sys.stdout/stderr
            data = esmini_rm.load_connectivity(path)
        except Exception as exc:
            print(f"odr_map: esmini_rm connectivity load failed ({exc}); "
                  f"keeping this file's own XML-derived links", file=sys.stderr)
            return
        finally:
            os.dup2(saved_out, 1)
            os.dup2(saved_err, 2)
            os.close(devnull_fd)
            os.close(saved_out)
            os.close(saved_err)

        for rid, info in data["roads"].items():
            road = self.roads.get(rid)
            if road is None:
                continue
            road.junction = info["junction"]
            road.predecessor = info["predecessor"]
            road.successor = info["successor"]

        self.junctions = {
            jid: Junction(id=jid, connections=[
                {"incomingRoad": c["incomingRoad"], "connectingRoad": c["connectingRoad"],
                 "contactPoint": c["contactPoint"], "laneLinks": list(c["laneLinks"])}
                for c in conns
            ])
            for jid, conns in data["junctions"].items()
        }

    def _parse_road(self, elem) -> Road:
        rid = elem.get("id")
        length = float(elem.get("length"))
        junction = elem.get("junction")
        link = elem.find("link")
        pred = link.find("predecessor").attrib if link is not None and link.find("predecessor") is not None else None
        succ = link.find("successor").attrib if link is not None and link.find("successor") is not None else None

        geoms: List[GeomSeg] = []
        pv = elem.find("planView")
        for g in pv.findall("geometry"):
            s = float(g.get("s")); x = float(g.get("x")); y = float(g.get("y"))
            hdg = float(g.get("hdg")); length_g = float(g.get("length"))
            child = list(g)[0]
            kind = child.tag
            if kind == "line":
                params = {}
            elif kind == "arc":
                params = {"curvature": float(child.get("curvature"))}
            elif kind == "poly3":
                params = {k: float(child.get(k)) for k in ("a", "b", "c", "d")}
            elif kind == "spiral":
                params = {"curvStart": float(child.get("curvStart")), "curvEnd": float(child.get("curvEnd"))}
            else:
                params = {}
            geoms.append(GeomSeg(s=s, x=x, y=y, hdg=hdg, length=length_g, kind=kind, params=params))
        geoms.sort(key=lambda g: g.s)

        lane_sections: List[LaneSection] = []
        lanes_elem = elem.find("lanes")
        if lanes_elem is not None:
            for ls in lanes_elem.findall("laneSection"):
                s_ls = float(ls.get("s"))
                lanes: Dict[int, Lane] = {}
                for side in ("left", "center", "right"):
                    side_elem = ls.find(side)
                    if side_elem is None:
                        continue
                    for lane_elem in side_elem.findall("lane"):
                        lid = int(lane_elem.get("id"))
                        ltype = lane_elem.get("type")
                        widths = []
                        for w in lane_elem.findall("width"):
                            widths.append(LaneWidth(
                                sOffset=float(w.get("sOffset")), a=float(w.get("a")),
                                b=float(w.get("b")), c=float(w.get("c")), d=float(w.get("d")),
                            ))
                        marks = [RoadMark(sOffset=float(m.get("sOffset")), type=m.get("type"), color=m.get("color"),
                                          laneChange=m.get("laneChange"))
                                 for m in lane_elem.findall("roadMark")]
                        pred_id = succ_id = None
                        link_elem = lane_elem.find("link")
                        if link_elem is not None:
                            p = link_elem.find("predecessor")
                            s_ = link_elem.find("successor")
                            if p is not None:
                                pred_id = int(p.get("id"))
                            if s_ is not None:
                                succ_id = int(s_.get("id"))
                        lanes[lid] = Lane(id=lid, type=ltype, widths=widths, road_marks=marks,
                                          pred_id=pred_id, succ_id=succ_id)
                lane_sections.append(LaneSection(s=s_ls, lanes=lanes))
        lane_sections.sort(key=lambda ls: ls.s)

        lane_offsets: List[LaneOffset] = []
        if lanes_elem is not None:
            for lo in lanes_elem.findall("laneOffset"):
                lane_offsets.append(LaneOffset(
                    s=float(lo.get("s")), a=float(lo.get("a")),
                    b=float(lo.get("b")), c=float(lo.get("c")), d=float(lo.get("d")),
                ))
            lane_offsets.sort(key=lambda lo: lo.s)

        elevations: List[Elevation] = []
        for ev in elem.findall("elevationProfile/elevation"):
            elevations.append(Elevation(
                s=float(ev.get("s")), a=float(ev.get("a")),
                b=float(ev.get("b")), c=float(ev.get("c")), d=float(ev.get("d")),
            ))
        elevations.sort(key=lambda ev: ev.s)

        return Road(id=rid, length=length, junction=junction, predecessor=pred, successor=succ,
                    geoms=geoms, lane_sections=lane_sections, lane_offsets=lane_offsets,
                    elevations=elevations)

    # -- sampling / spatial query --------------------------------------
    def sample_road(self, road_id: str, lane_id: int = 0, step: float = 2.0) -> List[Tuple[float, float, float]]:
        key = f"{road_id}:{lane_id}:{step}"
        if key in self._sample_cache:
            return self._sample_cache[key]
        road = self.roads[road_id]
        pts = []
        s = 0.0
        while s < road.length:
            pts.append(road.point_at(s, lane_id))
            s += step
        pts.append(road.point_at(road.length, lane_id))
        self._sample_cache[key] = pts
        return pts

    def sample_road_polygon(self, road_id: str, step: float = 2.0
                             ) -> Tuple[List[Tuple[float, float]], List[Tuple[float, float]]]:
        """Left-edge and right-edge point lists tracing the road's actual
        paved width (all lanes on each side), for filling as a ribbon rather
        than drawing the bare reference line."""
        road = self.roads[road_id]
        left: List[Tuple[float, float]] = []
        right: List[Tuple[float, float]] = []
        s = 0.0
        while s < road.length:
            x, y, hdg = road.xy_hdg(s)
            lw, rw = road.lane_extents(s)
            nx, ny = -math.sin(hdg), math.cos(hdg)
            left.append((x + nx * lw, y + ny * lw))
            right.append((x + nx * rw, y + ny * rw))
            s += step
        x, y, hdg = road.xy_hdg(road.length)
        lw, rw = road.lane_extents(road.length)
        nx, ny = -math.sin(hdg), math.cos(hdg)
        left.append((x + nx * lw, y + ny * lw))
        right.append((x + nx * rw, y + ny * rw))
        return left, right

    def sample_lane_polygons(self, road_id: str, step: float = 2.0) -> List[dict]:
        """Per-lane (not whole-road) filled strips, each tagged with its real
        OpenDRIVE lane type -- so the viewer can color actual drivable
        pavement differently from the curb/median/sidewalk area right next
        to it, instead of one flat road-colored ribbon spanning everything
        between the two outermost edges (see sample_road_polygon). Verified
        map-wide: only 3282 of 6635 lanes are type="driving"; the rest
        (1903 border, 1027 sidewalk, 422 none, 1 parking) were being drawn
        as if they were pavement a car could be on.

        Consecutive lane sections are merged into one polygon by following
        each lane's own succ_id chain (same reasoning as
        sample_lane_boundaries -- this map renumbers lanes across some
        section boundaries), not by matching lane id numbers. Where a real
        position jump exists between two merged sections (a lane-set shift,
        same class as HANDOFF's fix #5), it's drawn as-is -- no curve
        fitting over it (see HANDOFF for why interpolation was removed)."""
        road = self.roads[road_id]
        out: List[dict] = []
        open_by_expected: Dict[int, dict] = {}
        for i, sec in enumerate(road.lane_sections):
            s_start = sec.s
            s_end = road.lane_sections[i + 1].s if i + 1 < len(road.lane_sections) else road.length
            if s_end <= s_start:
                continue
            section_lanes: Dict[int, dict] = {}
            for lid, lane in sec.lanes.items():
                if lid == 0:
                    continue
                edge_a: List[Tuple[float, float]] = []
                edge_b: List[Tuple[float, float]] = []
                s = s_start
                while True:
                    sc = min(s, s_end)
                    x, y, hdg = road.xy_hdg(sc)
                    nx, ny = -math.sin(hdg), math.cos(hdg)
                    center = road.lane_center_offset(sc, lid, sec)
                    half_w = lane.width_at(sc - sec.s) / 2.0
                    ta, tb = center - half_w, center + half_w
                    edge_a.append((x + nx * ta, y + ny * ta))
                    edge_b.append((x + nx * tb, y + ny * tb))
                    if sc >= s_end:
                        break
                    s += step
                section_lanes[lid] = {"a": edge_a, "b": edge_b, "type": lane.type, "succ": lane.succ_id}

            used: set = set()
            still_open: Dict[int, dict] = {}
            for expected_lid, open_poly in open_by_expected.items():
                cand = section_lanes.get(expected_lid)
                if cand is not None and open_poly["type"] == cand["type"]:
                    open_poly["a"].extend(cand["a"])
                    open_poly["b"].extend(cand["b"])
                    used.add(expected_lid)
                    nxt = cand["succ"]
                    if nxt is None:
                        out.append(open_poly)
                    else:
                        still_open[nxt] = open_poly
                else:
                    out.append(open_poly)
            open_by_expected = still_open

            for lid, entry in section_lanes.items():
                if lid in used:
                    continue
                new_poly = {"a": entry["a"], "b": entry["b"], "type": entry["type"]}
                if entry["succ"] is None:
                    out.append(new_poly)
                else:
                    open_by_expected[entry["succ"]] = new_poly
        out.extend(open_by_expected.values())
        return out

    def sample_lane_boundaries(self, road_id: str, step: float = 2.0) -> List[dict]:
        """One polyline per marked lane boundary (every lane that carries a
        <roadMark> -- driving-lane dividers and the center line; unmarked
        border/sidewalk edges are left to the filled ribbon), each tagged
        with the paint style so the viewer can draw solid-yellow vs.
        broken-white the way the real pavement does.

        Consecutive lane sections are merged into one polyline by following
        each lane's own succ_id chain, NOT by matching lane id numbers --
        this map renumbers lanes across some section boundaries (verified on
        road 429 at s=92.01: EVERY driving lane's number shifts by one, e.g.
        section-3's lane 2 becomes section-4's lane 1, while section-4's own
        "lane 2" is actually the continuation of section-3's lane 3). Merging
        by id there spliced two unrelated physical lane boundaries into one
        line -- since both happened to be broken/white, the old code
        cheerfully stitched section-3's real lane-2 line to section-4's real
        lane-3 line, producing a visible sideways jog at the seam that isn't
        a rendering-smoothness issue at all, just a wrong splice. Chaining
        through succ_id (falling back to starting fresh whenever a lane has
        no successor, i.e. it genuinely ends) always follows the one true
        physical line.

        Separately, some section boundaries (204 of 1099 checked map-wide)
        also have a real position jump for whatever the correctly-chained
        line turns out to be -- a lane added at full width instead of
        tapering from 0, i.e. how this map was authored, not a parsing bug.
        Drawn as-is, no curve fitting over it -- see HANDOFF for why
        interpolation was removed; that's an orthogonal concern from
        getting the chaining itself right."""
        road = self.roads[road_id]
        out: List[dict] = []
        # open: {expected_lid_in_next_section: {"pts":, "type":, "color":}}
        open_by_expected: Dict[int, dict] = {}
        for i, sec in enumerate(road.lane_sections):
            s_start = sec.s
            s_end = road.lane_sections[i + 1].s if i + 1 < len(road.lane_sections) else road.length
            if s_end <= s_start:
                continue
            section_lanes: Dict[int, dict] = {}
            for lid, lane in sec.lanes.items():
                # "none"-typed spacer lanes some roads use to carry a
                # duplicate center-line marking even on one-way sections
                # aren't real pavement -- rendering their boundary draws a
                # phantom yellow line nowhere VTD's own renderer puts one.
                # Lane id 0 (the road's own reference/center line) is
                # DIFFERENT from those -- it's real center-dividing-line
                # data (587 roadMarks across the map, mostly solid yellow)
                # that was being dropped entirely by lumping it into the
                # same "id 0 or wrong type" check.
                #
                # Originally this excluded EVERY non-driving, non-zero-id
                # lane's marks outright (verified then: 279 of 1024 solid-
                # yellow marks belonged to type="none" lanes) -- but that
                # was too broad. Re-verified map-wide: of 275 non-zero-id
                # type="none" lanes that carry a mark, 184 have REAL width
                # (1-3.7m, ordinary lane-width scale) vs. a cluster at
                # 0-0.6m (the actual decorative spacers the original fix
                # was verified against). Road 429's own OPPOSITE-direction
                # yellow center line turned out to be exactly this
                # false-positive case: lane 1 in one section / lane -1 in
                # the next are type="none" but real, ~3m-wide pavement
                # carrying the only copy of that carriageway's edge line --
                # excluding it didn't remove a phantom, it deleted a real
                # line, which is why one side's centerline was rendering
                # empty. Width is the actual signal, not type: real pavement
                # gets a mark rendered regardless of what this map happens
                # to have labeled it; only the near-zero-width spacers (a
                # style artifact, not a distinct piece of pavement) do not.
                if lid != 0 and lane.type != "driving" and lane.width_at(0.0) < 1.0:
                    continue
                if not lane.road_marks:
                    continue
                # These real-width "none"-type lanes (see above) still ride
                # on the road's own <laneOffset>, which on this map can jump
                # several meters at a single s (a real map defect -- see
                # HANDOFF for why this is drawn as-is, no curve fitting).
                # Since this lane's own width is drawn FROM that same shifting
                # reference line, a big enough laneOffset jump combined with
                # the lane's own width can walk its outer edge back across
                # the reference line itself -- verified on road 429 s~92-120,
                # where this exact lane's line closes from 3.8m off the
                # centerline down to under 1m, visually crossing both the
                # centerline and the real driving-lane boundaries that also
                # ride that same reference line. Real driving lanes are left
                # alone (their crossing the centerline here is genuine
                # geometry, confirmed against an independent esmini render at
                # the same spot) -- only this decorative duplicate-marking
                # class is suppressed where it collapses onto the centerline,
                # since it isn't real pavement and the collapse produces a
                # confusing false intersection with no map meaning.
                mask_to_ref = lid != 0 and lane.type == "none"
                pts: List[Tuple[float, float]] = []
                vis: List[bool] = []
                s = s_start
                while True:
                    sc = min(s, s_end)
                    x, y, hdg = road.xy_hdg(sc)
                    # lane 0 has no width by definition -- lane_outer_offset's
                    # half-width term is naturally 0 for it, so this already
                    # gives the reference line's own position, not an edge.
                    # sec pinned explicitly: sc can legitimately equal s_end,
                    # which IS the next section's own start s -- without
                    # pinning, lane_outer_offset's lookup would silently
                    # resolve to the wrong (next) section right at that one
                    # sample (see lane_center_offset's docstring).
                    t = road.lane_outer_offset(sc, lid, sec)
                    nx, ny = -math.sin(hdg), math.cos(hdg)
                    pts.append((x + nx * t, y + ny * t))
                    vis.append(not mask_to_ref or abs(t - road.lane_offset_at(sc)) >= 2.0)
                    if sc >= s_end:
                        break
                    s += step
                mark = lane.mark_at(0.0) or lane.road_marks[0]
                section_lanes[lid] = {"pts": pts, "vis": vis, "mark": mark, "succ": lane.succ_id}

            used: set = set()
            still_open: Dict[int, dict] = {}
            for expected_lid, open_poly in open_by_expected.items():
                cand = section_lanes.get(expected_lid)
                if (cand is not None and open_poly["type"] == cand["mark"].type
                        and open_poly["color"] == cand["mark"].color):
                    open_poly["pts"].extend(cand["pts"])
                    open_poly["vis"].extend(cand["vis"])
                    used.add(expected_lid)
                    nxt = cand["succ"]
                    if nxt is None:
                        out.append(open_poly)
                    else:
                        still_open[nxt] = open_poly
                else:
                    out.append(open_poly)
            open_by_expected = still_open

            for lid, entry in section_lanes.items():
                if lid in used:
                    continue
                new_poly = {"pts": entry["pts"], "vis": entry["vis"], "type": entry["mark"].type, "color": entry["mark"].color}
                if entry["succ"] is None:
                    out.append(new_poly)
                else:
                    open_by_expected[entry["succ"]] = new_poly
        out.extend(open_by_expected.values())
        # A real map lane-offset/width-jump can land anywhere a section's own
        # sampling reaches that jump's own s (a <laneOffset> piece boundary,
        # independent of lane_section boundaries) -- not only at the seam
        # between two merged sections. Verified map-wide: 74 rendered lane-
        # mark segments still jump >2.6m (up to 4.4m) after fixing the
        # section-pinning bug above; this is what's left once that's not the
        # cause -- a genuine map discontinuity, same class HANDOFF's fix #5
        # already knew about (a road-wide lane-set shift, up to 6m). Drawn
        # as a real gap, no curve fitting over it -- see HANDOFF for why
        # interpolation was removed.
        #
        # Runs marked invisible (see mask_to_ref above) are still cut out --
        # that's a correctness fix (a false intersection with no map
        # meaning), not smoothing.
        split_out: List[dict] = []
        for poly in out:
            vis = poly.pop("vis")
            if all(vis):
                split_out.append(poly)
                continue
            pts = poly["pts"]
            i = 0
            while i < len(pts):
                if not vis[i]:
                    i += 1
                    continue
                j = i
                while j + 1 < len(pts) and vis[j + 1]:
                    j += 1
                if j > i:
                    split_out.append({"pts": pts[i:j + 1], "type": poly["type"], "color": poly["color"]})
                i = j + 1
        out = split_out

        # Stitch marks across a lane that ends (succ=None, width tapering to
        # 0 -- a real lane drop/gore, not a defect) into whatever DIFFERENT
        # lane's same-style mark picks up right there. succ_id chaining
        # above can't do this: the two are genuinely different lane objects
        # with no <link> between them, so each becomes its own polyline.
        # But as a lane's width tapers to 0, its own outer edge line
        # necessarily converges onto its neighbor's edge -- verified on
        # road 429 at s=92.01: lane -4 (yellow solid, succ=None, width
        # shrinks to 0.000003m right at its own end) stops within 0.02m of
        # where lane -5's own yellow solid mark starts (pred=-3, a
        # different lane entirely). That 2cm is sampling/float noise, not a
        # real gap -- on an actual road this reads as one continuous edge
        # stripe (the lane that disappears hands its edge line to whatever
        # is now outermost), so it's stitched into one polyline here.
        # Rolled back to 0.1m. Raising it to 1.0m didn't help the OTHER gap
        # the user then found on this same road (two yellow-solid marks
        # ~3.8m apart, s=92.0 area) -- that one is still bigger than 1.0m
        # too, so it was never going to be caught by this stitch either
        # way, and 1.0m only adds risk of false-joining a real defect
        # elsewhere in the map. That ~3.8m gap needs its own investigation
        # (it's a different mark pair than the 0.02m case this stitch was
        # written for), not a bigger tolerance here.
        STITCH_TOLERANCE_M = 0.1
        merged = True
        while merged:
            merged = False
            for i, a in enumerate(out):
                if len(a["pts"]) < 1:
                    continue
                ax, ay = a["pts"][-1]
                for j, b in enumerate(out):
                    if i == j or a["type"] != b["type"] or a["color"] != b["color"] or not b["pts"]:
                        continue
                    bx, by = b["pts"][0]
                    if math.hypot(ax - bx, ay - by) <= STITCH_TOLERANCE_M:
                        a["pts"] = a["pts"] + b["pts"]
                        out.pop(j)
                        merged = True
                        break
                if merged:
                    break
        return out

    def signal_xy(self, signal_id: int) -> Optional[Tuple[float, float]]:
        """World (x, y) of a <signal>, resolved from its parent road's centerline
        offset by its lateral t. None if the id or its road is unknown."""
        info = self.signals.get(signal_id)
        if info is None:
            return None
        road_id, s, t = info
        road = self.roads.get(road_id)
        if road is None:
            return None
        x, y, hdg = road.xy_hdg(s)
        nx, ny = -math.sin(hdg), math.cos(hdg)
        return x + nx * t, y + ny * t

    def nearest_stop_line(self, x: float, y: float, max_dist: float = 60.0) -> Optional[dict]:
        """Nearest parsed stop-line object to (x, y), or None beyond max_dist.
        710 <object name="*StopLine*"> markers exist in this map with real
        (s, t, hdg) placement -- brute force is fine, this runs a handful of
        times at startup, not per control tick.

        60m, not the original 15m: verified map-wide, 53 of 214 controllers
        (a quarter) have their own REAL stop line farther than 15m from the
        controller's own (averaged signal-head) position -- up to 57m, for
        a large approach/intersection where the signal mast sits well back
        from the actual stop bar -- and were falling back to controller_xy
        (the signal head itself, not where the car needs to stop) as a
        result. The car then braked toward that fallback point, which reads
        as "stopping too far away" versus the real stop line every one of
        those 53 lights actually has. 60m covers the observed max with a
        small margin; every controller's median real distance is ~1.4m, so
        raising this doesn't risk matching some unrelated intersection's
        stop line instead -- there's nothing else nearby to steal the match
        away from the genuine one."""
        best, best_d = None, max_dist
        for sl in self.stop_lines:
            d = math.hypot(sl["x"] - x, sl["y"] - y)
            if d < best_d:
                best, best_d = sl, d
        return best

    def controller_xy(self, controller_id: int) -> Optional[Tuple[float, float]]:
        """Representative green/arrow head position for a bridge controller id.

        Some groups have relocated red/yellow heads on another approach;
        averaging their coordinates incorrectly selects the opposite stop line.
        Raw RDB ids identify heads; its ctrlId identifies this group.
        """
        members = self.controllers.get(controller_id)
        if not members:
            return None
        green = [sid for sid in members if self.signal_types.get(sid,(None,None))[0]=='1000012']
        pts = [p for p in (self.signal_xy(sid) for sid in (green or members)) if p is not None]
        if not pts:
            return None
        return sum(p[0] for p in pts) / len(pts), sum(p[1] for p in pts) / len(pts)

    def controller_stop_xy(self, controller_id: int) -> Optional[Tuple[float, float]]:
        """World (x, y) of the real stop-line object nearest this controller's
        signal group, or None if none is within range. This is the position
        that actually matters for braking -- the signal head itself is
        typically mounted off to the side and/or overhead, not where the car
        needs to stop."""
        xy = self.controller_xy(controller_id)
        if xy is None:
            return None
        sl = self.nearest_stop_line(xy[0], xy[1])
        return (sl["x"], sl["y"]) if sl else None

    def controller_allows_lane(self, controller_id: int, road_id: Optional[str],
                                lane_id: Optional[int]) -> bool:
        """Whether this signal group's <validity> covers the lane the ego is
        actually in.

        OpenDRIVE lets a signal declare the lane span it governs, which is how
        a dedicated left-turn head is distinguished from the through heads on
        the same mast. 148 of this map's signals carry one. Without it the
        controller trusts whatever light VTD names, filtered only by distance
        and bearing, so a turn-arrow beside the through lane is indistinguishable
        from the signal that actually applies.

        Only declarations on the ego's OWN road can be compared -- a lane id
        means nothing across roads -- and a missing declaration allows, since
        there is no data to contradict the simulator with."""
        members = self.controllers.get(controller_id)
        if not members or road_id is None or lane_id is None:
            return True
        spans = []
        for sid in members:
            v = self.signal_validity.get(sid)
            info = self.signals.get(sid)
            if v is None or info is None or info[0] != road_id:
                continue
            spans.append(v)
        if not spans:
            return True
        return any(min(a, b) <= lane_id <= max(a, b) for a, b in spans)

    def controllers_for_lane(self, road_id: Optional[str],
                              lane_id: Optional[int]) -> list:
        """Which signal controllers declare they govern this lane.

        The counterpart to controller_allows_lane: when the light VTD named
        is not ours, this says which one is. Empty means no head on this road
        declares the lane, and the simulator's choice is all there is.
        """
        if road_id is None or lane_id is None:
            return []
        out = []
        for cid, members in self.controllers.items():
            for sid in members:
                v = self.signal_validity.get(sid)
                info = self.signals.get(sid)
                if v is None or info is None or info[0] != road_id:
                    continue
                if min(v) <= lane_id <= max(v):
                    out.append(cid)
                    break
        return sorted(out)

    @staticmethod
    def _lane_at_offset(road: "Road", s: float, t: float) -> Optional[int]:
        """Which driving lane a painted marking at lateral offset t sits in."""
        sec = road.lane_section_at(s)
        if sec is None:
            return None
        best, bestd = None, 1e9
        for lid, ln in sec.lanes.items():
            if ln.type != "driving" or lid == 0:
                continue
            try:
                c = road.lane_center_offset(s, lid, sec)
                w = ln.width_at(s - sec.s)
            except Exception:
                continue
            if abs(t - c) <= max(w, 0.1) / 2.0 + 0.2 and abs(t - c) < bestd:
                best, bestd = lid, abs(t - c)
        return best

    def controller_records(self) -> List[dict]:
        """id/x/y/hdg for every <controller>, plus its resolved stop line
        (stopX/stopY/stopHdg, nullable) for map visualization."""
        out = []
        for cid, members in self.controllers.items():
            xy = self.controller_xy(cid)
            if xy is None:
                continue
            hdg = 0.0
            ordered = sorted(members, key=lambda sid: self.signal_types.get(sid,(None,None))[0] != "1000012")
            for sid in ordered:
                info = self.signals.get(sid)
                if info and info[0] in self.roads:
                    _x, _y, hdg = self.roads[info[0]].xy_hdg(info[1])
                    break
            rec = {"id": cid, "x": xy[0], "y": xy[1], "hdg": hdg}
            sl = self.nearest_stop_line(xy[0], xy[1])
            if sl:
                rec.update(stopX=sl["x"], stopY=sl["y"], stopHdg=sl["hdg"])
            validities = [self.signal_validity[sid] for sid in members if sid in self.signal_validity]
            if validities:
                rec["fromLane"], rec["toLane"] = validities[0]
            out.append(rec)
        return out

    def signal_records(self) -> List[dict]:
        """id/x/y/hdg for every parsed <signal>, for map visualization -- hdg
        is the parent road's heading at that s (signal is offset by t from
        there, same as signal_xy)."""
        out = []
        for sid, (road_id, s, t) in self.signals.items():
            road = self.roads.get(road_id)
            if road is None:
                continue
            x, y, hdg = road.xy_hdg(s)
            nx, ny = -math.sin(hdg), math.cos(hdg)
            out.append({"id": sid, "x": x + nx * t, "y": y + ny * t, "hdg": hdg})
        return out

    def nearest_road_s(self, x: float, y: float, step: float = 2.0) -> Tuple[str, float, float]:
        """Brute-force nearest (road_id, s, dist) using the road reference line."""
        best = (None, 0.0, float("inf"))
        for rid, road in self.roads.items():
            pts = self.sample_road(rid, lane_id=0, step=max(step, road.length / 40 if road.length > 0 else step))
            for i, (px, py, _h) in enumerate(pts):
                d = (px - x) ** 2 + (py - y) ** 2
                if d < best[2]:
                    s_guess = i * (road.length / max(1, len(pts) - 1))
                    best = (rid, s_guess, d)
        rid, s, d2 = best
        return rid, s, math.sqrt(d2)

    # -- lane-level graph / routing --------------------------------------
    # Node = (road_id, lane_id). Lane sign IS the direction of travel
    # (negative = increasing s, per OpenDRIVE/RHT convention already used
    # throughout this file), so a node fully determines both position and
    # heading of travel -- no separate "forward" flag needed.
    LANE_CHANGE_PENALTY = 15.0   # extra cost beyond distance, discourages needless changes
    # a car doesn't merge over in its own length -- needs room to swing the
    # body across sideways at a shallow angle. ~3.5x ego length is a common
    # rule-of-thumb minimum for a single-lane shift at low/moderate speed.
    MIN_LANE_CHANGE_LEN = EGO_LENGTH_M * 3.5
    # This map has real gaps in its link/junction-connection metadata: some
    # roads' <link> has no <predecessor>/<successor> at all, and some
    # <junction> elements are missing a <connection> for one of their
    # incoming roads (verified example: junction 14 lists connections for
    # incomingRoad 304 and 100, but road 1139's predecessor also points at
    # junction 14 with no matching connection anywhere). In every verified
    # case the road's own endpoint nonetheless sits within 0.05m of some
    # OTHER road's start/end (the reference viewer, drawtonomy, evidently
    # bridges these the same way -- it shows the same map as fully
    # connected despite carrying the identical XML gaps). The nearest
    # unrelated endpoint in every verified case was >9m away, so 1.0m is a
    # safe tolerance: tight enough to reject coincidence, loose enough to
    # catch every real gap seen so far.
    GEOMETRIC_LINK_TOLERANCE_M = 1.0

    def _endpoint_index(self) -> List[Tuple[str, str, float, float]]:
        """(road_id, 'start'|'end', x, y) for every road's own reference-line
        endpoints (not lane-shifted) -- built once, used to bridge links the
        XML doesn't actually declare. See GEOMETRIC_LINK_TOLERANCE_M."""
        idx = getattr(self, "_endpoint_idx_cache", None)
        if idx is None:
            idx = []
            for rid, r in self.roads.items():
                if r.length <= 0:
                    continue
                x0, y0, _ = r.xy_hdg(0.0)
                x1, y1, _ = r.xy_hdg(r.length)
                idx.append((rid, "start", x0, y0))
                idx.append((rid, "end", x1, y1))
            self._endpoint_idx_cache = idx
        return idx

    def _geometric_endpoint_match(self, from_road_id: str, pt: Tuple[float, float]
                                   ) -> Optional[Tuple[str, str]]:
        """Nearest other road whose start/end physically coincides with `pt`,
        within GEOMETRIC_LINK_TOLERANCE_M -- the drawtonomy-style fallback
        used when this road's real <link>/<junction> data doesn't cover the
        transition (see GEOMETRIC_LINK_TOLERANCE_M's comment)."""
        best = None
        best_d = self.GEOMETRIC_LINK_TOLERANCE_M
        px, py = pt
        for rid, end_tag, x, y in self._endpoint_index():
            if rid == from_road_id:
                continue
            d = math.hypot(x - px, y - py)
            if d < best_d:
                best_d = d
                best = (rid, end_tag)
        return best

    @staticmethod
    def _strict_lane_link(road, s_from, lane_id, s_to):
        """Resolve a physical lane, without reusing an ID after its link ends."""
        a=road.lane_section_at(s_from);b=road.lane_section_at(s_to)
        if a is None or b is None:return None
        first=road.lane_sections.index(a);last=road.lane_sections.index(b)
        direction=1 if last>=first else -1
        current=lane_id
        for i in range(first,last,direction):
            lane=road.lane_sections[i].lanes.get(current)
            if lane is None:return None
            current=lane.succ_id if direction>0 else lane.pred_id
            if current is None:return None
        lane=b.lanes.get(current)
        return current if lane is not None and lane.type=="driving" else None

    def route_arrow_conflicts(self, segments):
        conflicts=[]
        for current,nxt in zip(segments,segments[1:]):
            rid,start,end,source,target=current
            nid,ns,ne,nsource,ntarget=nxt
            if rid==nid:continue
            exit_lane=self._feeding_lane(rid,nid,nsource)
            if exit_lane is None:
                exit_lane=self._strict_lane_link(self.roads[rid],start,target,end)
            if exit_lane is None or self._movement_allowed(rid,exit_lane,nid,nsource):continue
            road=self.roads[rid];other=self.roads[nid]
            h=road.xy_hdg(end)[2]+(math.pi if exit_lane>0 else 0)
            nh=other.xy_hdg(other.length if nsource<0 else 0)[2]+(math.pi if nsource>0 else 0)
            x,y,_=road.point_at(end,exit_lane)
            conflicts.append({"road":rid,"lane":exit_lane,"nextRoad":nid,
                              "movement":movement_kind(h,nh),
                              "allowed":sorted(self.lane_arrows.get((rid,exit_lane),())),
                              "x":x,"y":y,"policy":"KEEP_SCENARIO_ROUTE"})
        return conflicts

    def _routing_movement_allowed(self, rid, exit_lid, nid, nlane):
        if self._movement_allowed(rid, exit_lid, nid, nlane):
            return True
        # Preserve the supplied scenario when paint contradicts every real
        # lane connection for this movement; expose that conflict in the UI.
        road=self.roads[rid];next_road=self.roads[nid]
        forward=exit_lid<0
        link=road.successor if forward else road.predecessor
        junction=self.junctions.get(link.get("elementId")) if isinstance(link,dict) and link.get("elementType")=="junction" else None
        if junction is None:return True
        wanted=movement_kind(road.xy_hdg(road.length if forward else 0)[2]+(0 if forward else math.pi),
                             next_road.xy_hdg(next_road.length if nlane<0 else 0)[2]+(0 if nlane<0 else math.pi))
        sec=road.lane_section_at(road.length if forward else 0)
        for connection in junction.connections:
            if connection["incomingRoad"]!=rid:continue
            other=self.roads.get(connection["connectingRoad"])
            if other is None:continue
            for source,target in connection["laneLinks"]:
                lane=sec.lanes.get(source)
                if lane is None or lane.type!="driving" or (source<0)!=forward:continue
                target_sec=other.lane_section_at(0 if target<0 else other.length)
                target_lane=target_sec.lanes.get(target)
                if target_lane is None or target_lane.type!="driving":continue
                kind=movement_kind(road.xy_hdg(road.length if forward else 0)[2]+(0 if forward else math.pi),
                                   other.xy_hdg(other.length if target<0 else 0)[2]+(0 if target<0 else math.pi))
                if kind==wanted and self._movement_allowed(rid,source,other.id,target):
                    return False
        return True

    def _movement_allowed(self, rid: str, exit_lid: Optional[int], nid: str, nlane: int) -> bool:
        """Does the arrow painted in this lane permit this turn?

        Only constrains where the map actually paints an arrow; a lane with
        no marking is unrestricted, since there is no instruction to obey."""
        allowed = self.lane_arrows.get((rid, exit_lid))
        if not allowed:
            return True
        road, nroad = self.roads.get(rid), self.roads.get(nid)
        if road is None or nroad is None or exit_lid is None:
            return True
        fwd = exit_lid < 0
        try:
            h_in = road.point_at(road.length if fwd else 0.0, exit_lid)[2]
            nfwd = nlane < 0
            if str(nroad.junction) == "-1":
                # An ordinary road join does not complete the indicated turn.
                return True
            # Classify the completed connector, not its initial tangent,
            # which usually still points straight along the approach.
            h_out = nroad.xy_hdg(nroad.length if nfwd else 0.0)[2]
        except Exception:
            return True
        if not fwd:
            h_in += math.pi
        if nlane > 0:
            h_out += math.pi
        return movement_kind(h_in, h_out) in allowed

    def _lane_neighbors(self, node: Tuple[str, int]) -> List[Tuple[Tuple[str, int], float]]:
        cache = getattr(self, "_lane_nbr_cache", None)
        if cache is None:
            cache = self._lane_nbr_cache = {}
        if node in cache:
            return cache[node]

        road_id, lane_id = node
        road = self.roads[road_id]
        forward = lane_id < 0
        out: List[Tuple[Tuple[str, int], float]] = []

        # continue onto the next road (direct link, or through a junction via
        # its real laneLink) -- only from a lane that actually reaches this
        # road's exit side; a lane that only exists near the entry (e.g. one
        # that gets dropped) can't be used to leave
        exit_lid = road.exit_lane_from(lane_id, forward)
        if exit_lid is not None:
            link = road.successor if forward else road.predecessor
            linked = False
            if link is not None:
                if link["elementType"] == "road":
                    nid = link["elementId"]
                    nroad = self.roads.get(nid)
                    if nroad is not None:
                        next_forward = link.get("contactPoint", "start") == "start"
                        entries = nroad.entry_lane_ids(next_forward)
                        if entries:
                            # Earlier version of this comment claimed OpenDRIVE doesn't
                            # carry a laneLink for plain road-to-road links -- WRONG, it
                            # does: <lane><link><predecessor/successor id=.../></lane>
                            # covers this too (not just junction laneLinks), just wasn't
                            # being parsed. Prefer it when present and it actually names
                            # a real entry lane of the next road; only fall back to the
                            # geometric nearest-entry-point guess when it's missing.
                            # Verified against the map: where both exist, they agree
                            # 639/650 times -- the 11 disagreements are all the same
                            # off-by-one shape (e.g. XML says -4, geometry guessed -3),
                            # i.e. the geometric fallback really was wrong there, not a
                            # coincidental style difference. Also still needed for the
                            # 224/1054 direct road-to-road links that carry no laneLink
                            # at all (e.g. road 568 exits into 429's lane 3, 0.01m away
                            # -- same-number would have guessed lane 1, 6.4m off).
                            exit_sec = road.lane_sections[-1] if forward else road.lane_sections[0]
                            exit_lane = exit_sec.lanes.get(exit_lid)
                            xml_target = (exit_lane.succ_id if forward else exit_lane.pred_id) if exit_lane else None
                            if xml_target is not None and xml_target in entries:
                                target = xml_target
                            else:
                                exit_pt = road.point_at(road.length if forward else 0.0, exit_lid)
                                entry_s = 0.0 if next_forward else nroad.length
                                target = min(
                                    entries,
                                    key=lambda lid: math.hypot(
                                        nroad.point_at(entry_s, lid)[0] - exit_pt[0],
                                        nroad.point_at(entry_s, lid)[1] - exit_pt[1],
                                    ),
                                )
                            pen = (0.0 if self._routing_movement_allowed(road_id, exit_lid, nid, target)
                                   else ARROW_VIOLATION_PENALTY)
                            if pen == 0.0:
                                out.append(((nid, target), nroad.length))
                            linked = True
                elif link["elementType"] == "junction":
                    junction = self.junctions.get(link["elementId"])
                    if junction is not None:
                        for c in junction.connections:
                            if c["incomingRoad"] != road_id:
                                continue
                            croad = self.roads.get(c["connectingRoad"])
                            if croad is None:
                                continue
                            for frm, to in c["laneLinks"]:
                                # laneLink's own contactPoint tells us which end of the
                                # connecting road we enter; "start" -> forward there
                                c_forward = c["contactPoint"] == "start"
                                if to not in croad.entry_lane_ids(c_forward):
                                    continue
                                # A turn lane that only appears near the junction is
                                # nobody's chained exit, so a connector fed by it is
                                # unreachable however the graph is searched. On road
                                # 429 that hid the left turn onto 420 completely, and
                                # the router went 580 m round a 37 m hop to obey a
                                # waypoint on the far side.
                                #
                                # Physically the car moves into it the ordinary way:
                                # a lane change, shortly before the junction, where
                                # the markings allow one. So a connector fed by a lane
                                # ADJACENT to our exit lane is offered too, at the cost
                                # of that change -- and only when the road actually
                                # permits it there.
                                if frm == exit_lid:
                                    hop = 0.0
                                elif (abs(frm - exit_lid) == 1
                                      and (frm > 0) == (exit_lid > 0)
                                      and road.legal_lane_change_run(exit_lid, frm)
                                      >= self.MIN_LANE_CHANGE_LEN):
                                    hop = self.LANE_CHANGE_PENALTY
                                else:
                                    continue
                                pen = 0.0 if self._routing_movement_allowed(
                                    road_id, frm, c["connectingRoad"], to) else ARROW_VIOLATION_PENALTY
                                if pen == 0.0:
                                    out.append(((c["connectingRoad"], to),
                                                croad.length + hop))
                                linked = True

            if not linked:
                # No usable <link>, or a <junction> link whose <connection>
                # table doesn't cover this incoming road/lane -- bridge it
                # geometrically instead (see GEOMETRIC_LINK_TOLERANCE_M).
                exit_ref_pt = road.xy_hdg(road.length if forward else 0.0)[:2]
                match = self._geometric_endpoint_match(road_id, exit_ref_pt)
                if match is not None:
                    nid, matched_end = match
                    nroad = self.roads[nid]
                    next_forward = matched_end == "start"
                    entries = nroad.entry_lane_ids(next_forward)
                    if entries:
                        exit_pt = road.point_at(road.length if forward else 0.0, exit_lid)
                        entry_s = 0.0 if next_forward else nroad.length
                        target = min(
                            entries,
                            key=lambda lid: math.hypot(
                                nroad.point_at(entry_s, lid)[0] - exit_pt[0],
                                nroad.point_at(entry_s, lid)[1] - exit_pt[1],
                            ),
                        )
                        if self._routing_movement_allowed(road_id, exit_lid, nid, target):
                            out.append(((nid, target), nroad.length))

        # lane-change to the adjacent lane on the same side of this road --
        # from the pool of every lane that exists ANYWHERE along it (a lane
        # that only appears partway, like a dedicated turn lane, can only be
        # reached this way, not entered from the previous road). Gated by
        # legal_lane_change_run so a lane pair with no long-enough legal
        # (non-"none") window anywhere on the road just isn't offered --
        # forces the router to find the change somewhere it's actually
        # allowed instead of always assuming physical adjacency is enough.
        if road.length >= self.MIN_LANE_CHANGE_LEN:
            pool = road.all_driving_lane_ids()
            same_side = sorted((i for i in pool if (i > 0) == (lane_id > 0)), key=abs)
            if lane_id in same_side:
                idx = same_side.index(lane_id)
                w = road.length + self.LANE_CHANGE_PENALTY
                if idx > 0 and road.legal_lane_change_run(lane_id, same_side[idx - 1]) >= self.MIN_LANE_CHANGE_LEN:
                    out.append(((road_id, same_side[idx - 1]), w))
                if idx + 1 < len(same_side) and road.legal_lane_change_run(lane_id, same_side[idx + 1]) >= self.MIN_LANE_CHANGE_LEN:
                    out.append(((road_id, same_side[idx + 1]), w))

        cache[node] = out
        return out

    def lane_dijkstra(self, start: Tuple[str, int], goal_road,
                       ) -> Tuple[Dict, Dict[Tuple[str, int], Tuple[str, int]]]:
        """Dijkstra from a (road, lane) start node over the lane graph.
        Returns (cost-to-every-lane reached on goal_road, full predecessor
        tree) -- ALL reachable goal lanes are kept, not just the cheapest
        one, so a caller optimizing several legs at once (see
        lane_route_multi) can pick whichever is globally best once it also
        knows the cost of continuing from there."""
        # goal_road may be one road id or a set of them: a waypoint is an
        # approximate place, not a particular carriageway, so any road that
        # passes near it will do (see snap_waypoint_candidates).
        goals = ({goal_road} if isinstance(goal_road, str)
                 else set(goal_road))
        multi = not isinstance(goal_road, str)

        dist = {start: 0.0}
        prev: Dict[Tuple[str, int], Tuple[str, int]] = {}
        pq = [(0.0, start)]
        visited = set()
        found: Dict = {}
        while pq:
            d, node = heapq.heappop(pq)
            if node in visited:
                continue
            visited.add(node)
            if node[0] in goals:
                found[node if multi else node[1]] = d
                continue
            for nxt, w in self._lane_neighbors(node):
                nd = d + w
                if nxt not in dist or nd < dist[nxt]:
                    dist[nxt] = nd
                    prev[nxt] = node
                    heapq.heappush(pq, (nd, nxt))
        return found, prev

    # How far past the nearest road a waypoint may be pulled to land on an
    # ordinary one instead of a junction connector.
    #
    # A waypoint says "go through here". Snapped to the nearest reference
    # line it can land inside an intersection, on one of the short connector
    # roads that only exist to join two ordinary roads -- and there is no
    # lane-level route from one connector to another, because a junction is
    # entered and left by the roads around it. route_pretest.csv put two
    # waypoints inside junction 89 that way and the router gave up with "no
    # lane-level route reaches road 3087".
    #
    # The ordinary road was 7.2 m from that waypoint against the connector's
    # 2.1 m, which is well inside the width of the junction itself. So a
    # connector only wins if nothing ordinary is reasonably close.
    WAYPOINT_OFF_JUNCTION_M = 25.0

    def snap_waypoint(self, x: float, y: float):
        """(road, s, distance) for a waypoint, preferring an ordinary road.

        Falls back to the plain nearest road when everything nearby is a
        junction connector -- some waypoints really are inside one, and a
        route that starts badly is better than one that will not build.
        """
        best = self.nearest_road_s(x, y)
        rid, _s, _d = best
        road = self.roads.get(rid)
        if road is not None and str(getattr(road, "junction", "-1")) in ("-1", "None"):
            return best

        near = None
        for cand_id, cand in self.roads.items():
            if str(getattr(cand, "junction", "-1")) not in ("-1", "None"):
                continue
            try:
                n = max(2, int(cand.length / 5.0))
                bd, bs = 1e18, 0.0
                for k in range(n + 1):
                    ss = cand.length * k / n
                    rx, ry, _h = cand.xy_hdg(ss)
                    dd = (rx - x) ** 2 + (ry - y) ** 2
                    if dd < bd:
                        bd, bs = dd, ss
                d = math.sqrt(bd)
                if d > self.WAYPOINT_OFF_JUNCTION_M:
                    continue
                if not [l for l in cand.driving_lane_ids(bs) if l != 0]:
                    continue
                if near is None or d < near[2]:
                    near = (cand_id, bs, d)
            except Exception:
                continue
        return near if near is not None else best

    # How far from a waypoint a road may be and still count as "we went
    # through there".
    #
    # The organisers' note is explicit: the waypoints are fitted by hand to
    # the start and end of each junction, they are approximate positions, and
    # the lane they land in means nothing -- their example is a waypoint
    # given in lane 3 at a left turn that has to be taken from lane 1. They
    # are not points to be driven over.
    #
    # Treating one as a road to be reached is what sent the route 580 m round
    # a 37 m hop at road 429: the waypoint snapped to a carriageway whose
    # left-turn lane the lane graph cannot enter, so the router obeyed by
    # going the long way round to touch that exact road.
    #
    # 35 m covers a junction's own width, which is the scale the waypoints
    # were placed at.
    WAYPOINT_NEAR_M = 35.0

    def snap_waypoint_candidates(self, x: float, y: float):
        """Every road that passes near a waypoint, nearest first.

        Ordinary roads only. A junction connector is a fragment inside an
        intersection -- routing "to" one over-constrains the answer in
        exactly the way the organisers say not to -- and any connector worth
        using will be found by the router on its way between two ordinary
        roads anyway.
        """
        out = []
        for rid, road in self.roads.items():
            if str(getattr(road, "junction", "-1")) not in ("-1", "None"):
                continue
            try:
                n = max(2, int(road.length / 5.0))
                best, bs = 1e18, 0.0
                for k in range(n + 1):
                    ss = road.length * k / n
                    rx, ry, _h = road.xy_hdg(ss)
                    dd = (rx - x) ** 2 + (ry - y) ** 2
                    if dd < best:
                        best, bs = dd, ss
                d = math.sqrt(best)
                if d > self.WAYPOINT_NEAR_M:
                    continue
                if not [l for l in road.driving_lane_ids(bs) if l != 0]:
                    continue
                out.append((rid, bs, d))
            except Exception:
                continue
        out.sort(key=lambda t: t[2])
        if not out:
            out = [self.snap_waypoint(x, y)]
        return out

    # ---------------------------------------------------------------- lane graph, by section
    #
    # A lane id means something only inside one <laneSection>. OpenDRIVE
    # renumbers at every section boundary, so a node of (road, lane) is
    # ambiguous the moment a road has more than one section -- 74 of this
    # map's 651 roads -- and a lane that BEGINS partway, which is what every
    # dedicated turn lane does, is the continuation of nothing and so cannot
    # be reached at all. 44 roads have 71 such lanes. That is why the router
    # drove 580 m round a 37 m hop at road 429: the left turn was fed by a
    # turn lane it had no way into.
    #
    # Indexing the node by section as well removes the ambiguity and the
    # special cases with it. Every lane in every section is its own node;
    # moving between them is either a lane change (sideways, within one
    # section) or simply continuing (into the next section, along the link
    # OpenDRIVE already records). The junction laneLinks are written in terms
    # of the boundary section's ids, so they now match exactly.

    def _sections_in_travel_order(self, road, forward: bool):
        """Section indices in the order they are driven, with each one's span."""
        n = len(road.lane_sections)
        bounds = []
        for k in range(n):
            s0 = road.lane_sections[k].s
            s1 = road.lane_sections[k + 1].s if k + 1 < n else road.length
            bounds.append((s0, s1))
        order = list(range(n)) if forward else list(reversed(range(n)))
        return order, bounds

    def _sec_lane_change_ok(self, road, k, a, b) -> bool:
        """May we move between two lanes inside section k?"""
        n = len(road.lane_sections)
        s0 = road.lane_sections[k].s
        s1 = road.lane_sections[k + 1].s if k + 1 < n else road.length
        if s1 - s0 < 1.0:
            return False
        for f in (0.25, 0.5, 0.75):
            try:
                if road.lane_change_legal_at(s0 + (s1 - s0) * f, a, b):
                    return True
            except Exception:
                continue
        return False

    def _sec_neighbors(self, node):
        """(road, section, lane) -> [((road, section, lane), cost), ...]"""
        cache = getattr(self, "_sec_nbr_cache", None)
        if cache is None:
            cache = self._sec_nbr_cache = {}
        if node in cache:
            return cache[node]

        rid, k, lid = node
        road = self.roads.get(rid)
        out = []
        if road is None or not (0 <= k < len(road.lane_sections)):
            cache[node] = out
            return out
        forward = lid < 0
        sec = road.lane_sections[k]
        n = len(road.lane_sections)
        s0 = sec.s
        s1 = road.lane_sections[k + 1].s if k + 1 < n else road.length
        span = max(s1 - s0, 0.1)

        # sideways, within this section
        here = sorted((i for i, ln in sec.lanes.items()
                       if i != 0 and ln.type == "driving" and (i > 0) == (lid > 0)),
                      key=abs)
        if lid in here:
            i = here.index(lid)
            for j in (i - 1, i + 1):
                if 0 <= j < len(here) and self._sec_lane_change_ok(road, k, lid, here[j]):
                    out.append(((rid, k, here[j]), span + self.LANE_CHANGE_PENALTY))

        # onward: the next section, or off the end of the road
        nk = k + 1 if forward else k - 1
        if 0 <= nk < n:
            ln = sec.lanes.get(lid)
            want = (ln.succ_id if forward else ln.pred_id) if ln else None
            nxt = road.lane_sections[nk]
            cand = None
            if want is not None and want in nxt.lanes and nxt.lanes[want].type == "driving":
                cand = want
            else:
                # The map records nothing here. An earlier version of this
                # guessed that the same number continues, which is exactly
                # wrong: 90 of the 92 unlinked boundaries are a lane tapering
                # to nothing, and inventing a successor for those drove the
                # path into lanes that end. Ask the ground instead -- which
                # strip on the far side covers the same tarmac. Where the lane
                # has tapered away there is no strip and no successor, which
                # is the right answer.
                cand = (road.lane_successor_by_strip(k, lid) if forward
                        else road.lane_predecessor_by_strip(k, lid))
            if cand is not None:
                out.append(((rid, nk, cand), span))
        else:
            link = road.successor if forward else road.predecessor
            if isinstance(link, dict):
                if link.get("elementType") == "road":
                    nid = link["elementId"]
                    nroad = self.roads.get(nid)
                    if nroad is not None:
                        nfwd = link.get("contactPoint", "start") == "start"
                        nk2 = 0 if nfwd else len(nroad.lane_sections) - 1
                        entries = [i for i, l2 in nroad.lane_sections[nk2].lanes.items()
                                   if i != 0 and l2.type == "driving" and (i < 0) == nfwd]
                        if entries:
                            ln = sec.lanes.get(lid)
                            xml_t = (ln.succ_id if forward else ln.pred_id) if ln else None
                            if xml_t in entries:
                                target = xml_t
                            else:
                                ex = road.point_at(s1 if forward else s0, lid)
                                es = 0.0 if nfwd else nroad.length
                                target = min(entries, key=lambda t: math.hypot(
                                    nroad.point_at(es, t)[0] - ex[0],
                                    nroad.point_at(es, t)[1] - ex[1]))
                            pen = (0.0 if self._routing_movement_allowed(rid, lid, nid, target)
                                   else ARROW_VIOLATION_PENALTY)
                            if pen == 0.0:
                                out.append(((nid, nk2, target), span + nroad.length))
                elif link.get("elementType") == "junction":
                    junction = self.junctions.get(link["elementId"])
                    if junction is not None:
                        for c in junction.connections:
                            if c["incomingRoad"] != rid:
                                continue
                            croad = self.roads.get(c["connectingRoad"])
                            if croad is None:
                                continue
                            cfwd = c["contactPoint"] == "start"
                            ck = 0 if cfwd else len(croad.lane_sections) - 1
                            for frm, to in c["laneLinks"]:
                                if frm != lid:
                                    continue
                                cl = croad.lane_sections[ck].lanes.get(to)
                                if cl is None or cl.type != "driving":
                                    continue
                                pen = (0.0 if self._routing_movement_allowed(
                                    rid, lid, c["connectingRoad"], to)
                                    else ARROW_VIOLATION_PENALTY)
                                if pen == 0.0:
                                    out.append(((c["connectingRoad"], ck, to),
                                                span + croad.length))
        cache[node] = out
        return out

    def sec_dijkstra(self, start, goal_roads):
        """Cheapest way from a section-lane node to any road in goal_roads."""
        goals = {goal_roads} if isinstance(goal_roads, str) else set(goal_roads)
        dist = {start: 0.0}
        prev = {}
        pq = [(0.0, start)]
        seen = set()
        found = {}
        while pq:
            d, node = heapq.heappop(pq)
            if node in seen:
                continue
            seen.add(node)
            if node[0] in goals:
                found[node] = d
                continue
            for nxt, w in self._sec_neighbors(node):
                nd = d + w
                if nxt not in dist or nd < dist[nxt]:
                    dist[nxt] = nd
                    prev[nxt] = node
                    heapq.heappush(pq, (nd, nxt))
        return found, prev

    def lane_route_multi_sec(self, waypoints: List[Tuple[float, float]]
                              ) -> List[Tuple[str, float, float, int, int]]:
        """Route through the waypoints over the section-indexed lane graph.

        Same contract as lane_route_multi -- (road, s_from, s_to, lane_from,
        lane_to) segments, lane_from != lane_to meaning "blend across this
        stretch" -- but built on nodes that name the lane section too, so a
        turn lane that appears partway is an ordinary node reached by an
        ordinary lane change instead of something the graph cannot express.

        Segments come out one per section traversed, which is finer than
        before and is what lets a lane change sit in the section it actually
        happens in.
        """
        start_snap = self.snap_waypoint(*waypoints[0])
        cand_sets = [self.snap_waypoint_candidates(x, y) for x, y in waypoints[1:]]
        cand_roads = [{c[0] for c in cands} for cands in cand_sets]
        cand_s = [{c[0]: c[1] for c in cands} for cands in cand_sets]

        r0, s0, _ = start_snap
        road0 = self.roads[r0]
        k0 = road0.lane_section_index_at(s0)
        layer = {}
        for lid, ln in road0.lane_sections[k0].lanes.items():
            if lid != 0 and ln.type == "driving":
                layer[(r0, k0, lid)] = 0.0
        if not layer:
            raise ValueError(f"road {r0} has no driving lane at the start")

        all_layers = []
        for i in range(len(waypoints) - 1):
            goals = cand_roads[i]
            new_layer = {}
            for start_node, cost_so_far in layer.items():
                found, prev = self.sec_dijkstra(start_node, goals)
                for goal_node, leg_cost in found.items():
                    total = cost_so_far + leg_cost
                    if goal_node not in new_layer or total < new_layer[goal_node][0]:
                        new_layer[goal_node] = (total, start_node, prev)
            if not new_layer:
                raise ValueError(
                    "no lane-level route reaches any road near waypoint %d "
                    "(tried %s)" % (i + 1, sorted(goals)))
            all_layers.append(new_layer)
            layer = {n: v[0] for n, v in new_layer.items()}

        best = min(layer, key=lambda n: layer[n])
        chosen = best
        leg_paths = []
        for i in reversed(range(len(waypoints) - 1)):
            _t, start_node, prev = all_layers[i][chosen]
            node = chosen
            path = [node]
            while node in prev:
                node = prev[node]
                path.append(node)
            path.reverse()
            leg_paths.append(path)
            chosen = start_node
        leg_paths.reverse()

        nodes = []
        for path in leg_paths:
            first = 1 if nodes and path and nodes[-1] == path[0] else 0
            nodes.extend(path[first:])

        end_road = best[0]
        end_s = cand_s[-1].get(end_road)
        if end_s is None:
            end_s = 0.0

        # turn the node walk into segments: one per section entered, with a
        # lane change showing up as two nodes in the same (road, section)
        segs: List[Tuple[str, float, float, int, int]] = []
        i = 0
        while i < len(nodes):
            rid, k, lid = nodes[i]
            road = self.roads[rid]
            n = len(road.lane_sections)
            forward = lid < 0
            a = road.lane_sections[k].s
            b = road.lane_sections[k + 1].s if k + 1 < n else road.length
            s_from, s_to = (a, b) if forward else (b, a)
            if i == 0:
                s_from = start_snap[1]
            # gather every lane change that happens inside this same section
            j = i
            while (j + 1 < len(nodes) and nodes[j + 1][0] == rid
                   and nodes[j + 1][1] == k):
                j += 1
            lane_to = nodes[j][2]
            if j == len(nodes) - 1:
                s_to = end_s
            if abs(s_to - s_from) > 1e-6:
                segs.append((rid, s_from, s_to, lid, lane_to))
            i = j + 1
        return segs

    def lane_route_multi(self, waypoints: List[Tuple[float, float]]
                          ) -> List[Tuple[str, float, float, int, int]]:
        """Route through ALL waypoints in order using the lane graph, picking
        lanes by TOTAL cost across the whole remaining trip -- not just the
        next waypoint -- so a lane change gets made in advance of a turn
        several waypoints away, instead of scrambling at the last road.
        Returns (road_id, s_from, s_to, lane_from, lane_to) segments;
        lane_from != lane_to marks a lane-change segment for the sampler to
        blend smoothly rather than jump."""
        # Where the car physically starts is a place; every waypoint after it
        # is a hint. The organisers place them by hand at junction ends, call
        # them approximate, and say the lane they land in carries no meaning
        # -- so each one is satisfied by ANY nearby road, and the router picks
        # whichever is cheapest to reach. Insisting on the single closest road
        # is what drove the route 580 m round a 37 m hop at road 429.
        start_snap = self.snap_waypoint(*waypoints[0])
        cand_sets = [self.snap_waypoint_candidates(x, y)
                     for x, y in waypoints[1:]]
        cand_roads = [{c[0] for c in cands} for cands in cand_sets]
        cand_s = [{c[0]: c[1] for c in cands} for cands in cand_sets]

        r0, s0, _ = start_snap
        layer: Dict[Tuple[str, int], float] = {
            (r0, lid): 0.0 for lid in self.roads[r0].driving_lane_ids(s0)}
        if not layer:
            raise ValueError(f"road {r0} has no through driving lane to start from")

        # all_layers[i] = {goal_node: (total_cost, start_node, prev_tree)}
        all_layers: List[Dict[Tuple[str, int], Tuple[float, Tuple[str, int], dict]]] = []
        for i in range(len(waypoints) - 1):
            goals = cand_roads[i]
            new_layer: Dict[Tuple[str, int], Tuple[float, Tuple[str, int], dict]] = {}
            for start_node, cost_so_far in layer.items():
                found, prev = self.lane_dijkstra(start_node, goals)
                for goal_node, leg_cost in found.items():
                    total = cost_so_far + leg_cost
                    if goal_node not in new_layer or total < new_layer[goal_node][0]:
                        new_layer[goal_node] = (total, start_node, prev)
            if not new_layer:
                raise ValueError(
                    "no lane-level route reaches any road near waypoint %d "
                    "(tried %s)" % (i + 1, sorted(goals)))
            all_layers.append(new_layer)
            layer = {n: v[0] for n, v in new_layer.items()}

        best_node = min(layer, key=lambda n: layer[n])

        # backtrack leg by leg (last to first)
        chosen_end = best_node
        leg_node_paths: List[List[Tuple[str, int]]] = []
        for i in reversed(range(len(waypoints) - 1)):
            _total, start_node, prev = all_layers[i][chosen_end]
            node = chosen_end
            path = [node]
            while node in prev:
                node = prev[node]
                path.append(node)
            path.reverse()
            leg_node_paths.append(path)
            chosen_end = start_node
        leg_node_paths.reverse()

        # the s to finish at is the one belonging to the road actually chosen
        end_road = best_node[0]
        end_s = cand_s[-1].get(end_road)
        snaps = [start_snap, (end_road, end_s if end_s is not None else 0.0, 0.0)]

        # flatten all legs into one node list (a lane-change edge puts two
        # consecutive nodes on the SAME road -- those describe one physical
        # traversal blending lane_from -> lane_to, not two separate ones).
        # Leg i's last node and leg i+1's first node are always identical
        # (that waypoint's chosen lane) -- drop the duplicate.
        all_nodes: List[Tuple[str, int]] = []
        for path in leg_node_paths:
            start = 1 if all_nodes and path and all_nodes[-1] == path[0] else 0
            all_nodes.extend(path[start:])

        # group consecutive same-road nodes (a chain of one or more lane
        # changes on one physical road) so a multi-lane shift (e.g. -1 -> -2
        # -> -3 -> -4) divides that ONE road's length across each hop,
        # instead of overlapping several full-length traversals of it
        groups: List[List[Tuple[str, int]]] = []
        for node in all_nodes:
            if groups and groups[-1][0][0] == node[0]:
                groups[-1].append(node)
            else:
                groups.append([node])

        segs: List[Tuple[str, float, float, int, int]] = []
        for gi, group in enumerate(groups):
            rid = group[0][0]
            road = self.roads[rid]
            lid0 = group[0][1]
            forward = lid0 < 0
            s_start = snaps[0][1] if gi == 0 else (0.0 if forward else road.length)
            s_end = snaps[-1][1] if gi == len(groups) - 1 else (road.length if forward else 0.0)
            # Which lane do we have to be in to leave by the next road?
            #
            # A turn lane that appears partway is nobody's chained exit, so
            # the router is allowed to take a connector fed by the lane NEXT
            # to ours (see _lane_neighbors). That is a real manoeuvre -- move
            # over, then turn -- but nothing told the sampler, so it drew the
            # car straight down its own lane and then jumped sideways into
            # the connector: a 90 degree kink at road 429, and the same at
            # 836, which no steering can follow. The car left the path by
            # 11.7 m there and hit the vehicle it was passing.
            #
            # Naming the feeding lane as this segment's lane_to makes the
            # sampler blend into it over the approach, which is what the
            # router meant and what a driver does.
            exit_to = None
            if gi + 1 < len(groups):
                nxt_rid, nxt_lane = groups[gi + 1][0]
                feed = self._feeding_lane(rid, nxt_rid, nxt_lane)
                if feed is not None:
                    last_lane = group[-1][1]
                    try:
                        own_exit = road.exit_lane_from(last_lane, last_lane < 0)
                    except Exception:
                        own_exit = None
                    if own_exit is not None and feed != own_exit:
                        exit_to = feed

            k = len(group) - 1
            if k == 0:
                if exit_to is not None:
                    # Hold the lane, then move over near the junction.
                    #
                    # Spreading the change across the whole road looked right
                    # and sampled badly: the lane numbering shifts partway, so
                    # interpolating between an id at one end and an id at the
                    # other produced steps of 0.46 m and 5.15 m in the same
                    # corner. A lane change is a local manoeuvre and belongs
                    # in the last stretch before the turn.
                    span = min(self.TURN_LANE_BLEND_M, abs(s_end - s_start) * 0.5)
                    s_mid = s_end - span if forward else s_end + span
                    segs.append((rid, s_start, s_mid, lid0, lid0))
                    segs.append((rid, s_mid, s_end, lid0, exit_to))
                else:
                    segs.append((rid, s_start, s_end, lid0, lid0))
                continue
            for h in range(k):
                f0 = h / k
                f1 = (h + 1) / k
                a = s_start + (s_end - s_start) * f0
                b = s_start + (s_end - s_start) * f1
                lane_to = group[h + 1][1]
                if h == k - 1 and exit_to is not None:
                    span = min(self.TURN_LANE_BLEND_M, abs(b - a) * 0.5)
                    s_mid = b - span if forward else b + span
                    segs.append((rid, a, s_mid, group[h][1], lane_to))
                    segs.append((rid, s_mid, b, lane_to, exit_to))
                else:
                    segs.append((rid, a, b, group[h][1], lane_to))
        return self._merge_out_of_closing_lanes(segs)

    # A lane narrower than this cannot hold the car with anything to spare:
    # EGO_WIDTH_M is 1.886, so 2.4 leaves a quarter of a metre each side.
    TAPER_MIN_WIDTH_M = 2.4
    # Over how much road to move out of a closing lane -- the same three
    # seconds at 30 km/h that TURN_LANE_BLEND_M allows for moving into one.
    TAPER_BLEND_M = 25.0

    def _sections_between(self, road, s_a, s_b):
        """The lane sections a run from s_a to s_b passes through, in travel order.

        Each entry is (section, s_entered, s_left) with the s values ordered
        the way the car meets them, so a backward run reads right to left.
        """
        forward = s_b >= s_a
        lo, hi = min(s_a, s_b), max(s_a, s_b)
        out = []
        n = len(road.lane_sections)
        for i, sec in enumerate(road.lane_sections):
            s0 = sec.s
            s1 = road.lane_sections[i + 1].s if i + 1 < n else road.length
            if s1 <= lo + 1e-9 or s0 >= hi - 1e-9:
                continue
            a, b = max(s0, lo), min(s1, hi)
            out.append((sec, a, b) if forward else (sec, b, a))
        if not forward:
            out.reverse()
        return out

    def _merge_out_of_closing_lanes(self, segs):
        """Blend into the inboard neighbour wherever the lane being followed closes.

        Only segments that hold one lane the whole way are touched; a segment
        that is already changing lanes is left to say what it says.
        """
        out = []
        for seg in segs:
            rid, s_a, s_b, l_from, l_to = seg
            road = self.roads.get(rid)
            if road is None or l_from != l_to or l_to == 0:
                out.append(seg)
                continue
            spans = self._sections_between(road, s_a, s_b)
            if len(spans) < 2:
                out.append(seg)
                continue

            forward = s_b >= s_a
            eps = 1e-3 if forward else -1e-3
            cur = s_a
            pieces = []
            for k, (sec, s_in, s_out) in enumerate(spans):
                if k == len(spans) - 1:
                    continue                     # nothing closes at the far end
                lane = sec.lanes.get(l_to)
                if lane is None or lane.type != "driving":
                    continue
                try:
                    if lane.width_at(s_out - eps - sec.s) >= self.TAPER_MIN_WIDTH_M:
                        continue
                except Exception:
                    continue
                nb_id = l_to + 1 if l_to < 0 else l_to - 1
                nb = sec.lanes.get(nb_id)
                if nb is None or nb_id == 0 or nb.type != "driving":
                    continue
                try:
                    if nb.width_at(s_out - eps - sec.s) < self.TAPER_MIN_WIDTH_M:
                        continue
                except Exception:
                    continue

                # Move over from where the lane stopped being wide enough to
                # sit in, or from TAPER_BLEND_M back, whichever is nearer --
                # and never before this section or this segment began.
                room = min(abs(s_out - s_in), abs(s_out - cur))
                blend = min(self.TAPER_BLEND_M, room)
                probe, step = 0.0, max(0.5, blend / 40.0)
                while probe < blend:
                    s_try = s_out - probe if forward else s_out + probe
                    try:
                        if lane.width_at(s_try - sec.s) >= self.TAPER_MIN_WIDTH_M:
                            break
                    except Exception:
                        break
                    probe += step
                blend = min(blend, max(probe, min(room, 8.0)))
                s_mid = s_out - blend if forward else s_out + blend
                if abs(s_mid - cur) > 1e-6:
                    pieces.append((rid, cur, s_mid, l_to, l_to))
                pieces.append((rid, s_mid, s_out, l_to, nb_id))
                cur = s_out

            if not pieces:
                out.append(seg)
                continue
            if abs(s_b - cur) > 1e-6:
                pieces.append((rid, cur, s_b, l_to, l_to))
            out.extend(pieces)
        return out

    # Over how much road the car moves into a turn lane before the
    # junction. Three seconds at 30 km/h.
    TURN_LANE_BLEND_M = 25.0

    def _feeding_lane(self, road_id: str, next_road_id: str, next_lane: int):
        """Which lane of road_id feeds (next_road_id, next_lane) through a junction?

        None when the two are joined directly rather than through one.
        """
        road = self.roads.get(road_id)
        if road is None:
            return None
        for attr in ("successor", "predecessor"):
            link = getattr(road, attr, None)
            if not isinstance(link, dict) or link.get("elementType") != "junction":
                continue
            junction = self.junctions.get(link["elementId"])
            if junction is None:
                continue
            for c in junction.connections:
                if c["incomingRoad"] != road_id or c["connectingRoad"] != next_road_id:
                    continue
                for frm, to in c["laneLinks"]:
                    if to == next_lane:
                        return frm
        return None

    @staticmethod
    def _is_driving_lane_at(road: "Road", s: float, lane_id: int) -> bool:
        sec = road.lane_section_at(s)
        return sec is not None and lane_id in sec.lanes and sec.lanes[lane_id].type == "driving"

    @staticmethod
    def _resolve_driving_lane(road: "Road", s: float, lane_id: int) -> int:
        """lane_id if it's a driving lane at s; otherwise the nearest
        same-side lane that is. A lane can be "driving" in some sections of
        a road and something else (border, or "none" -- a gore/gap) in
        others without ever disappearing from the lane dict, so existence
        alone (what lane_center_offset checks) isn't enough to trust it's
        real pavement at a given s. Verified case: road 72's lane -3 is
        driving at s=0-40 and s=155+, but type="none" for s=40-155 -- a
        route entering on -3 at s=0 would otherwise trace that gap."""
        if OdrMap._is_driving_lane_at(road, s, lane_id):
            return lane_id
        sec = road.lane_section_at(s)
        if sec is None:
            return lane_id
        same_side = [i for i in sec.lanes if (i > 0) == (lane_id > 0) and sec.lanes[i].type == "driving"]
        if not same_side:
            return lane_id
        # Nearest by PHYSICAL POSITION, not by raw id number. This map
        # renumbers lanes across some section boundaries (see
        # sample_lane_boundaries's docstring) -- chained_lane_id's own
        # dead-end fallback (a lane with no succ/pred, i.e. it genuinely
        # ends here) returns the id unchanged, which can collide with an
        # unrelated lane of the same number in the NEW section's own
        # numbering (verified on road 429 at s=92.01: lane 5 is a real
        # driving lane in one section and the sidewalk in the next --
        # "nearest same-side driving lane by |id| distance" picked lane 3
        # there, whose real position is 5.8m away from where lane 5 was,
        # producing a sharp ~60-70 degree kink in the route even though
        # the map's actual pavement is continuous). lane_center_offset
        # works for ANY lane id present in the section regardless of its
        # type, so this can measure how far each driving candidate's real
        # position is from where `lane_id` itself would sit here -- even
        # a sidewalk/border id still has a well-defined position to
        # compare against.
        target_t = road.lane_center_offset(s, lane_id, sec)
        return min(same_side, key=lambda i: abs(road.lane_center_offset(s, i, sec) - target_t))

    LANE_SWITCH_BLEND_M = 20.0  # real-world distance to ease an UNPLANNED lane substitution over
    # Sideways step, between consecutive samples on the SAME road and lane,
    # that counts as a geometry discontinuity rather than curvature. Real
    # curvature at a 2 m sample contributes only centimetres of lateral
    # step; the two defects this catches are 2.69 m and 2.76 m, so anything
    # in between separates them cleanly.
    LATERAL_JUMP_M = 1.0
    SEAM_BLEND_M = 16.0         # distance to absorb a lane misalignment at a road boundary over
    SEAM_BLEND_MIN_M = 0.30     # below this a seam step is sampling noise, not a real misalignment

    def _lane_anchor_s(self, road: "Road", lane_id: int, s_from: float, s_to: float,
                        probes: int = 40) -> float:
        """An s within [s_from, s_to] where lane_id genuinely names a driving
        lane, to chain that id from (see chained_lane_id).

        Neither endpoint works as a fixed anchor. lane_from is valid at
        s_from, but lane_to is picked by _lane_neighbors out of
        all_driving_lane_ids() -- the pool of every lane existing ANYWHERE on
        the road -- so it may exist only partway along: road 72's -4 and road
        2423's +4/+5 are lanes that open up mid-road, absent at s_from.
        Anchoring at s_to instead breaks the opposite case, a road that
        renumbers internally (road 2813's entry lane 1 is lane 2 by its exit).
        Resolve it per segment: prefer whichever endpoint the lane is really
        driving pavement at, else scan the span for the first place it is."""
        for s in (s_from, s_to):
            if self._is_driving_lane_at(road, s, lane_id):
                return s
        for k in range(probes + 1):
            s = s_from + (s_to - s_from) * (k / probes)
            if self._is_driving_lane_at(road, s, lane_id):
                return s
        return s_to

    def lane_change_blend_window(self, road_id: str, s_from: float, s_to: float,
                                  lane_from: int, lane_to: int, step: float = 2.0
                                  ) -> Optional[Tuple[int, int, int]]:
        """Return the sampled blend window for one planned lane-change
        segment as (n, first_k, last_k) -- n is the number of intervals
        sample_lane_route uses for this segment, first_k/last_k the
        (inclusive) k-range where the change is actually legal and both
        lanes are real driving pavement (mechanism A's own "both" window,
        factored out here instead of only living inline in
        sample_lane_route) so a caller like route_loader's turn-signal
        maneuver extraction can recover the exact dense-path indices of a
        real lane change without re-deriving this logic itself."""
        if lane_from == lane_to:
            return None
        road = self.roads[road_id]
        n = max(1, int(abs(s_to - s_from) / step))
        a_from = self._lane_anchor_s(road, lane_from, s_from, s_to)
        a_to = self._lane_anchor_s(road, lane_to, s_from, s_to)
        both = []
        for k in range(n + 1):
            s_k = s_from + (s_to - s_from) * (k / n)
            lane_from_k = road.chained_lane_id(a_from, lane_from, s_k)
            lane_to_k = road.chained_lane_id(a_to, lane_to, s_k)
            if (self._is_driving_lane_at(road, s_k, lane_from_k)
                    and self._is_driving_lane_at(road, s_k, lane_to_k)
                    and road.lane_change_legal_at(s_k, lane_from_k, lane_to_k)):
                both.append(k)
        if not both:
            return None
        return n, both[0], both[-1]

    def sample_lane_route(self, segs: List[Tuple[str, float, float, int, int]], step: float = 2.0
                           ) -> List[Tuple[float, float, float]]:
        """Dense (x,y,hdg) polyline for a route from lane_route_multi().

        Two independent smoothing mechanisms, for two different reasons a
        point's lane can change:

        A) PLANNED lane_from -> lane_to changes (multi-hop shifts divide a
           road into several such sub-segments -- see lane_route_multi).
           These blend smoothstep across the sub-range where BOTH lanes are
           actually driving lanes there (a target can exist in the map's
           lane dict before it's real pavement, e.g. a turn lane starting
           as a "border" strip -- see _is_driving_lane_at); outside that
           range, whichever lane is real is used as-is. When both lanes are
           driving for the segment's whole span (the common case on a plain
           multi-lane road), that's the WHOLE span, so a 5-lane shift still
           divides evenly across the road the way lane_route_multi intended
           -- this must stay window-based, not a single yes/no switch point,
           or multi-hop shifts collapse to an instant jump at the start.

        B) UNPLANNED substitutions from _resolve_driving_lane: a lane can
           also stop being "driving" partway through a road it was validly
           entered on (a gore/gap) and come back later, forcing a different
           lane mid-road with no sub-segment involved at all. Pass 2 below
           catches any such change a mechanism-A window didn't already
           smooth, and eases it over LANE_SWITCH_BLEND_M instead."""
        # Pass 1: per-point (road, s, x, y, hdg, lane_id_or_None). lane_id is
        # None for a point generated by mechanism A's blend, since it's
        # already smooth there and shouldn't be re-triggered by pass 2.
        raw: List[Tuple[str, float, float, float, float, Optional[int]]] = []
        for rid, s_from, s_to, lane_from, lane_to in segs:
            road = self.roads[rid]
            n = max(1, int(abs(s_to - s_from) / step))
            # BOTH lane_from and lane_to are lane ids at the segment's ENTRY
            # section: _lane_neighbors picks every successor node out of the
            # next road's entry_lane_ids(), so that is the numbering a route
            # node carries. lane_to used to be chained from s_to instead,
            # which on a road that renumbers internally names a different
            # physical lane -- on road 2813 (whose lane 2 becomes 1, and 3
            # becomes 2, across its s=27.4 section boundary) it made the
            # blend aim one lane too far in, and paired non-adjacent lanes
            # (3 with 1) when testing legality. Chain both from s_from.
            # Road.point_at reports the REFERENCE LINE heading, which always
            # runs along increasing s. A positive lane id is driven with
            # DECREASING s, so on those segments the direction of travel is
            # the opposite of what point_at says, and the stored heading has
            # to be turned around.
            #
            # Without this 34% of the route's points (4195 of 12252 -- the
            # exact share that sits on a positive lane) carried a heading
            # pointing backwards along their own polyline. Nothing showed it
            # on the map, because the POSITIONS were right; what broke was
            # every consumer that reads the heading. GlobalPathController's
            # PATH_HEADING_GATE_RAD rejects a path point whose heading
            # disagrees with the ego's by more than 90 degrees -- exactly
            # what these do -- so the tracking cursor could not advance past
            # the first such segment (road 429 at index 164) and the car
            # stopped there for good.
            #
            # Same convention as _grade_per_point's sign flip: s_to < s_from
            # is what "driven backwards along the reference line" means.
            hoff = math.pi if s_to < s_from else 0.0
            a_from = self._lane_anchor_s(road, lane_from, s_from, s_to)
            a_to = self._lane_anchor_s(road, lane_to, s_from, s_to)
            if lane_from != lane_to:
                # Also require lane_change_legal_at, not just physical existence
                # of both lanes -- otherwise the actual maneuver gets smeared
                # across the whole road (see lane_route_multi), including any
                # stretch marked laneChange="none". Narrows WHERE within the
                # segment the ease window falls to wherever it's actually
                # legal; _lane_neighbors already guarantees a long-enough such
                # window exists somewhere before ever offering this edge.
                both = []
                for k in range(n + 1):
                    s_k = s_from + (s_to - s_from) * (k / n)
                    lf_k = road.chained_lane_id(a_from, lane_from, s_k)
                    lt_k = road.chained_lane_id(a_to, lane_to, s_k)
                    if (self._is_driving_lane_at(road, s_k, lf_k)
                            and self._is_driving_lane_at(road, s_k, lt_k)
                            and road.lane_change_legal_at(s_k, lf_k, lt_k)):
                        both.append(k)
                ov_lo, ov_hi = (both[0], both[-1]) if both else (n + 1, -1)
            for k in range(n + 1):
                s = s_from + (s_to - s_from) * (k / n)
                lf = road.chained_lane_id(a_from, lane_from, s)
                lt = road.chained_lane_id(a_to, lane_to, s)
                if lane_from == lane_to:
                    lid = self._resolve_driving_lane(road, s, lf)
                    x, y, h = road.point_at(s, lid)
                    raw.append((rid, s, x, y, h + hoff, lid))
                elif k < ov_lo:
                    lid = self._resolve_driving_lane(road, s, lf)
                    x, y, h = road.point_at(s, lid)
                    raw.append((rid, s, x, y, h + hoff, lid))
                elif k > ov_hi:
                    lid = self._resolve_driving_lane(road, s, lt)
                    x, y, h = road.point_at(s, lid)
                    raw.append((rid, s, x, y, h + hoff, lid))
                else:
                    ease_f = (k - ov_lo) / max(1, ov_hi - ov_lo)
                    ease = ease_f * ease_f * (3.0 - 2.0 * ease_f)
                    xa, ya, _ha = road.point_at(s, self._resolve_driving_lane(road, s, lf))
                    xb, yb, hb = road.point_at(s, self._resolve_driving_lane(road, s, lt))
                    raw.append((rid, s, xa + (xb - xa) * ease, ya + (yb - ya) * ease, hb + hoff, None))

        # Lane renumbering / a waypoint split can select a new physical lane
        # without a planned A-blend. If a stop line follows, finish this
        # transition before the rear-axle stopping position, not at the line.
        for i in range(1, len(raw)):
            rid, si, _, _, _, target = raw[i]
            prid, ps, _, _, _, source = raw[i - 1]
            if rid != prid or source is None or target is None or source == target:
                continue
            road = self.roads[rid]
            if road.chained_lane_id(ps, source, si) == target:
                continue  # numbering alone is not a lane change
            direction = 1.0 if si >= ps else -1.0
            future = [k for k in range(i, len(raw))
                      if raw[k][0] == rid and 0 <= direction * (raw[k][1] - si) <= 45]
            if not future:
                continue
            # Match a map stop marker to the selected lane; use the sampled
            # station only to schedule the blend, never to move the stop line.
            stops = []
            for sl in self.stop_lines:
                k = min(future, key=lambda k: (raw[k][2]-sl['x'])**2 + (raw[k][3]-sl['y'])**2)
                if math.hypot(raw[k][2]-sl['x'], raw[k][3]-sl['y']) < 4.0:
                    stops.append(raw[k][1])
            if not stops:
                continue
            stop_s = min(stops, key=lambda ss: direction * (ss-si))
            finish_s = stop_s - direction * 8.0
            candidates = []
            for k, row in enumerate(raw):
                if row[0] != rid or not 0 <= direction*(finish_s-row[1]) <= 24.0:
                    continue
                sk = row[1]
                lf = road.chained_lane_id(ps, source, sk)
                lt = road.chained_lane_id(si, target, sk)
                sec = road.lane_section_at(sk)
                if sec is None or lf == lt:
                    continue
                lanes = [sec.lanes.get(lid) for lid in (lf, lt)]
                if (all(ln is not None and ln.type == 'driving' for ln in lanes)
                        and lanes[0].width_at(sk-sec.s) >= EGO_WIDTH_M + 2*EGO_WIDTH_MARGIN_M
                        and lanes[1].width_at(sk-sec.s) > 0.05 and road.lane_change_legal_at(sk, lf, lt)):
                    candidates.append(k)
            # Never bridge a forbidden or too-narrow interval.
            if len(candidates) < 3:
                continue
            end = candidates[-1]
            end_sec = road.lane_section_at(raw[end][1])
            end_lane = road.chained_lane_id(si, target, raw[end][1])
            if end_sec.lanes[end_lane].width_at(raw[end][1]-end_sec.s) < EGO_WIDTH_M + 2*EGO_WIDTH_MARGIN_M:
                continue
            start = end
            while start-1 in candidates:
                start -= 1
            span_s = direction*(raw[end][1]-raw[start][1])
            if span_s < 8.0 or end < i:
                continue
            # Stay in the continuing lane until the legal taper blend starts.
            # Otherwise Pass 2 would see the original split and overwrite
            # the early merge with its delayed 20 m substitution blend.
            for k in range(i, start):
                rr, sk, _, _, hh, _ = raw[k]
                lf = road.chained_lane_id(ps, source, sk)
                xx, yy, _ = road.point_at(sk, lf)
                raw[k] = (rr, sk, xx, yy, hh, lf)
            for k in range(start, end+1):
                rr, sk, _, _, hh, _ = raw[k]
                lf = road.chained_lane_id(ps, source, sk)
                lt = road.chained_lane_id(si, target, sk)
                f = direction*(sk-raw[start][1])/span_s
                ease = f*f*f*(10.0 + f*(-15.0 + 6.0*f))
                xa, ya, _ = road.point_at(sk, lf)
                xb, yb, _ = road.point_at(sk, lt)
                raw[k] = (rr, sk, xa+(xb-xa)*ease, ya+(yb-ya)*ease, hh, None)
            # Preserve the target lane after the completed merge. Pass 2
            # must not restart another transition at the end of this window.
            for k in future:
                if k > end:
                    rr, sk, _, _, hh, lid = raw[k]
                    if lid != target:
                        break
                    xx, yy, _ = road.point_at(sk, road.chained_lane_id(si,target,sk))
                    raw[k] = (rr,sk,xx,yy,hh,target)

        # Pass 2: smooth any remaining lane-id jump between two mechanism-A
        # "as-is" points (lane_id is not None on both sides).
        pts: List[Tuple[float, float, float]] = [raw[0][2:5]]
        i = 1
        while i < len(raw):
            rid, s, x, y, h, lid = raw[i]
            prid, _ps, px, py, _ph, plid = raw[i - 1]
            if lid is None or plid is None or lid == plid or rid != prid:
                pts.append((x, y, h))
                i += 1
                continue
            road = self.roads[rid]
            if road.chained_lane_id(_ps, plid, s) == lid:
                # A section renumbering preserves the physical lane. Starting
                # a 20 m substitution here would overwrite the planned merge.
                pts.append((x, y, h))
                i += 1
                continue
            j = i
            while j < len(raw) and raw[j][0] == rid and abs(raw[j][1] - s) <= self.LANE_SWITCH_BLEND_M:
                j += 1
            span = max(1, j - i)
            # Ease only the LATERAL offset, and let s carry the along-track
            # progression. Interpolating position directly between the
            # frozen (px,py) and a point that advances with s mixes the two:
            # while ease is still small the blended point stays pinned near
            # the frozen one and barely moves forward, then catches up in a
            # rush, so step lengths swing (0.9m to 3.4m against a nominal
            # 2.0m) and the sequence can even step backwards -- the 175-178
            # degree "kinks" left on roads 2423 and 2801. Taking the frozen
            # point's perpendicular offset from the new lane and decaying
            # THAT to zero keeps the same "never retrace the dead lane"
            # property the freeze was introduced for, while making forward
            # progress monotonic in s by construction.
            s_i = raw[i][1]
            bx0, by0, bh0 = road.point_at(s_i, road.chained_lane_id(s, lid, s_i))
            n0x, n0y = -math.sin(bh0), math.cos(bh0)
            lat0 = (px - bx0) * n0x + (py - by0) * n0y
            for k in range(i, j):
                f = (k - i + 1) / span
                ease = f * f * (3.0 - 2.0 * f)
                sk = raw[k][1]
                # The "from" side is frozen at (px,py) -- raw[i-1]'s own,
                # already-computed position -- instead of re-evaluating
                # plid further into the window (point_at(sk, plid), as this
                # used to do). plid is frequently *why* this jump exists at
                # all: mechanism B fires when a lane stops being real
                # pavement (see this function's docstring) -- past that
                # point plid's own position is wherever that dead/off-road
                # lane's geometry continues to say it is, not anywhere the
                # car can actually go. Verified on road 72 s~40-60: lane -3
                # (driving) dies into a real, ~3m-wide "none" strip VTD
                # force-respawns a vehicle for entering -- re-evaluating
                # plid=-3 forward traced this blend straight down that
                # strip's own centerline for the first 15-18m of a 20m
                # window before it finally reached the safe substitute.
                # Blending from a FIXED last-known-good point toward lid's
                # continuously re-chained (and always real, by
                # construction -- see _resolve_driving_lane) position can't
                # retrace ground the car already safely passed, on this
                # lane or any other.
                xb, yb, hb = road.point_at(sk, road.chained_lane_id(s, lid, sk))
                nx, ny = -math.sin(hb), math.cos(hb)
                off = lat0 * (1.0 - ease)
                bx, by = xb + nx * off, yb + ny * off
                # The frozen start still sits right at the dead lane's own
                # edge by construction (that's where/why the substitution
                # triggered), so the eased curve spends its first several
                # meters near it regardless of curve shape -- verified this
                # left under 4cm of clearance at the very first blended
                # point, plenty to still trigger VTD's real off-road
                # respawn. Clamp every point to a hard minimum clearance
                # from any such strip instead of trusting the easing curve
                # to have gotten far enough away by then.
                bx, by = clamp_lateral_from_offroad_lanes(
                    road, sk, bx, by, EGO_WIDTH_M / 2.0 + EGO_WIDTH_MARGIN_M)
                pts.append((bx, by, hb))
            i = j

        # Pass 3: ease a lateral step at a ROAD boundary.
        #
        # Where two roads' lanes do not line up, the path stepped sideways by
        # up to 3.1m between the last point of one road and the first of the
        # next -- a ~90 degree corner in an otherwise straight stretch, and
        # the largest defect left after passes 1 and 2 (road 2213 -> 2192,
        # 2624 -> 2470, 1259 -> 209).
        #
        # The offset is real: the map's own lane link names a lane that
        # entry_lane_ids rejects (it is wide enough at the boundary but
        # tapers to ~0.3m mid-road), so the router legitimately takes the
        # neighbouring lane. Admitting the tapering lane instead was measured
        # and is worse -- the router then routes THROUGH lanes that vanish
        # (kinks 33 -> 40, path 23.0 -> 26.4km, see _driving_ids_at_section).
        # So the lane choice stays, and the transition into it is driven the
        # way a car actually would: absorb the offset over the first several
        # metres of the new road instead of teleporting across it.
        # The same easing also has to catch a discontinuity INSIDE a road.
        # lane_center_offset measures outward from the reference line across
        # every lane in between, so when a lane section inserts a new lane on
        # the inside, the centre of the lane the route is on moves by that
        # lane's whole width in a single 2 m sample -- same road, same lane
        # id, 2.7 m sideways. Road 1603 does it where lane -2 appears while
        # lane -1 collapses to 0.02 m and then re-widens; the car following
        # that path was pushed onto the kerb.
        #
        # Pass 2 cannot see these. It skips its cursor past the window it
        # just blended, and on road 1603 the lane RENUMBERING at s=30.7
        # opens a 20 m window that swallows the geometry jump at s=43.0
        # before the loop ever tests it.
        #
        # Only a step that is also LATERAL counts. The route has 13 other
        # oversized steps (roads 1973 and 2783) that are purely longitudinal
        # -- a segment length that is not a multiple of the sample step --
        # and easing those would bend a straight path for no reason.
        for i in range(1, len(pts)):
            if raw[i][0] == raw[i - 1][0]:
                step_m = math.hypot(pts[i][0] - pts[i - 1][0], pts[i][1] - pts[i - 1][1])
                if step_m <= 3.0:
                    continue
                ph = pts[i - 1][2]
                nx, ny = -math.sin(ph), math.cos(ph)
                lat = abs((pts[i][0] - pts[i - 1][0]) * nx
                          + (pts[i][1] - pts[i - 1][1]) * ny)
                if lat <= self.LATERAL_JUMP_M:
                    continue
            # Absorb the WHOLE offset, not just its lateral part. Roads 1259
            # and 209 meet with a 2.45m gap that is partly along the
            # direction of travel too: correcting only sideways still left
            # the new road's first point behind the old road's last one, so
            # the path stepped backwards there and read as a 90 degree
            # corner. Easing the full vector keeps the seam continuous in
            # both axes.
            dx = pts[i - 1][0] - pts[i][0]
            dy = pts[i - 1][1] - pts[i][1]
            if math.hypot(dx, dy) < self.SEAM_BLEND_MIN_M:
                continue
            rid_new = raw[i][0]
            road = self.roads.get(rid_new)
            j = i
            while (j < len(pts) and raw[j][0] == rid_new
                   and abs(raw[j][1] - raw[i][1]) <= self.SEAM_BLEND_M):
                j += 1
            span = max(1, j - i)
            for k in range(i, j):
                # f starts at 1/span, not 0, so the first corrected point
                # still advances instead of landing exactly on its
                # predecessor and producing a zero-length step.
                f = (k - i + 1) / span
                ease = f * f * (3.0 - 2.0 * f)
                w = 1.0 - ease
                bx = pts[k][0] + dx * w
                by = pts[k][1] + dy * w
                if road is not None:
                    bx, by = clamp_lateral_from_offroad_lanes(
                        road, raw[k][1], bx, by, EGO_WIDTH_M / 2.0 + EGO_WIDTH_MARGIN_M)
                pts[k] = (bx, by, pts[k][2])
        # NOTE: the duplicate points at road boundaries (last point of one
        # road, first point of the next, same coordinates) are left in place
        # on purpose. Removing them here shortens the path but not the ten
        # per-point arrays built alongside it -- _grade_per_point and the
        # rest derive their length from the segments, n+1 points each -- so
        # the indices stop lining up and smooth_grades walks off the end.
        #
        # They cost a false right angle in the kink diagnostic and a wrong
        # stored heading at those two points. Fixing it properly means
        # deduplicating at the SEGMENT level, the way extend_segs_past_finish
        # does, so every array is built from the same shortened description.

        return pts
