"""Does the CAR clear things, not the path?

Following the global path exactly is not the same as staying legal. The path
is a line; the car is a 4.85 x 1.89 m box with an overhang that swings wide
in every turn, and the rules are written about the box:

  rule 4  centre line crossed by 0.6 m for 0.6 s      -> major (-6)
  rule 5  sidewalk entered by 0.5 m for 0.3 s         -> major (-6)
  rule 11 obstacle contact                            -> minor (-3)
  rule 14 contact with a vehicle or a person          -> major (-6)

So this agent works in vehicle corners, not path points: it places the real
oriented footprint at the reported pose, converts each corner into the
road's own lateral coordinate, and measures the margin to the centre line
and to the outer edge of the driving lanes. Durations are tracked too,
because all of these rules are "by this much, for this long".
"""
import math
import os
import sys
import time

sys.path.insert(0, os.path.expanduser("~/hlvtd_controller"))
from agent_base import Agent, main, MAP_XODR
from scoring_geometry import box, overlap, angle

# HyundaiIoniq6_23, from VTD's own vehicle definition
LEN_FRONT = 3.808      # rear axle -> front bumper (the wire pose is the rear axle)
LEN_REAR = 1.04        # rear axle -> rear bumper
HALF_W = 1.886 / 2.0

CENTRE_MAJOR_M = 0.6
CENTRE_MAJOR_S = 0.6
WALK_MAJOR_M = 0.5
WALK_MAJOR_S = 0.3
WARN_M = 0.25          # report a squeeze well before it becomes a violation


class ClearanceAgent(Agent):
    name = "clearance"
    period = 0.1

    def __init__(self):
        super().__init__()
        os.chdir(os.path.expanduser("~/hlvtd_controller"))
        from odr_map import OdrMap, object_clearance
        self.object_clearance = object_clearance
        self.m = OdrMap(MAP_XODR)
        self.say("map loaded: %d roads" % len(self.m.roads))
        self.centre_since = None
        self.walk_since = None
        self.worst_centre = 9e9      # margin, so smaller is worse
        self.worst_walk = 9e9
        self.worst_obj = 9e9
        self.n_centre = 0
        self.n_walk = 0

    # ------------------------------------------------------------------
    def corners(self, x, y, h):
        return box(x, y, h, LEN_FRONT, LEN_REAR, HALF_W)

    def lateral_on_road(self, px, py):
        """(road, s, t) of a world point, t signed left-positive."""
        rid, s, _d = self.m.nearest_road_s(px, py)
        road = self.m.roads.get(rid)
        if road is None:
            return None, 0.0, 0.0
        rx, ry, rh = road.xy_hdg(s)
        nx, ny = -math.sin(rh), math.cos(rh)
        return road, s, (px - rx) * nx + (py - ry) * ny

    def lateral_on(self, road, px, py):
        """Where a point sits on a GIVEN road, rather than on whichever road
        happens to be nearest to it.

        This distinction is the whole correctness of the agent. Resolving each
        corner independently let the four corners of the car land on different
        roads at a junction -- 21%% of path points do -- and a corner's offset
        on one road was then compared against the centre line of another.
        Measured by running this agent on the global path, which IS the lane
        centre: the independent version called 7.7%% of the path a centre-line
        major, with readings up to 12.7 m."""
        if road is None:
            return 0.0, 0.0
        best, bs = 1e18, 0.0
        step = max(1.0, road.length / 80.0)
        t = 0.0
        while t <= road.length:
            try:
                rx, ry, _rh = road.xy_hdg(t)
            except Exception:
                break
            d = (rx - px) ** 2 + (ry - py) ** 2
            if d < best:
                best, bs = d, t
            t += step
        lo, hi = max(0.0, bs - step), min(road.length, bs + step)
        for _ in range(24):
            m1 = lo + (hi - lo) / 3.0
            m2 = hi - (hi - lo) / 3.0
            try:
                x1, y1, _ = road.xy_hdg(m1)
                x2, y2, _ = road.xy_hdg(m2)
            except Exception:
                break
            if (x1 - px) ** 2 + (y1 - py) ** 2 < (x2 - px) ** 2 + (y2 - py) ** 2:
                hi = m2
            else:
                lo = m1
        s = (lo + hi) / 2.0
        rx, ry, rh = road.xy_hdg(s)
        nx, ny = -math.sin(rh), math.cos(rh)
        return s, (px - rx) * nx + (py - ry) * ny

    # ------------------------------------------------------------------
    def on_state(self, d):
        self._contacts(d)
        e, g = d["ego"], d["debug"]
        x, y, h = e["x"], e["y"], e["heading"]
        idx = g.get("pathProgressIdx")
        now = time.time()

        centre_over = 0.0        # how far past the centre line, metres
        walk_over = 0.0          # how far past the outer driving edge
        margin_centre = 9e9
        margin_walk = 9e9
        road_id = None

        # Which road are we on? More than one answer can be right.
        #
        # Roads overlap at junctions, and picking the geometrically nearest
        # reference line picks arbitrarily between them. At idx 470 this agent
        # measured against road 803 while the server and the path both said
        # 815, and reported the car 2.43 m onto a footway it was nowhere near.
        # The same happened at idx 1153 (1835 vs 1829) and idx 2552 (6024 vs
        # 4737): three major violations, every lap, none of them real.
        #
        # The car is off the driving surface only if it is off EVERY road's
        # driving surface. So measure against each candidate and keep the most
        # favourable answer -- being properly in a lane of road 815 means the
        # car is on tarmac, whatever road 803's geometry makes of the same
        # point.
        cands = []
        near_road, _es, _et = self.lateral_on_road(x, y)
        if near_road is not None:
            cands.append(near_road)
        srv = g.get("egoRoad")
        if srv is not None:
            r2 = self.m.roads.get(str(srv))
            if r2 is not None and all(r2.id != c.id for c in cands):
                cands.append(r2)
        if not cands:
            return
        road_id = cands[0].id

        best = None
        for road in cands:
            # A junction connector has no centre line: every lane on it runs
            # the same way, there is no opposing traffic, and its reference
            # line is a spline through the intersection rather than a painted
            # division. Rule 4 is meaningless there, and measuring it anyway
            # accounted for every remaining false major after the same-road
            # fix -- all 22 of them, up to 3.5 m, were on roads whose junction
            # attribute is not -1.
            junc = str(getattr(road, "junction", "-1")) not in ("-1", "None")
            c_over = w_over = 0.0
            m_centre = m_walk = 9e9
            _s3, t_ego = self.lateral_on(road, x, y)
            for (px, py) in self.corners(x, y, h):
                s, t = self.lateral_on(road, px, py)
                try:
                    ids = [l for l in road.driving_lane_ids(s) if l != 0]
                except Exception:
                    continue
                if not ids:
                    continue
                neg = [l for l in ids if l < 0]
                pos = [l for l in ids if l > 0]
                try:
                    centre_t = road.lane_offset_at(s)
                except Exception:
                    centre_t = 0.0
                # which side are we driving on? the side the ego's own centre
                # is, measured on the SAME road the corner was measured on
                on_negative = math.cos(h - road.xy_hdg(_s3)[2]) >= 0.0

                if on_negative and neg:
                    outer = min(road.lane_outer_offset(s, l) for l in neg)
                    m_centre = min(m_centre, centre_t - t)
                    c_over = max(c_over, t - centre_t)
                    m_walk = min(m_walk, t - outer)
                    w_over = max(w_over, outer - t)
                elif (not on_negative) and pos:
                    outer = max(road.lane_outer_offset(s, l) for l in pos)
                    m_centre = min(m_centre, t - centre_t)
                    c_over = max(c_over, centre_t - t)
                    m_walk = min(m_walk, outer - t)
                    w_over = max(w_over, t - outer)
            # Only actual sidewalk bands qualify for rule 5.
            w_over = 0.0
            for px, py in self.corners(x, y, h):
                cs, ct = self.lateral_on(road, px, py)
                sec = road.lane_section_at(cs)
                if sec is None: continue
                for lid, lane in sec.lanes.items():
                    if lid == 0 or lane.type != "sidewalk": continue
                    lo, hi = sorted(road.lane_band(sec, lid, cs))
                    if lo <= ct <= hi:
                        inner = lo if lid > 0 else hi
                        w_over = max(w_over, abs(ct-inner))
            # the kindest reading wins: least off the surface, then least
            # over the centre line
            key = (w_over, c_over)
            if best is None or key < best[0]:
                best = (key, c_over, w_over, m_centre, m_walk, junc, road.id)

        if best is None:
            return
        _k, centre_over, walk_over, margin_centre, margin_walk, in_junction, road_id = best

        if margin_centre < 9e8:
            self.worst_centre = min(self.worst_centre, margin_centre)
        if margin_walk < 9e8:
            self.worst_walk = min(self.worst_walk, margin_walk)

        # --- rule 4: centre line -----------------------------------------
        if in_junction:
            centre_over, margin_centre = 0.0, 9e9
            self.centre_since = None
        if centre_over >= CENTRE_MAJOR_M:
            self.centre_since = self.centre_since or now
            if now - self.centre_since >= CENTRE_MAJOR_S:
                self.n_centre += 1
                self.finding("centre_%s" % idx, "rule 4 major",
                             "%.2f m over the centre line for %.1f s at idx %s "
                             "(road %s)" % (centre_over, now - self.centre_since,
                                            idx, road_id), xy=(x, y))
        else:
            self.centre_since = None
            if 0.0 < margin_centre < WARN_M:
                self.finding("centre_w_%s" % (idx // 20 if idx else 0),
                             "rule 4 watch",
                             "only %.2f m from the centre line at idx %s (road %s)"
                             % (margin_centre, idx, road_id), xy=(x, y))

        # --- rule 5: sidewalk --------------------------------------------
        if walk_over >= WALK_MAJOR_M:
            self.walk_since = self.walk_since or now
            if now - self.walk_since >= WALK_MAJOR_S:
                self.n_walk += 1
                self.finding("walk_%s" % idx, "rule 5 major",
                             "%.2f m past the edge of the driving lanes for %.1f s "
                             "at idx %s (road %s)"
                             % (walk_over, now - self.walk_since, idx, road_id), xy=(x, y))
        else:
            self.walk_since = None
            if 0.0 < margin_walk < WARN_M:
                self.finding("walk_w_%s" % (idx // 20 if idx else 0),
                             "rule 5 watch",
                             "only %.2f m from the kerb at idx %s (road %s)"
                             % (margin_walk, idx, road_id), xy=(x, y))

    def _contacts(self,d):
        e,g=d["ego"],d["debug"]
        x,y,h=e["x"],e["y"],e["heading"]
        idx=g.get("pathProgressIdx")
        # --- rules 11 / 14: objects --------------------------------------
        for o in d.get("objects", []):
            obj = {"x": o["x"], "y": o["y"], "hdg": o["heading"],
                   "length": o["length"], "width": o["width"]}
            # our own echo: VTD reports the ego in the object list
            # Only a near-exact ego echo is excluded. A neighbouring vehicle
            # within 2 m is precisely what the contact check must inspect.
            if math.hypot(o["x"]-x,o["y"]-y)<0.05 and abs(angle(o["heading"]-h))<0.01:
                continue
            ego_box = self.corners(x,y,h)
            other_box = box(o["x"],o["y"],o["heading"],o["length"]/2,o["length"]/2,o["width"]/2)
            depth = overlap(ego_box, other_box)
            best = min(self.object_clearance(px,py,obj,0.,0.)[0] for px,py in ego_box)
            self.worst_obj = min(self.worst_obj, best)
            if depth is not None:
                kind=o.get("kind") or "object"
                self.finding("hit_%s" % o["id"],self.contact_rule(o),
                             "OBB CONTACT with %s #%s at idx %s (SAT overlap %.3f m)" % (kind,o["id"],idx,depth),
                             xy=(o["x"],o["y"]), evidence={"egoOBB":ego_box,"objectOBB":other_box,"overlapM":depth})
            elif best < WARN_M:
                self.finding("near_%s_%s" % (o["id"], idx // 10 if idx else 0),
                             "clearance watch",
                             "%.2f m from %s #%s at idx %s"
                             % (best, o.get("kind") or "object", o["id"], idx), xy=(o["x"], o["y"]))

    # Rule 14 is about road users. VTD's kind field is not evidence of one.
    #
    # Object #101 came through as "pedestrian_or_cyclist" and was recorded as
    # a person struck at 48.5 km/h. It measures 0.61 x 0.49 x 6.40 m -- a lamp
    # post. Reporting that as a collision with a road user buries the real
    # ones, and the report has to stand up when someone reads it back.
    #
    # So the label has to agree with the dimensions. A person is roughly
    # person-sized; anything 3 m tall is street furniture whatever it is
    # called. Contact with it is still worth recording -- it is an obstacle
    # the car failed to avoid, which is rule 11 -- just not as a road user.
    MAX_PERSON_H = 2.5
    MAX_VEHICLE_H = 4.5

    def contact_rule(self, o):
        kind = o.get("kind") or "object"
        h = o.get("height")
        if kind == "pedestrian_or_cyclist":
            plausible = h is None or h <= self.MAX_PERSON_H
        elif kind == "vehicle":
            plausible = h is None or h <= self.MAX_VEHICLE_H
        else:
            plausible = False
        return "rule 14 major" if plausible else "rule 11 minor"

    def on_summary(self):
        def f(v):
            return "n/a" if v > 9e8 else "%.2f m" % v
        return ("  closest to the centre line  %s\n"
                "  closest to the kerb         %s\n"
                "  closest to any object       %s\n"
                "  centre-line violations      %d\n"
                "  sidewalk violations         %d"
                % (f(self.worst_centre), f(self.worst_walk), f(self.worst_obj),
                   self.n_centre, self.n_walk))


if __name__ == "__main__":
    main(ClearanceAgent)
