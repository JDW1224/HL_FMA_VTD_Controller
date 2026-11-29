"""Watch the simulation itself, not the controller.

The other agents judge our driving against the rules. This one judges the
world: it answers "did we just get respawned", "are we somewhere our own map
says is not road", and "is the car still where the plan thinks it is".

Every respawn so far was reported after the fact, from a screenshot, with
nothing left to look at -- the state at the moment of the jump was already
gone. So this keeps a 40 s ring buffer of poses and dumps it the instant
something happens. The trace leading up to the event is the whole point; the
event itself is never the interesting part.

Three things it sees that nothing else does:

  respawn   VTD teleports the ego on a rule 15 penalty. That is a position
            jump far larger than v*dt, and a teleport is the only thing that
            produces one.
  off-map   the ego sits outside every driving lane our OpenDRIVE knows
            about. Either we drove onto scenery, or the .xodr disagrees with
            the map VTD actually loaded. Both are worth knowing, and they
            are told apart by whether the controller thought it was tracking.
  off-path  the ego is far from the global path it is meant to follow.
"""
import math
import os
import sys
import time
from collections import deque

sys.path.insert(0, os.path.expanduser("~/hlvtd_controller"))
from agent_base import Agent, main, OUT_DIR, MAP_XODR, route_csv

JUMP_M = 6.0            # a teleport; at 60 km/h a 0.15 s tick moves 2.5 m
OFF_PATH_M = 3.0
OFF_MAP_M = 1.5         # outside every lane by this much
TRACE_S = 40.0
# A jump from within this many points of the end to within this many of the
# start is the scenario being reloaded, not a penalty teleport.
RESTART_END_IDX = 10
RESTART_START_IDX = 10


class SimAgent(Agent):
    name = "sim"
    period = 0.1

    def __init__(self):
        super().__init__()
        os.chdir(os.path.expanduser("~/hlvtd_controller"))
        from odr_map import OdrMap
        import route_loader as RL
        self.m = OdrMap(MAP_XODR)
        wp = RL.load_route_csv(route_csv(self.say))
        built = RL.build_global_path_with_maneuvers(self.m, wp)
        self.path, self.rids = built[0], built[2]
        self.say("map %d roads, path %d pts" % (len(self.m.roads), len(self.path)))

        # A coarse spatial index, so the off-map test can ask every road near
        # the car rather than only the single nearest one. Where roads
        # overlap -- which is where the respawns keep happening -- the
        # nearest road is not necessarily the one we are driving on.
        self.cell = 25.0
        self.grid = {}
        for rid, road in self.m.roads.items():
            s = 0.0
            while s <= road.length:
                try:
                    x, y, _ = road.xy_hdg(s)
                except Exception:
                    break
                self.grid.setdefault((int(x // self.cell), int(y // self.cell)),
                                     set()).add(rid)
                s += 5.0
        self.say("index %d cells" % len(self.grid))

        self.trace = deque()
        self.prev = None
        self.n_respawn = 0
        self.n_offmap = 0
        self.stopped_since = None
        self.offmap_since = None
        self.trace_f = open(os.path.join(OUT_DIR, "sim.trace"), "a", buffering=1)

    # ------------------------------------------------------------------
    def near_roads(self, x, y):
        out = set()
        cx, cy = int(x // self.cell), int(y // self.cell)
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                out |= self.grid.get((cx + dx, cy + dy), set())
        return out

    def off_surface(self, x, y):
        """How far outside every driving lane the point is, and on which road
        it comes closest; (0, rid) when it is on one."""
        best, brid = 9e9, None
        for rid in self.near_roads(x, y):
            road = self.m.roads.get(rid)
            if road is None:
                continue
            s = self._project(road, x, y)
            if s is None:
                continue
            try:
                rx, ry, rh = road.xy_hdg(s)
                # (left, right), and left is the positive-t side, so left >= right
                left, right = road.lane_extents(s)
            except Exception:
                continue
            nx, ny = -math.sin(rh), math.cos(rh)
            t = (x - rx) * nx + (y - ry) * ny
            if right <= t <= left:
                return 0.0, rid
            d = right - t if t < right else t - left
            if d < best:
                best, brid = d, rid
        return (best, brid) if brid is not None else (0.0, None)

    @staticmethod
    def _project(road, px, py):
        best, bs = 1e18, None
        step = max(1.0, road.length / 60.0)
        s = 0.0
        while s <= road.length:
            try:
                x, y, _ = road.xy_hdg(s)
            except Exception:
                return None
            d = (x - px) ** 2 + (y - py) ** 2
            if d < best:
                best, bs = d, s
            s += step
        if bs is None or best > 3600.0:      # more than 60 m away: not this road
            return None
        lo, hi = max(0.0, bs - step), min(road.length, bs + step)
        for _ in range(20):
            m1, m2 = lo + (hi - lo) / 3.0, hi - (hi - lo) / 3.0
            try:
                x1, y1, _ = road.xy_hdg(m1)
                x2, y2, _ = road.xy_hdg(m2)
            except Exception:
                break
            if (x1 - px) ** 2 + (y1 - py) ** 2 < (x2 - px) ** 2 + (y2 - py) ** 2:
                hi = m2
            else:
                lo = m1
        return (lo + hi) / 2.0

    def dump_trace(self, why):
        self.trace_f.write("\n===== %s  at %s =====\n"
                           % (why, time.strftime("%H:%M:%S")))
        self.trace_f.write("     t        x        y    hdg     v    idx  road   "
                           "event     reason\n")
        for r in self.trace:
            self.trace_f.write("%6.1f %8.1f %8.1f %6.2f %5.1f %6s %-6s %-9s %s\n" % r)

    # ------------------------------------------------------------------
    def on_state(self, d):
        if self.path_stale:
            # the route this agent was built against has been replaced
            return
        e, g = d["ego"], d["debug"]
        x, y, h, v = e["x"], e["y"], e["heading"], e.get("speedEst") or 0.0
        idx = g.get("pathProgressIdx")
        now = time.time()
        rid = self.rids[idx] if idx is not None and idx < len(self.rids) else "?"
        self.trace.append((now - self.t0, x, y, h, v, idx, rid,
                           g.get("activeEvent"), g.get("localPlanReason")))
        while self.trace and now - self.t0 - self.trace[0][0] > TRACE_S:
            self.trace.popleft()

        # ---- respawn -----------------------------------------------------
        if self.prev is not None:
            pt, px, py, pidx = self.prev
            dt = max(1e-3, now - pt)
            jump = math.hypot(x - px, y - py)
            if jump > max(JUMP_M, v * dt * 4.0):
                # The scenario being reset is not a respawn. A rule 15
                # teleport moves the car a short way along the route it was
                # already on; going from the finish line back to the start is
                # VTD setting up the next run.
                n = len(self.path)
                restarted = (pidx is not None and idx is not None
                             and pidx >= n - RESTART_END_IDX
                             and idx <= RESTART_START_IDX)
                if restarted:
                    self.say("scenario restarted (idx %s -> %s); not a respawn"
                             % (pidx, idx))
                    self.prev = (now, x, y, idx)
                    return
                self.n_respawn += 1
                self.dump_trace("RESPAWN #%d  %.1f m jump, idx %s -> %s"
                                % (self.n_respawn, jump, pidx, idx))
                self.finding("respawn_%d" % self.n_respawn, "respawn review",
                             "teleported %.1f m in %.2f s from idx %s (road %s); "
                             "40 s trace in %s/sim.trace"
                             % (jump, dt, pidx, rid, OUT_DIR), xy=(px, py))
        self.prev = (now, x, y, idx)

        # ---- off the drivable surface our map knows about -----------------
        off, orid = self.off_surface(x, y)
        if off > OFF_MAP_M:
            self.offmap_since = self.offmap_since or now
            if now - self.offmap_since > 0.5:
                self.n_offmap += 1
                self.finding("offmap_%s" % (idx // 30 if idx else 0), "map mismatch",
                             "ego is %.1f m outside every driving lane the .xodr "
                             "knows of (closest road %s, planned road %s, idx %s)"
                             % (off, orid, rid, idx), xy=(x, y))
        else:
            self.offmap_since = None

        # ---- drifted off the plan -----------------------------------------
        if idx is not None and 0 <= idx < len(self.path):
            lo, hi = max(0, idx - 40), min(len(self.path), idx + 40)
            dmin = min(math.hypot(self.path[i][0] - x, self.path[i][1] - y)
                       for i in range(lo, hi))
            if dmin > OFF_PATH_M:
                if idx >= len(self.path) - RESTART_END_IDX:
                    # The path stops at the last waypoint with no run-out, so
                    # the car rolls past it before it can stop. Where it comes
                    # to rest relative to the finish line is worth knowing;
                    # calling it a tracking failure is not.
                    self.finding("finish_overrun", "finish placement",
                                 "came to rest %.1f m from the last path point "
                                 "(idx %s, road %s) -- the path has no run-out "
                                 "past the final waypoint"
                                 % (dmin, idx, rid), xy=(x, y))
                else:
                    self.finding("offpath_%s" % (idx // 30), "off path",
                                 "%.1f m from the global path at idx %s (road %s)"
                                 % (dmin, idx, rid), xy=(x, y))

        # ---- stopped -------------------------------------------------------
        at_finish = (idx is not None
                     and idx >= len(self.path) - RESTART_END_IDX)
        if v < 0.3:
            self.stopped_since = self.stopped_since or now
            held = now - self.stopped_since
            if held > 8.0 and not at_finish:
                self.finding("stop_%s_%d" % (idx, int(held // 10)),
                             "rule 8 watch",
                             "stopped %.0f s at idx %s (road %s), event=%s reason=%s"
                             % (held, idx, rid, g.get("activeEvent"),
                                g.get("localPlanReason")), xy=(x, y))
        else:
            self.stopped_since = None

    def on_summary(self):
        return ("  respawns seen        %d\n"
                "  off-map episodes     %d" % (self.n_respawn, self.n_offmap))


if __name__ == "__main__":
    main(SimAgent)
