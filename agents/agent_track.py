"""Which way does the car miss its own path, and why?

Every tight corner on this route shows the car 0.4 to 0.9 m off the line, and
the clearance monitor reads 0.19 m to the kerb while it happens. "Off the
path" is not a diagnosis though: cutting the inside and running wide are
opposite faults with opposite fixes, and the existing monitors only report
the magnitude.

So this records the SIGNED error -- positive left of the path, negative right
-- alongside the curvature, the speed, the steering being commanded and the
steering the geometry actually needs. Cutting in and understeering are then
told apart by sign against the direction of the turn, and a saturated
steering command is visible as its own thing rather than being inferred.
"""
import math
import os
import sys
import time

sys.path.insert(0, os.path.expanduser("~/hlvtd_controller"))
from agent_base import Agent, main, OUT_DIR, world_to_ego, MAP_XODR, route_csv

WHEELBASE_M = 2.944
STEER_MAX_RAD = 0.48
TIGHT_R_M = 25.0          # a corner worth recording
REPORT_M = 0.45           # error worth calling out


class TrackAgent(Agent):
    name = "track"
    period = 0.1

    def __init__(self):
        super().__init__()
        os.chdir(os.path.expanduser("~/hlvtd_controller"))
        from odr_map import OdrMap
        import route_loader as RL
        m = OdrMap(MAP_XODR)
        wp = RL.load_route_csv(route_csv(self.say))
        built = RL.build_global_path_with_maneuvers(m, wp)
        self.path, self.rids, self.kap = built[0], built[2], built[7]
        self.own = built[8]
        self.say("path %d pts" % len(self.path))
        self.csv = open(os.path.join(OUT_DIR, "track.csv"), "a", buffering=1)
        self.csv.write("t,idx,road,R,v_kmh,err_signed,cut_or_wide,steer,"
                       "steer_needed,saturated,own_l,own_r,reason,event,nearest\n")
        self.worst_cut = 0.0
        self.worst_wide = 0.0
        self.n_cut = 0
        self.n_wide = 0
        self.sat_ticks = 0
        self.ticks = 0

    # ------------------------------------------------------------------
    def signed_error(self, x, y, idx):
        """Lateral offset from the path, positive to the LEFT of travel."""
        lo, hi = max(0, idx - 40), min(len(self.path), idx + 40)
        best, bi = 9e9, idx
        for i in range(lo, hi):
            px, py, _ = self.path[i]
            d = (px - x) ** 2 + (py - y) ** 2
            if d < best:
                best, bi = d, i
        px, py, ph = self.path[bi]
        nx, ny = -math.sin(ph), math.cos(ph)
        return (x - px) * nx + (y - py) * ny, bi

    def turn_sign(self, idx):
        """+1 for a left-hand bend, -1 for a right-hand one, 0 straight."""
        a, b = max(0, idx - 4), min(len(self.path) - 1, idx + 4)
        if b <= a:
            return 0
        dh = (self.path[b][2] - self.path[a][2] + math.pi) % (2 * math.pi) - math.pi
        if abs(dh) < math.radians(2):
            return 0
        return 1 if dh > 0 else -1

    # ------------------------------------------------------------------
    def on_state(self, d):
        if self.path_stale:
            # the route this agent was built against has been replaced
            return
        e, g, c = d["ego"], d["debug"], d.get("control") or {}
        idx = g.get("pathProgressIdx")
        if idx is None or idx >= len(self.path):
            return
        x, y, v = e["x"], e["y"], e.get("speedEst") or 0.0
        self.ticks += 1

        k = self.kap[idx] if idx < len(self.kap) else 0.0
        R = (1.0 / k) if k > 1e-6 else 99999.0
        err, bi = self.signed_error(x, y, idx)
        ts = self.turn_sign(bi)
        steer = c.get("steering") or 0.0
        # what the geometry alone asks for at this radius
        needed = math.atan(WHEELBASE_M * k) if k > 1e-6 else 0.0
        sat = abs(steer) >= STEER_MAX_RAD - 1e-3
        if sat:
            self.sat_ticks += 1

        # error to the OUTSIDE of the bend is running wide; to the inside is
        # cutting. ts is +1 for a left bend, and left of the path is +err, so
        # the inside of a left bend is +err.
        kind = "-"
        if ts != 0 and abs(err) > 0.05:
            inside = (err * ts) > 0
            kind = "cut" if inside else "wide"
            if inside:
                self.worst_cut = max(self.worst_cut, abs(err))
            else:
                self.worst_wide = max(self.worst_wide, abs(err))

        if R < TIGHT_R_M or abs(err) > 0.3:
            ol, orr = self.own[idx] if idx < len(self.own) else (0.0, 0.0)
            # the plan reason and the nearest object come along because a car
            # that is off the global path on purpose -- nudged around an
            # obstacle by the local planner -- must not be counted as a
            # tracking fault, and nothing else recorded here separates them
            self.csv.write("%.1f,%d,%s,%.1f,%.1f,%+.3f,%s,%+.3f,%+.3f,%d,%+.2f,%+.2f,%s,%s,%s\n"
                           % (time.time() - self.t0, idx, self.rids[idx], min(R, 9999.0),
                              v * 3.6, err, kind, steer, needed, int(sat), ol, orr,
                              g.get("localPlanReason") or "-",
                              g.get("activeEvent") or "-",
                              ("%.1f" % g["nearestObjectDist"]) if g.get("nearestObjectDist") else "-"))

        if abs(err) >= REPORT_M and kind != "-":
            if kind == "cut":
                self.n_cut += 1
            else:
                self.n_wide += 1
            self.finding("trk_%d" % (idx // 12), "tracking",
                         "%s the corner by %.2f m at idx %s (road %s, R=%.0f m, "
                         "%.0f km/h, steer %+.3f of %.2f%s)"
                         % ("CUTTING" if kind == "cut" else "RUNNING WIDE on",
                            abs(err), idx, self.rids[idx], R, v * 3.6, steer,
                            STEER_MAX_RAD, ", SATURATED" if sat else ""),
                         xy=(x, y))

    def on_summary(self):
        return ("  worst cut (inside the bend)   %.2f m   episodes %d\n"
                "  worst wide (outside)          %.2f m   episodes %d\n"
                "  steering saturated            %d of %d ticks"
                % (self.worst_cut, self.n_cut, self.worst_wide, self.n_wide,
                   self.sat_ticks, self.ticks))


if __name__ == "__main__":
    main(TrackAgent)
