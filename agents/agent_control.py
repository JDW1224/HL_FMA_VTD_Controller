"""How well is the car tracking, and is it keeping to the limits?

Loads the same global path the controller built, so it can measure the real
cross-track error rather than trusting the controller's own account of it.
Scores against rules 1, 2 and 5.
"""
import math
import os
import sys
import time

sys.path.insert(0, os.path.expanduser("~/hlvtd_controller"))
from agent_base import Agent, main, MAP_XODR, route_csv


#: how near the last path point counts as having arrived
FINISH_SLACK_IDX = 3


class ControlAgent(Agent):
    name = "control"
    period = 0.2

    # rule 5 trips at 0.5 m onto the kerb; flag well before that
    CTE_WARN_M = 0.35
    CTE_BAD_M = 0.50
    # rule 1 allows 1 km/h over; rule 2 allows 1 km/h in a protected zone
    OVER_MINOR = 1.0 / 3.6

    def __init__(self):
        super().__init__()
        os.chdir(os.path.expanduser("~/hlvtd_controller"))
        from odr_map import OdrMap
        import route_loader as RL
        import controller as C
        self.C = C
        m = OdrMap(MAP_XODR)
        self.m = m
        wp = RL.load_route_csv(route_csv(self.say))
        # indexed, not unpacked: the builder gained lane-bound,
        # legality and adjacent-lane fields, and a fixed-arity
        # unpack here went stale in silence until the next
        # restart, when it died at startup instead
        built = RL.build_global_path_with_maneuvers(m, wp)
        (self.path, self.rids, self.grades, self.lanes,
         self.counts, self.edges, self.kappa) = (
            built[0], built[2], built[3], built[4], built[5],
            built[6], built[7])
        posted = [m.road_speed_limits.get(r, 50.0 / 3.6) for r in self.rids]
        # Grade speed against actual mapped zone, not controller lead-in/gap filling.
        # the limit the RULES use, not our internal target
        self.limit = posted
        self.say("path ready: %d points" % len(self.path))
        self.cte = {"straight": [], "gentle": [], "tight": []}
        self.over = 0
        self.worst_over = 0.0
        self.steer_prev = None
        self.chatter = []

    def on_state(self, d):
        if self.path_stale:
            # the route this agent was built against has been replaced
            return
        e, g = d["ego"], d["debug"]
        i = min(g.get("pathProgressIdx", 0), len(self.path) - 1)
        px, py, ph = self.path[i]
        nx, ny = -math.sin(ph), math.cos(ph)
        cte = (e["x"] - px) * nx + (e["y"] - py) * ny
        k = self.kappa[i]
        bucket = "straight" if k < 0.02 else ("gentle" if k < 0.06 else "tight")
        self.cte[bucket].append(abs(cte))

        # Past the last point there is no path to be off. The car coasts
        # beyond the finish with nothing left to track, and the distance to a
        # point it has already passed is not a lane departure.
        # Speed rules remain active through the finish.

        if abs(cte) > self.CTE_BAD_M:
            self.finding("cte_%d" % (i // 20), "rule 5 risk",
                         "%.2f m off the path at idx %d (R=%.0f m, %.0f km/h, road %s) "
                         "-- 0.5 m onto the kerb is a major"
                         % (abs(cte), i, (1.0 / k) if k > 1e-6 else 9999,
                            e["speedEst"] * 3.6, self.rids[i]), xy=(e["x"], e["y"]))
        elif abs(cte) > self.CTE_WARN_M and bucket == "tight":
            self.finding("ctew_%d" % (i // 20), "rule 5 watch",
                         "%.2f m off in a tight corner at idx %d (R=%.0f m)"
                         % (abs(cte), i, (1.0 / k) if k > 1e-6 else 9999), xy=(e["x"], e["y"]))

        from scoring_geometry import project
        rid, _, _ = self.m.nearest_road_s(e["x"], e["y"])
        lim = self.m.road_speed_limits.get(rid, 50.0/3.6)
        over = e["speedEst"] - lim
        if over > self.OVER_MINOR:
            self.over += 1
            self.worst_over = max(self.worst_over, over)
            zone = round(lim * 3.6)
            rule = "rule 2" if zone == 30 else "rule 1"
            sev = "major" if over * 3.6 > (5.0 if zone == 30 else 20.0) else "minor"
            self.finding("spd_%s_%s" % (rule, sev), "%s %s" % (rule, sev),
                         "%.1f km/h in a %d zone at idx %d (road %s), +%.1f over"
                         % (e["speedEst"] * 3.6, zone, i, self.rids[i], over * 3.6), xy=(e["x"], e["y"]))

        st = d["control"]["steering"]
        if self.steer_prev is not None:
            self.chatter.append(abs(st - self.steer_prev))
        self.steer_prev = st

    def on_summary(self):
        out = []
        for nm in ("straight", "gentle", "tight"):
            v = sorted(self.cte[nm])
            if not v:
                out.append("  %-9s no samples" % nm); continue
            out.append("  %-9s n=%5d  mean %.2f  p90 %.2f  max %.2f m"
                       % (nm, len(v), sum(v) / len(v),
                          v[int(0.9 * (len(v) - 1))], v[-1]))
        ch = (sum(self.chatter) / len(self.chatter)) if self.chatter else 0.0
        out.append("  speeding samples %d (worst +%.1f km/h)"
                   % (self.over, self.worst_over * 3.6))
        out.append("  steering chatter %.5f rad per tick" % ch)
        return "\n".join(out)


if __name__ == "__main__":
    main(ControlAgent)
