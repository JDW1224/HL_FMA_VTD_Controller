"""Where the car is on the map, and what the map does to it there.

Reports the defects the car actually meets rather than the ones the whole
route contains: the kinks it drives through, the corners tighter than it can
turn, the zones it enters. This is what says whether a map problem found
offline ever matters in practice.
"""
import math
import os
import sys

sys.path.insert(0, os.path.expanduser("~/hlvtd_controller"))
from agent_base import Agent, main, MAP_XODR, route_csv


#: how near the last path point counts as having arrived
FINISH_SLACK_IDX = 3


class MapAgent(Agent):
    name = "map"
    period = 0.3

    def __init__(self):
        super().__init__()
        os.chdir(os.path.expanduser("~/hlvtd_controller"))
        from odr_map import OdrMap
        import route_loader as RL
        import controller as C
        import server as S
        m = OdrMap(MAP_XODR)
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
        posted = [m.road_speed_limits.get(r, 60.0 / 3.6) for r in self.rids]
        posted = RL.apply_zone_proximity(posted, self.path, m.speed_markings)
        self.limit = RL.fill_zone_gaps(posted, self.path, 60.0 / 3.6)
        self.kinks = {k["idx"] for k in S.find_path_kinks(self.path)}
        self.r_min = C.WHEELBASE_M / math.tan(C.STEER_MAX_RAD)
        self.unfollowable = {i for i, k in enumerate(self.kappa)
                             if k > 1.0 / self.r_min}
        self.say("path %d pts, %d kinks, %d points tighter than R=%.2f m"
                 % (len(self.path), len(self.kinks), len(self.unfollowable),
                    self.r_min))
        self.zone_now = None
        self.road_now = None
        self.met_kinks = set()
        self.met_tight = set()
        self.max_idx = 0

    def on_state(self, d):
        if self.path_stale:
            # the route this agent was built against has been replaced
            return
        e, g = d["ego"], d["debug"]
        i = min(g.get("pathProgressIdx", 0), len(self.path) - 1)
        self.max_idx = max(self.max_idx, i)

        road = self.rids[i]
        if road != self.road_now:
            self.say("road %-6s lane %-3s lanes-in-our-direction %d  limit %.0f km/h"
                     % (road, self.lanes[i], self.counts[i], self.limit[i] * 3.6))
            self.road_now = road

        zone = round(self.limit[i] * 3.6)
        if zone != self.zone_now:
            self.say("speed zone -> %d km/h at idx %d (road %s)" % (zone, i, road))
            self.zone_now = zone

        # defects the car is actually driving through
        for j in range(i, min(i + 6, len(self.path))):
            if j in self.kinks and j not in self.met_kinks:
                self.met_kinks.add(j)
                px, py, _ = self.path[j]
                self.finding("kink_%d" % j, "path defect",
                             "driving through a kink at idx %d (road %s) "
                             "near (%.1f, %.1f)" % (j, self.rids[j], px, py), xy=(px, py))
            if j in self.unfollowable and j not in self.met_tight:
                self.met_tight.add(j)
                R = 1.0 / self.kappa[j]
                self.finding("tight_%d" % j, "path defect",
                             "path asks for R=%.1f m at idx %d (road %s); the car "
                             "cannot turn tighter than %.2f m"
                             % (R, j, self.rids[j], self.r_min), xy=self.path[j][:2])

        # is the ego even near its own path?
        px, py, ph = self.path[i]
        off = math.hypot(e["x"] - px, e["y"] - py)
        if off > 4.0 and i < len(self.path) - FINISH_SLACK_IDX:
            self.finding("lost_%d" % (i // 25), "tracking",
                         "%.1f m from the path at idx %d (road %s) -- the tracking "
                         "cursor may be on the wrong strand" % (off, i, road), xy=(e["x"], e["y"]))

    def on_summary(self):
        return ("  furthest idx      %d of %d\n"
                "  kinks driven      %d of %d on the route\n"
                "  too-tight driven  %d of %d on the route"
                % (self.max_idx, len(self.path), len(self.met_kinks),
                   len(self.kinks), len(self.met_tight), len(self.unfollowable)))


if __name__ == "__main__":
    main(MapAgent)
