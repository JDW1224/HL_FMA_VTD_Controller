"""Is the car actually getting anywhere?

Watches progress, stalls and link health -- the failure modes that end a run
rather than merely cost points. A stall here is worth more attention than a
violation: rule 15 allows one respawn per section and charges -6 for each
one after, and a car that has stopped for good scores nothing further at all.
"""
import math
import time

from agent_base import Agent, main, MAP_XODR, route_csv


class DriveAgent(Agent):
    name = "drive"
    period = 0.25

    STALL_S = 5.0            # rule 8 calls 5 s a minor, 10 s a major
    STALL_MAJOR_S = 10.0
    FINISH_SLACK_IDX = 3     # near enough to the last point to be the finish

    def __init__(self):
        super().__init__()
        # Where the route ends. Without it, arriving reads as a ten-second
        # stall with no reason given -- which is exactly what it looked like
        # on the last run.
        self.finish_idx = None
        try:
            import os as _os
            import sys as _sys
            _sys.path.insert(0, _os.path.expanduser("~/hlvtd_controller"))
            _os.chdir(_os.path.expanduser("~/hlvtd_controller"))
            from odr_map import OdrMap
            import route_loader as RL
            wp = RL.load_route_csv(route_csv(self.say))
            path = RL.build_global_path_with_maneuvers(OdrMap(MAP_XODR), wp)[0]
            self.finish_idx = len(path) - 1
            self.say("route ends at idx %d" % self.finish_idx)
        except Exception as exc:
            self.say("WARNING no route: a stop at the finish will read as a "
                     "stall (%s)" % exc)
        self.prev_xy = None
        self.dist = 0.0
        self.max_idx = 0
        self.stall_since = None
        self.stall_ctx = None
        self.stall_count = 0
        self.stale_ticks = 0
        self.top_speed = 0.0

    def on_state(self, d):
        e, g = d["ego"], d["debug"]
        v = e["speedEst"]
        idx = g.get("pathProgressIdx", 0)
        self.top_speed = max(self.top_speed, v)
        if self.prev_xy:
            self.dist += math.hypot(e["x"] - self.prev_xy[0], e["y"] - self.prev_xy[1])
        self.prev_xy = (e["x"], e["y"])

        if idx > self.max_idx:
            self.max_idx = idx

        age = d.get("frameAgeS")
        if age is not None and age > 0.5:
            self.stale_ticks += 1

        # Rule 8 applies ONLY on green, within 30 m of the front bumper.
        tl=d.get("trafficLight") or {};dist=g.get("tlDistM")
        green=tl.get("stateName") in ("GREEN","LEFT_ARROW","GREEN_LEFT")
        eligible=green and dist is not None and 0<=dist<=30
        # Observable nearby road users are evidence for justified stopping;
        # a controller event label alone is not evidence.
        blocked=False
        for o in d.get("objects",[]):
            dx,dy=o["x"]-e["x"],o["y"]-e["y"]
            forward,left=dx*math.cos(e["heading"])+dy*math.sin(e["heading"]),-dx*math.sin(e["heading"])+dy*math.cos(e["heading"])
            if -2<forward<25 and abs(left)<3+o.get("width",0)/2:blocked=True
        if v<0.1 and eligible and not blocked:
            if self.stall_since is None:
                self.stall_since=time.monotonic();self.stall_count+=1
            held=time.monotonic()-self.stall_since
            if held>=5:
                sev="major" if held>=10 else "minor"
                self.finding("green_%s_%s"%(self.stall_count,sev),"rule 8 "+sev,
                             "녹색 정지선 30m 이내, 관측 장애물 없이 %.2f초 정차"%held,
                             xy=(e["x"],e["y"]),evidence={"bumperDistanceM":dist,"durationS":held,"signal":tl.get("stateName")})
        else:self.stall_since=None

    def on_summary(self):
        mins = (time.time() - self.t0) / 60.0
        return ("  distance      %.0f m in %.1f min\n"
                "  furthest idx  %d\n"
                "  top speed     %.1f km/h\n"
                "  stalls >=3 s  %d\n"
                "  stale ticks   %d of %d"
                % (self.dist, mins, self.max_idx, self.top_speed * 3.6,
                   self.stall_count, self.stale_ticks, self.samples))


if __name__ == "__main__":
    main(DriveAgent)
