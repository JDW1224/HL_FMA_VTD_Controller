"""Every traffic light VTD actually reports, and whether we can act on it.

The scenario declares 312 SignalControllers; the .xodr places 214. Comparing
those two numbers says nothing useful on its own -- what matters is the set
VTD actually sends while driving THIS route, and whether each of those can be
resolved to a stop line. A controller that exists in neither our map nor our
path costs nothing; one the car meets and cannot place is a red light it will
drive through.

So this records the id of every light the wire reports, once each, with the
state it was in and what the controller made of it.
"""
import math
import os
import sys
import time

sys.path.insert(0, os.path.expanduser("~/hlvtd_controller"))
from agent_base import Agent, main, OUT_DIR


class SignalAgent(Agent):
    name = "signals"
    period = 0.1

    def __init__(self):
        super().__init__()
        os.chdir(os.path.expanduser("~/hlvtd_controller"))
        from odr_map import OdrMap
        self.m = OdrMap("data/HL_FMA_VTD_LivingLab_clean.xodr")
        self.known = set()
        for c in self.m.controller_records():
            try:
                self.known.add(int(c.get("id")))
            except (TypeError, ValueError):
                pass
        self.say("map places %d controllers" % len(self.known))
        self.seen = {}
        self.csv = open(os.path.join(OUT_DIR, "signals.csv"), "a", buffering=1)
        self.csv.write("first_t,id,in_map,placeable,states,reasons,min_dist_m,"
                       "idx,road\n")

    def on_state(self, d):
        tl = d.get("trafficLight") or {}
        tid = tl.get("id")
        if not tid:
            return
        g = d["debug"]
        rec = self.seen.get(tid)
        if rec is None:
            placeable = False
            try:
                placeable = bool(self.m.controller_stop_xy(tid)
                                 or self.m.controller_xy(tid))
            except Exception:
                placeable = False
            rec = {"t": time.time() - self.t0, "states": set(), "reasons": set(),
                   "min": 9e9, "idx": g.get("pathProgressIdx"),
                   "road": g.get("egoRoad"), "in_map": tid in self.known,
                   "placeable": placeable, "written": False}
            self.seen[tid] = rec
            if not rec["in_map"] or not placeable:
                self.finding("unplaceable_%s" % tid, "signal not in map",
                             "VTD reported light %s but the .xodr cannot place "
                             "it (in map=%s, placeable=%s) -- nothing will brake "
                             "for it" % (tid, rec["in_map"], placeable),
                             xy=(d["ego"]["x"], d["ego"]["y"]))
        rec["states"].add(tl.get("stateName"))
        rec["reasons"].add(g.get("tlReason"))
        dist = g.get("tlDistM")
        if dist is not None and 0 < dist < rec["min"]:
            rec["min"] = dist

    def on_summary(self):
        placed = sum(1 for r in self.seen.values() if r["placeable"])
        for tid, r in sorted(self.seen.items()):
            self.csv.write("%.1f,%s,%s,%s,%s,%s,%s,%s,%s\n"
                           % (r["t"], tid, r["in_map"], r["placeable"],
                              "|".join(sorted(x for x in r["states"] if x)),
                              "|".join(sorted(x for x in r["reasons"] if x)),
                              ("%.1f" % r["min"]) if r["min"] < 9e8 else "",
                              r["idx"], r["road"]))
        return ("  distinct lights VTD reported  %d\n"
                "  of those our map can place    %d\n"
                "  cannot place                  %d"
                % (len(self.seen), placed, len(self.seen) - placed))


if __name__ == "__main__":
    main(SignalAgent)
