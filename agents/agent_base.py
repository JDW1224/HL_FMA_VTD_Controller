"""Shared plumbing for the monitoring agents.

Each agent is a small process that polls the controller's own /api/state and
writes two things: a rolling log of what it saw, and a findings file of what
it judged to be wrong. Findings name the competition rule they belong to, so
what comes out is directly comparable to how the run will be scored.

They are deliberately separate processes. A monitor that shares the control
loop's process can stall it, and one that shares another monitor's process
makes any crash take out the rest.
"""
import json
import math
import os
import sys
import time
import urllib.request

# The map the car is actually driven on.
#
# Five agents each had this path written out by hand, and all five still named
# HL_FMA_VTD_LivingLab.xodr after the route and the server moved to the clean
# one. They were judging the drive against a different map from the one being
# driven -- which is how the same junction came out as road 803 to the
# clearance agent and road 815 to the path, and three major sidewalk
# violations were recorded in places the car never left the tarmac.
MAP_XODR = "data/HL_FMA_VTD_LivingLab_clean.xodr"


API = os.environ.get("HLVTD_API", "http://127.0.0.1:8765/api/state")
OUT_DIR = os.environ.get("HLVTD_AGENT_DIR", "/tmp/hlvtd_agents")
#: where the server records which route it is actually driving
ROUTE_HINT = os.path.join(OUT_DIR, "route.txt")
DEFAULT_ROUTE = "data/route_all.csv"


def route_csv(log=None):
    """The route the server loaded, not the one that used to be hard-coded.

    Falls back to the default and says so, because an agent silently scoring
    the wrong route is worse than one that does not start.
    """
    try:
        with open(ROUTE_HINT, encoding="utf-8") as f:
            path = f.read().strip()
        if path and os.path.exists(path):
            return path
        why = "route.txt names %r, which is not there" % path
    except Exception as exc:
        why = "no route.txt (%s)" % exc
    if log is not None:
        log("WARNING falling back to %s -- %s; path indices and road numbers "
            "will be wrong if the server is driving something else"
            % (DEFAULT_ROUTE, why))
    raise RuntimeError("Scoring route unavailable: " + why)


# How old a frame may be and still count as the car's present state. VTD
# sends at ~30 Hz, so anything past half a second means it is not running.
FRAME_STALE_S = 0.5


class Agent:
    name = "agent"
    period = 0.2

    def __init__(self):
        os.makedirs(OUT_DIR, exist_ok=True)
        self.log_path = os.path.join(OUT_DIR, "%s.log" % self.name)
        self.findings_path = os.path.join(OUT_DIR, "%s.findings" % self.name)
        self.log_f = open(self.log_path, "a", buffering=1)
        self.find_f = open(self.findings_path, "a", buffering=1)
        self.t0 = time.time()
        self.samples = 0
        self.seen = set()          # findings already reported, to avoid spam

    # ---------------------------------------------------------------- io
    def say(self, msg):
        self.log_f.write("%7.1f  %s\n" % (time.time() - self.t0, msg))

    def finding(self, key, rule, msg, xy=None, evidence=None):
        """Report something wrong. `key` dedupes: the same problem at the
        same place is logged once, with a count, rather than every tick.

        `xy` puts it on the map. Findings are appended to a shared file that
        the controller serves at /api/findings, so anything an agent notices
        shows up in the debug viewer where it happened -- which is the only
        way to tell at a glance whether a cluster of them is one bad place
        or a problem spread over the whole route."""
        if key in self.seen:
            return
        self.seen.add(key)
        self.find_f.write("%7.1f  [%s] %s\n" % (time.time() - self.t0, rule, msg))
        if xy is not None:
            self._publish(rule, msg, xy, key, evidence)

    def _publish(self, rule, msg, xy, key=None, evidence=None):
        # Carry the driving context, not just the coordinates.
        #
        # A finding that says only "x, y" answers where but not what the car
        # was doing, and every diagnosis this session started by going back
        # for exactly that: which path index, which road, how fast, what the
        # planner thought it was doing. Recording it at the moment of the
        # event costs nothing and removes a round trip.
        ctx = getattr(self, "_last_ctx", {}) or {}
        rec = {"t": round(time.time(), 1), "agent": self.name, "rule": rule,
               "msg": msg, "x": round(xy[0], 2), "y": round(xy[1], 2)}
        rec.update(ctx)
        rec["eventId"] = str(key)
        rec["evidence"] = evidence or {}
        try:
            rec["runId"] = json.load(open(os.path.join(OUT_DIR, "session.json")))["sessionId"]
        except (OSError, KeyError, ValueError):
            rec["runId"] = None
        line = json.dumps(rec, ensure_ascii=False)
        # append-only and one record per line, so a reader mid-write sees at
        # worst a truncated last line rather than a corrupt file
        try:
            with open(os.path.join(OUT_DIR, "findings.jsonl"), "a") as f:
                f.write(line + "\n")
        except OSError:
            pass

    # ---------------------------------------------------------------- run
    def poll(self):
        try:
            with urllib.request.urlopen(API, timeout=2) as r:
                return json.load(r)
        except Exception:
            return None

    #: set when the controller replaced the path this agent was built against
    path_stale = False
    _path_version = None

    def on_gap(self):
        """The simulator stopped and started again; forget elapsed time.

        Every duration rule on this project is written as "by this much, FOR
        this long", and each agent tracks that with an attribute holding the
        moment the condition began. None of them mean anything across a pause,
        so they are all cleared. Naming them consistently `<something>_since`
        is what makes one line here enough for every agent.
        """
        for name in list(vars(self)):
            if name.endswith("_since"):
                setattr(self, name, None)

    def on_state(self, d):
        raise NotImplementedError

    def on_summary(self):
        return ""

    def run(self, duration=None):
        self.say("start (api=%s)" % API)
        last_live = None
        while duration is None or time.time() - self.t0 < duration:
            d = self.poll()
            if d is None:
                if last_live is not False:
                    self.say("controller not answering")
                    last_live = False
                time.sleep(1.0)
                continue
            # A paused simulator is not a stopped car.
            #
            # The live flag alone was not enough: with VTD paused the state
            # endpoint kept answering with the last frame, the car read as
            # stationary, and the agents went on judging it. Fourteen seconds
            # of that produced a minor AND a major for "failing to move on
            # green" plus a sidewalk major, none of which happened -- the car
            # was parked in a frozen frame while I restarted the stack.
            #
            # So the frame has to be recent as well as present.
            age = d.get("frameAgeS")
            fresh = age is None or age < FRAME_STALE_S
            live = (bool(d.get("live")) and d.get("ego") is not None and fresh)
            if live != last_live:
                self.say("live=%s connected=%s%s"
                         % (live, d.get("connected"),
                            "" if fresh else "  (frame %.1fs old)" % age))
                if live and last_live is False:
                    # Time passed that the car did not drive through. Anything
                    # measuring "how long has this been true" would count the
                    # pause as part of the offence, so those timers restart.
                    self.on_gap()
                last_live = live
            if live:
                # Has the controller replaced the path under us?
                #
                # An agent that builds its own copy of the route indexes
                # everything by pathProgressIdx. When the server replans, that
                # index means something else entirely, and the readings do not
                # come out wrong-looking -- they come out confident and wrong:
                # 100.17 m out of lane, a lane change from 3 to 4 while the
                # car sits in lane 1, one index reported on two roads a minute
                # apart. Better to say nothing than to say that.
                pv = (d.get("debug") or {}).get("pathVersion")
                if pv is not None:
                    if self._path_version is None:
                        self._path_version = pv
                    elif pv != self._path_version:
                        if not self.path_stale:
                            self.say("path was replaced (version %s -> %s); "
                                     "path-based checks are off until restart"
                                     % (self._path_version, pv))
                        self.path_stale = True
                frame_id = d.get("frameSeq")
                if frame_id is not None and frame_id == getattr(self, "_last_frame_id", None):
                    time.sleep(self.period)
                    continue
                self._last_frame_id = frame_id
                self.samples += 1
                g = d.get("debug") or {}
                e = d.get("ego") or {}
                self._last_ctx = {
                    "frameSeq": d.get("frameSeq"),
                    "idx": g.get("pathProgressIdx"),
                    "road": g.get("egoRoad"),
                    "lane": g.get("egoLane"),
                    "kmh": round((e.get("speedEst") or 0.0) * 3.6, 1),
                    "event": g.get("activeEvent"),
                    "reason": g.get("localPlanReason"),
                    "offPathM": g.get("offPathM"),
                }
                try:
                    self.on_state(d)
                except Exception as exc:
                    self.say("ERROR in on_state: %r" % exc)
            time.sleep(self.period)
        s = self.on_summary()
        if s:
            self.say("SUMMARY\n" + s)


def world_to_ego(dx, dy, hdg):
    c, s = math.cos(hdg), math.sin(hdg)
    return dx * c + dy * s, -dx * s + dy * c


def main(cls):
    dur = float(sys.argv[1]) if len(sys.argv) > 1 else None
    cls().run(dur)
