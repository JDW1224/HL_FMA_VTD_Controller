"""Keep the last 60 s of everything, and save it whenever something happens.

The reason for this one: nearly every problem this session was found by
catching it live and then trying to make it happen again. That is slow and
sometimes impossible -- the car has usually driven on by the time anyone
looks. A ring buffer costs nothing and turns "it did something odd back
there" into a file that can be replayed and measured offline, as many times
as needed.

An incident is anything worth a second look: a violation, a stall, a
blockage, a hard brake, or a large tracking error. The file written holds
the whole window either side, so the lead-up is there too -- which is where
the cause usually is.
"""
import collections
import json
import math
import os
import time

from agent_base import Agent, main, OUT_DIR

WINDOW_S = 60.0
AFTER_S = 12.0
# A ceiling on how much of the disk this may take.
#
# A 60 s window at 10 Hz of full state is a few MB, and a lap produced 5,980
# of them. That is fine on its own; it is not fine on a host with 6.7 GB
# free, and a full disk is not a degraded recording -- it wedges WSL hard
# enough that the controller stops responding and the lap is lost. Which is
# what happened. Past the cap the agent keeps deciding what is interesting
# and says so in its log, it just stops writing windows to disk.
MAX_INCIDENTS = 600
MIN_FREE_MB = 1500


class RecorderAgent(Agent):
    name = "recorder"
    period = 0.05          # 20 Hz, the rate the controller runs at

    def __init__(self):
        super().__init__()
        self.buf = collections.deque()
        self.pending = []          # incidents still collecting their tail
        self.n_saved = 0
        self._cap_said = False
        self._disk_said = False
        self.inc_dir = os.path.join(OUT_DIR, "incidents")
        os.makedirs(self.inc_dir, exist_ok=True)
        self.prev = None

    # ------------------------------------------------------------------
    def _reasons(self, d):
        """Why this tick might be worth keeping. Empty means it is not."""
        out = []
        e, g = d["ego"], d["debug"]
        v = e["speedEst"]
        a = d["control"]["targetAccel"]
        ev = g.get("activeEvent") or ""
        rs = g.get("localPlanReason") or ""

        if a <= -5.0:
            out.append("hard brake %.1f" % a)
        if rs == "BLOCKED":
            out.append("local path blocked")
        if g.get("tlWrongLane"):
            # Say which head and how far. A rejection 100 m out is routine;
            # one inside the braking distance is a red about to be run.
            d = g.get("tlRejectedDistM")
            out.append("head %s rejected (ours is %s)%s"
                       % (g.get("tlNamedController"),
                          g.get("tlOurController") or "none declared",
                          "" if d is None else " at %.0f m" % d))
        if self.prev is not None:
            pv, pev = self.prev
            if pv > 2.0 and v < 0.3:
                out.append("came to a stop from %.1f km/h" % (pv * 3.6))
            if ev != pev and ev in ("OVERTAKE", "PEDESTRIAN_YIELD",
                                    "OBJECT_AVOID_BLOCKED"):
                out.append("entered %s" % ev)
        self.prev = (v, ev)
        return out

    # ------------------------------------------------------------------
    def room_to_write(self):
        """Is there still disk, and still headroom under the cap?"""
        if self.n_saved >= MAX_INCIDENTS:
            if not self._cap_said:
                self._cap_said = True
                self.say("incident cap reached (%d) -- still watching, no "
                         "longer writing windows" % MAX_INCIDENTS)
            return False
        try:
            st = os.statvfs(self.inc_dir)
            free_mb = st.f_bavail * st.f_frsize / (1024.0 * 1024.0)
        except Exception:
            return True
        if free_mb < MIN_FREE_MB:
            if not self._disk_said:
                self._disk_said = True
                self.say("only %.0f MB free -- no longer writing windows"
                         % free_mb)
            return False
        return True

    def on_state(self, d):
        now = time.time()
        self.buf.append((now, d))
        while self.buf and now - self.buf[0][0] > WINDOW_S:
            self.buf.popleft()

        for inc in list(self.pending):
            if now - inc["t"] >= AFTER_S:
                self._write(inc)
                self.pending.remove(inc)

        why = self._reasons(d)
        if not why:
            return
        if not self.room_to_write():
            return
        # one incident per event, not one per tick
        if self.pending and now - self.pending[-1]["t"] < 4.0:
            return
        g = d["debug"]
        self.pending.append({
            "t": now,
            "why": why,
            "idx": g.get("pathProgressIdx"),
            "event": g.get("activeEvent"),
            "reason": g.get("localPlanReason"),
            "start": len(self.buf),
        })

    # ------------------------------------------------------------------
    def _write(self, inc):
        stamp = time.strftime("%H%M%S", time.localtime(inc["t"]))
        path = os.path.join(self.inc_dir,
                            "%s_idx%s.jsonl" % (stamp, inc["idx"]))
        with open(path, "w") as f:
            f.write(json.dumps({"incident": inc["why"], "idx": inc["idx"],
                                "event": inc["event"], "reason": inc["reason"],
                                "window_s": WINDOW_S, "after_s": AFTER_S}) + "\n")
            for t, d in self.buf:
                f.write(json.dumps({"t": round(t - inc["t"], 3), "state": d}) + "\n")
        self.n_saved += 1
        self.say("incident saved: %s  (%s)" % (os.path.basename(path),
                                               ", ".join(inc["why"])))
        self.finding("inc_%s_%s" % (inc["idx"], inc["why"][0][:12]), "incident",
                     "%s at idx %s (%s / %s) -> %s"
                     % (", ".join(inc["why"]), inc["idx"], inc["event"],
                        inc["reason"], os.path.basename(path)))

    def on_summary(self):
        return "  incidents saved  %d  (in %s)" % (self.n_saved, self.inc_dir)


if __name__ == "__main__":
    main(RecorderAgent)
