"""Reconnect the controller when the simulator comes back.

The controller connects to VTD once, at startup, and does not retry -- a
deliberate choice, because an earlier attempt at automatic reconnection
created zombie sockets and was rolled back. The consequence is that every
time the simulator is stopped and restarted, the controller has to be
restarted by hand, which has happened repeatedly.

This does the same restart, but only on the one condition that makes it
safe: the controller says it is not connected AND the simulator's port is
actually accepting connections again. It never restarts a controller that is
working, and it backs off so a simulator that is up but not serving cannot
cause a restart loop.
"""
import os
import socket
import subprocess
import time

from agent_base import Agent, main

VTD_HOST = os.environ.get("HLVTD_VTD_HOST", "172.20.10.2")
VTD_PORT = int(os.environ.get("HLVTD_VTD_PORT", "9910"))
START = os.path.expanduser("~/hlvtd_controller/startController.sh")
MIN_GAP_S = 90.0          # never restart more often than this


class WatchdogAgent(Agent):
    name = "watchdog"
    period = 3.0

    def __init__(self):
        super().__init__()
        self.last_restart = 0.0
        self.restarts = 0
        self.was_connected = None

    def port_open(self):
        try:
            with socket.create_connection((VTD_HOST, VTD_PORT), timeout=3):
                return True
        except OSError:
            return False

    def run(self, duration=None):
        # this agent has to act while the controller is DOWN, so it cannot
        # use the base class's "only when live" loop
        self.say("watching %s:%d" % (VTD_HOST, VTD_PORT))
        while duration is None or time.time() - self.t0 < duration:
            d = self.poll()
            connected = bool(d and d.get("connected"))
            if connected != self.was_connected:
                self.say("controller connected=%s" % connected)
                self.was_connected = connected
            if not connected:
                if self.port_open():
                    if time.time() - self.last_restart >= MIN_GAP_S:
                        self.say("simulator is up but the controller is not "
                                 "connected -- restarting it")
                        try:
                            r = subprocess.run([START, VTD_HOST], timeout=180,
                                               capture_output=True, text=True)
                            self.say("restart exit=%d: %s" %
                                     (r.returncode, r.stdout.strip().splitlines()[-1]
                                      if r.stdout.strip() else ""))
                            self.restarts += 1
                            self.last_restart = time.time()
                        except Exception as exc:
                            self.say("restart failed: %r" % exc)
                    # else: still inside the backoff, say nothing
                else:
                    pass    # simulator genuinely down; nothing to do
            time.sleep(self.period)

    def on_summary(self):
        return "  restarts performed  %d" % self.restarts


if __name__ == "__main__":
    main(WatchdogAgent)
