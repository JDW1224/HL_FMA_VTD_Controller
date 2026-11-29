#!/bin/bash
# One screen of "what is the simulation doing right now, and what have the
# agents caught since I last looked".
#
# The agents each keep their own clock, so a raw findings file cannot be read
# for recency -- this converts every line to wall-clock minutes ago, which is
# the only form in which "is this still happening" is answerable.
set -u
OUT=/tmp/hlvtd_agents
SINCE=${1:-300}          # seconds back to report on

python3 - "$OUT" "$SINCE" <<'PY'
import json, os, sys, time, urllib.request
out_dir, since = sys.argv[1], float(sys.argv[2])
now = time.time()

try:
    with urllib.request.urlopen("http://127.0.0.1:8765/api/state", timeout=3) as r:
        d = json.load(r)
except Exception as exc:
    print("controller not answering: %r" % exc)
    d = None

if d and d.get("ego"):
    e, g = d["ego"], d["debug"]
    print("EGO   %.1f, %.1f   %.1f km/h   idx %s   frameAge %.2fs   live=%s"
          % (e["x"], e["y"], (e.get("speedEst") or 0) * 3.6,
             g.get("pathProgressIdx"), d.get("frameAgeS") or 0, d.get("live")))
    print("PLAN  event=%s  reason=%s  lanes=%s  overtaking=%s  target=%.1f km/h"
          % (g.get("activeEvent"), g.get("localPlanReason"), g.get("laneCount"),
             g.get("overtaking"), (g.get("targetSpeedMps") or 0) * 3.6))
    print("TL    %s  dist=%s  stopLine=%s   lead=%s m"
          % (g.get("tlReason"), g.get("tlDistM"), g.get("tlIsStopLine"),
             g.get("leadGapM")))
    print("OBJ   %d tracked, nearest %s m, worst local clearance %s m"
          % (len(d.get("objects") or []), g.get("nearestObjectDist"),
             g.get("localWorstClearanceM")))
print()

# an agent's log line 1 is written at its start, so its t0 is the mtime of the
# log minus the last timestamp in it -- enough to age its findings correctly
for name in ("sim", "clearance", "drive", "control", "events", "map", "watchdog"):
    lp = os.path.join(out_dir, name + ".log")
    fp = os.path.join(out_dir, name + ".findings")
    if not os.path.exists(fp) or os.path.getsize(fp) == 0:
        continue
    try:
        last = [l for l in open(lp) if l.strip()][-1]
        t0 = os.path.getmtime(lp) - float(last.split()[0])
    except Exception:
        t0 = os.path.getmtime(fp)
    rows = []
    for line in open(fp, encoding="utf-8", errors="replace"):
        try:
            age = now - (t0 + float(line.split()[0]))
        except Exception:
            continue
        if age <= since:
            rows.append((age, line.split(None, 1)[1].rstrip()))
    if rows:
        print("== %s ==" % name)
        for age, txt in rows[-12:]:
            print("   %4.0fs ago  %s" % (age, txt))
        print()
PY
