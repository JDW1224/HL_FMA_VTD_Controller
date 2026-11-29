#!/bin/bash
# Start, stop or read the monitoring agents.
#
#   ./agents.sh start      launch all four in the background
#   ./agents.sh stop       stop them
#   ./agents.sh status     what is running
#   ./agents.sh findings   everything they have flagged, newest last
#   ./agents.sh log <name> the rolling log of one agent
#
# They poll the controller's own HTTP API, so they neither touch nor can
# stall the control loop.

set -u
DIR="$HOME/hlvtd_controller/agents"
OUT="/tmp/hlvtd_agents"
AGENTS="drive control events map recorder watchdog clearance sim track signals rules"

case "${1:-status}" in

start)
  mkdir -p "$OUT"
  for a in $AGENTS; do
    if pgrep -f "agent_$a.py" > /dev/null; then
      echo "  $a already running"
      continue
    fi
    nohup python3 "$DIR/agent_$a.py" > "$OUT/$a.out" 2>&1 &
    echo "  $a started (pid $!)"
  done
  sleep 6
  echo
  echo "-- startup lines --"
  for a in $AGENTS; do
    printf "  %-8s " "$a"
    tail -1 "$OUT/$a.log" 2>/dev/null || echo "(no log yet)"
  done
  ;;

stop)
  for a in $AGENTS; do
    if pgrep -f "agent_$a.py" > /dev/null; then
      pkill -f "agent_$a.py"
      echo "  $a stopped"
    fi
  done
  ;;

status)
  for a in $AGENTS; do
    p=$(pgrep -f "agent_$a.py" | head -1)
    n=$(wc -l < "$OUT/$a.findings" 2>/dev/null || echo 0)
    printf "  %-8s %-12s findings:%s\n" "$a" "${p:+pid $p}${p:-stopped}" "$n"
  done
  ;;

findings)
  for a in $AGENTS; do
    if [ -s "$OUT/$a.findings" ]; then
      echo "===== $a ====="
      cat "$OUT/$a.findings"
      echo
    fi
  done
  ;;

log)
  tail -${3:-40} "$OUT/${2:-drive}.log"
  ;;

clear)
  rm -f "$OUT"/*.log "$OUT"/*.findings "$OUT"/*.out
  echo "  cleared $OUT"
  ;;

*)
  echo "usage: $0 {start|stop|status|findings|log <name>|clear}"
  ;;
esac
