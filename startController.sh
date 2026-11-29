#!/bin/bash
# Starts the HLVTD controller/debug-viewer and scoring monitors.
# Assumes VTD is already up and running (00_HL_VTD setup) - this script does not touch VTD.
#
# Usage:
#   ./startController.sh                  # VTD on this same machine (127.0.0.1)
#   ./startController.sh <VTD_HOST_IP>     # VTD running on a different machine (split-PC setup)
#   ./startController.sh <VTD_HOST_IP> <ROUTE_CSV>
#
# Any server.py already running is stopped first: two instances cannot both
# hold port 8765, and the second one dies at startup with a confusing
# "Address already in use" rather than anything about the real problem.

set -u

CONTROLLER_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
LOG_DIR="/tmp/hlvtd_logs"
SCORE_DIR="/tmp/hlvtd_agents"
TOOLS_DIR="/home/a/hlvtd_tools"
mkdir -p "$LOG_DIR"
mkdir -p "$SCORE_DIR"

VTD_HOST="${1:-172.20.10.4}"
ROUTE_CSV="${2:-}"

cd "$CONTROLLER_DIR"

if [ -n "$ROUTE_CSV" ] && [ ! -f "$ROUTE_CSV" ]; then
    echo "Route file not found: $ROUTE_CSV"
    exit 1
fi
# A controller launch is a new scoring run. Stop every writer before
# archiving so old monitors cannot append previous-run events afterwards.
./agents.sh stop
if pgrep -f "[r]unwatch.py" > /dev/null; then
    pkill -f "[r]unwatch.py"
fi
for _ in $(seq 1 30); do
    pgrep -f 'agent_(drive|control|events|map|recorder|watchdog|clearance|sim|track|signals|rules)\.py|[r]unwatch\.py' > /dev/null || break
    sleep 0.2
done
if pgrep -f 'agent_(drive|control|events|map|recorder|watchdog|clearance|sim|track|signals|rules)\.py|[r]unwatch\.py' > /dev/null; then
    echo "Scoring monitors have not stopped; keeping existing records."
    exit 1
fi
if pgrep -f "python3 -u server.py" > /dev/null; then
    echo "Stopping running controller(s): $(pgrep -f 'python3 -u server.py' | tr '\n' ' ')"
    pkill -f "python3 -u server.py"
    for _ in $(seq 1 25); do
        pgrep -f "python3 -u server.py" > /dev/null || break
        sleep 0.2
    done
    if pgrep -f "python3 -u server.py" > /dev/null; then
        echo "  still alive, forcing"
        pkill -9 -f "python3 -u server.py"
        sleep 0.5
    fi
fi

python3 score_session.py "$ROUTE_CSV" "$VTD_HOST" || exit 1
echo "Starting HLVTD controller (VTD host: $VTD_HOST)..."
SERVER_ARGS=(python3 -u server.py --host "$VTD_HOST")
if [ -n "$ROUTE_CSV" ]; then
    if [ ! -f "$ROUTE_CSV" ]; then
        echo "Route file not found: $ROUTE_CSV"
        exit 1
    fi
    SERVER_ARGS+=(--route "$ROUTE_CSV")
fi
nohup "${SERVER_ARGS[@]}" > "$LOG_DIR/controller.log" 2>&1 &
CTRL_PID=$!

# The map parse plus route build takes ~15s; exiting after 1s reported
# success for a process that had not reached its first real work yet.
for _ in $(seq 1 60); do
    kill -0 "$CTRL_PID" 2>/dev/null || break
    if curl -sf -o /dev/null http://127.0.0.1:8765/api/state 2>/dev/null; then
        echo "Controller running (pid $CTRL_PID), HTTP up."
        echo "Starting scoring monitors..."
        ./agents.sh start
        if [ -f "$TOOLS_DIR/runwatch.py" ]; then
            if pgrep -f "[r]unwatch.py" > /dev/null; then
                echo "  runwatch already running"
            else
                nohup python3 -u "$TOOLS_DIR/runwatch.py" \
                    > "$SCORE_DIR/runwatch.err" 2>&1 &
                echo "  runwatch started (pid $!)"
            fi
        fi
        echo "Initial scoring status:"
        ./score.py
        echo "  log          : $LOG_DIR/controller.log"
        echo "  debug viewer : http://127.0.0.1:8765/"
        echo "  score        : ./score.py"
        echo "  monitors     : ./agents.sh status"
        echo "  stop         : ./stopController.sh"
        exit 0
    fi
    sleep 1
done

echo "controller failed to start - last log lines:"
tail -20 "$LOG_DIR/controller.log"
exit 1
