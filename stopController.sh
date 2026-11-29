#!/bin/bash
# Stops the HLVTD controller/debug-viewer and scoring monitors. Does not touch VTD.
set -u

CONTROLLER_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

"$CONTROLLER_DIR/agents.sh" stop
if pgrep -f "[r]unwatch.py" > /dev/null; then
    pkill -f "[r]unwatch.py"
    echo "  runwatch stopped"
fi

if ! pgrep -f "python3 -u server.py" > /dev/null; then
    echo "No controller running."
    exit 0
fi

echo "Stopping: $(pgrep -f 'python3 -u server.py' | tr '\n' ' ')"
pkill -f "python3 -u server.py"
for _ in $(seq 1 25); do
    pgrep -f "python3 -u server.py" > /dev/null || break
    sleep 0.2
done
if pgrep -f "python3 -u server.py" > /dev/null; then
    pkill -9 -f "python3 -u server.py"
    sleep 0.5
fi
echo "Stopped."
