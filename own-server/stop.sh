#!/usr/bin/env bash
# own-server/stop.sh : stop the server started by own-server/serve.sh and wait until the card is closed and free.
cd "$(dirname "$(readlink -f "$0")")/.." || exit 1; source ./config.sh
pid=$(cat "$LLM_SERVE/logs/q4n300.pid" 2>/dev/null) || { echo "no server recorded"; exit 0; }
grep -q serve_n300 /proc/$pid/cmdline 2>/dev/null || { echo "server $pid is not running"; exit 0; }
kill "$pid"
for i in $(seq 1 90); do kill -0 "$pid" 2>/dev/null || { echo "server $pid stopped"; exit 0; }; sleep 1; done
echo "server $pid did not stop in 90 s; look at $LLM_SERVE/logs/q4n300.log (do not kill -9 it: that wedges the card)"; exit 1
