#!/usr/bin/env bash
# stop.sh : stop the server started by serve.sh and wait until the card is closed and free.
cd "$(dirname "$(readlink -f "$0")")" || exit 1; source ./config.sh
pid=$(cat "$LLM_SERVE/logs/q4vllm.pid" 2>/dev/null) || { echo "no server recorded"; exit 0; }
grep -q "serve" /proc/$pid/cmdline 2>/dev/null && [ "$(readlink -f /proc/$pid/cwd)" = "$PWD" ] || { echo "server $pid is not running"; exit 0; }
kill "$pid"
for i in $(seq 1 120); do kill -0 "$pid" 2>/dev/null || { grep -q "force killing" log/serve.log 2>/dev/null && echo "WARNING: vLLM killed its engine; if the card does not open: ~/.tenstorrent-venv/bin/tt-smi -r 0"; echo "server $pid stopped"; exit 0; }; sleep 1; done
echo "server $pid did not stop in 120 s (do not kill -9 it: that wedges the card)"; exit 1
