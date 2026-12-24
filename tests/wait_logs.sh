#!/bin/bash
# wait_logs.sh SECONDS PATTERN NAME ...   waits until every log/NAME.log has its "exit" line (or the time is over), then prints the lines that match
cd "$(dirname "$0")/.."; s=$1 p=$2; shift 2; for ((i = 0; i < s; i++)); do n=0; for j in "$@"; do grep -q "^exit" log/$j.log 2>/dev/null && n=$((n + 1)); done; [ $n = $# ] && break; sleep 1; done
for j in "$@"; do echo "== $j"; grep -E "$p" log/$j.log | tail -n "${LINES_MAX:-24}" | cut -c1-180; done
