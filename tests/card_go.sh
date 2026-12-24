#!/bin/bash
# card_go.sh SECONDS PATTERN "NAME tests/x.py args"...   on the server, only while the Qwen4 server is off and nobody holds the card: runs the jobs, prints matching lines
max=$1 p=$2; shift 2; cd "$(dirname "$(readlink -f "$0")")/.." || exit 1
[ "$(curl -s -m 3 -o /dev/null -w '%{http_code}' localhost:8010/health)" = 000 ] || { echo "the server is up: use card_session.sh"; exit 3; }
flock -n ~/ttxla/run/device.lock true || { echo "the card is in use"; exit 3; }
rm -f log/session.log; js=("$@"); for j in "${js[@]}"; do set -- $j; rm -f "log/$1.log"; done
TRACE_MB=${TRACE_MB:-200} setsid nohup tests/card_session.sh 2 "${js[@]}" > log/session.log 2>&1 < /dev/null &
for i in $(seq 1 "$max"); do grep -q "session done" log/session.log 2>/dev/null && break; sleep 1; done
for j in "${js[@]}"; do set -- $j; echo "== $1"; grep -E "$p|^exit|rror:|TT_FATAL|TT_THROW" "log/$1.log" | grep -v riscv | cut -c1-220; done
