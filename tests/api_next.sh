#!/bin/bash
# api_next.sh PORT MAX   on the server: starts our own server (own-server/) on PORT, not its usual one, runs all API checks and, up to MAX tokens, needles.py (ONLY=needles: just that); stops it again.
# KINDS=1: kinds.py (speed by kind of text) also with ONLY=needles; END=1: afterwards an answer up to the last token of the context (MAX = all of it); DRAFTS=off as for serve.sh
# Only while the usual server is off. It waits for the card like every other job. Logs: log/api_server.log, log/api.log, log/needles.log
cd "$(dirname "$(readlink -f "$0")")/.." || exit 1; port=$1 max=$2 url=http://127.0.0.1:$1
[ "$(curl -s -m 3 -o /dev/null -w '%{http_code}' localhost:8010/health)" = 000 ] || { echo "the usual server is up"; exit 3; }
[ "$ONLY" = needles ] || rm -f log/api.log; rm -f log/needles.log; export TT_METAL_OPERATION_TIMEOUT_SECONDS=30 TT_METAL_DISPATCH_TIMEOUT_COMMAND_TO_EXECUTE=$PWD/tests/on_hang.sh   # a hang ends the server with an error
PORT=$port HOST=127.0.0.1 setsid nohup own-server/serve.sh > log/api_server.log 2>&1 < /dev/null & me=$!
for i in $(seq 1 900); do [ "$(curl -s -m 3 -o /dev/null -w '%{http_code}' $url/health)" = 200 ] && break; kill -0 $me 2>/dev/null || { echo "server ended"; tail -5 log/api_server.log; exit 1; }; sleep 1; done
date +%T; [ "$ONLY" = needles ] || { python3 tests/serve_client.py $url basic follow think switch leave tools long > log/api.log 2>&1; echo "api exit $?"; grep -E "FAIL|RESULT|document|follow-up|rror" log/api.log; }; date +%T
[ "$ONLY" = needles ] && [ -z "$KINDS" ] || { python3 tests/kinds.py $url > log/kinds.log 2>&1; cat log/kinds.log; }
( source ~/llm-serve/env.sh; export Q4_WEIGHTS=$HOME/llm-serve/ext/lottolabs/hf; python tests/needles.py $url $max $3 > log/needles.log 2>&1; echo "needles exit $?"; [ -z "$END" ] || { python tests/needles.py $url $max end >> log/needles.log 2>&1; echo "end exit $?"; } ); tail -n 25 log/needles.log
pid=$(cat ~/llm-serve/logs/q4n300.pid); [ "$(readlink -f /proc/$pid/cwd)" = "$PWD" ] && own-server/stop.sh; date +%T
