#!/bin/bash
# card_session.sh MINUTES "NAME test args" ...   takes the card from the server for tests and gives it back: waits until no request is running, stops the
# (SERVE_DIR = the folder whose server is started again, default this one)
# server, answers "back in about MINUTES" on its port, runs the jobs one after the other (log/NAME.log), starts the server again if it was running.
# Start it detached: setsid nohup tests/card_session.sh ... > log/session.log 2>&1 < /dev/null &
cd "$(dirname "$(readlink -f "$0")")/.." || exit 1; home=${SERVE_DIR:-$PWD}; port=8010; min=$1; shift; was=0
if grep -q serve_n300 "/proc/$(cat ~/llm-serve/logs/q4n300.pid 2>/dev/null)/cmdline" 2>/dev/null; then
  was=1; for i in $(seq 1 300); do curl -s -m 3 http://127.0.0.1:$port/health | grep -q '"busy": false' && break; sleep 1; done
  own-server/stop.sh || exit 1; python3 tests/standin.py $port "$min" & standin=$!
fi
for j in "$@"; do set -- $j; unset PYBIN; [ "$1" = q4 ] && { shift; export PYBIN="$HOME/llm-serve/q4/venv/bin/python -I"; }; n=$1; tests/card_job.sh "$@";     # "q4 NAME ...": in the first server's environment
  until grep -q "^exit" log/$n.log 2>/dev/null; do sleep 1; done; echo "$(date +%T) $n $(tail -1 log/$n.log)"; done
if [ $was = 1 ]; then
  kill $standin; wait $standin 2>/dev/null; env -u CTX -u TRACE_MB -u Q4_QSA_BUCKETS setsid nohup "$home/own-server/serve.sh" > ~/llm-serve/logs/q4n300.log 2>&1 < /dev/null &
  for i in $(seq 1 120); do [ "$(curl -s -m 3 -o /dev/null -w '%{http_code}' http://127.0.0.1:$port/health)" = 200 ] && break; sleep 1; done
fi
echo "$(date +%T) session done, server $(curl -s -m 3 http://127.0.0.1:$port/health | cut -c1-16)"
