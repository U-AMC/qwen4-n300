#!/bin/bash
# ab_serve.sh NAME FOLDER CMD...   starts our own server of FOLDER (a copy of this repository) on port 8011, runs CMD (in this folder; URL in $U), stops it. Only while the usual server is off. Env such as DRAFTS goes to the server.
here="$(cd "$(dirname "$(readlink -f "$0")")/.." && pwd)"; n=$1 f=$2; shift 2; export U=http://127.0.0.1:8011
[ "$(curl -s -m 3 -o /dev/null -w '%{http_code}' localhost:8010/health)" = 000 ] || { echo "the usual server is up"; exit 3; }
until flock -n ~/ttxla/run/device.lock true; do sleep 1; done
PORT=8011 HOST=127.0.0.1 setsid nohup $f/own-server/serve.sh > $here/log/ab_$n.server 2>&1 < /dev/null & me=$!
for i in $(seq 1 300); do [ "$(curl -s -m 3 -o /dev/null -w '%{http_code}' $U/health)" = 200 ] && break; kill -0 $me 2>/dev/null || { echo "server ended"; exit 1; }; sleep 1; done
cd "$here"; echo "== $n"; "$@"; pid=$(cat ~/llm-serve/logs/q4n300.pid); [ "$(readlink -f /proc/$pid/cwd)" = "$(readlink -f $f)" ] && $f/own-server/stop.sh > /dev/null; until flock -n ~/ttxla/run/device.lock true; do sleep 1; done
