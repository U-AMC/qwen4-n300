#!/bin/bash
# up.sh PORT   starts the vLLM server on PORT (only while the usual server is off) and waits until it answers; shows what went wrong otherwise. Log: log/serve.log
cd "$(dirname "$(readlink -f "$0")")/../.." || exit 1; mkdir -p log
[ "$(curl -s -m 3 -o /dev/null -w '%{http_code}' localhost:8010/health)" = 000 ] || { echo "the usual server is up"; exit 3; }
PORT=$1 setsid nohup ./serve.sh > log/serve.log 2>&1 < /dev/null & me=$!
for i in $(seq 1 ${WAIT:-170}); do [ "$(curl -s -m 2 -o /dev/null -w '%{http_code}' localhost:$1/health)" = 200 ] && { echo "ready after ~$i s"; exit 0; }; kill -0 $me 2>/dev/null || break; sleep 1; done
echo "not up"; grep -vE "DEBUG|^Config\{|^ *$" log/serve.log | grep -E "Error|error|raise |assert|File .*(vllm|q4|tt_)" | tail -22 | cut -c1-260
