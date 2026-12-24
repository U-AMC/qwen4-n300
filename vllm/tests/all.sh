#!/bin/bash
# all.sh PORT   every check of the vLLM server, on the card, one after the other: with drafts (long texts, vLLM's own benchmark, stopped in the middle of an answer),
# without drafts (features, speed, stopped in the middle of reading), then started and stopped idle. Only while the usual server is off. Logs: log/all_*.log
cd "$(dirname "$(readlink -f "$0")")/../.." || exit 1; port=$1 U=http://127.0.0.1:$1; source ./config.sh; card_env > /dev/null 2>&1
busy() { curl -sN $U/v1/completions -H 'Content-Type: application/json' -d "$1" > /dev/null & sleep $2; t=$(date +%s); ./stop.sh; echo "STOP $3: $(($(date +%s) - t)) s, killed by force: $(grep -c 'force killing' log/serve.log), card closed: $(grep -c 'starting resource teardown' log/serve.log), errors: $(grep -vE 'DEBUG' log/serve.log | grep -cE 'Traceback|TT_FATAL|TT_THROW')"; until flock -n "$N300_LOCK" true; do sleep 1; done; cp log/serve.log log/all_$4.server; }
date +%T; vllm/tests/up.sh $port || exit 1
python vllm/tests/door.py $U 2600 1 80 40; python vllm/tests/long.py $U 12000
vllm bench serve --backend openai --base-url $U --endpoint /v1/completions --model qwen4-35b-a3b --tokenizer $PWD/vllm/model --dataset-name random --random-input-len 1000 --random-output-len 200 --num-prompts 5 --max-concurrency 1 --ignore-eos --temperature 0 2>/dev/null | grep -E "Successful|throughput|Mean|P99|accept" | sed 's/^/BENCH /'
busy '{"model":"qwen4-35b-a3b","prompt":"Once upon a time","max_tokens":3000,"stream":true,"ignore_eos":true}' 4 "in the middle of an answer" on
date +%T; DRAFTS=off vllm/tests/up.sh $port || exit 1
python vllm/tests/features.py $U; python vllm/tests/speed.py $U 150 usual | tail -1
python -c "import json; print(json.dumps({'model': 'qwen4-35b-a3b', 'prompt': 'The report says that rain fell again. ' * 3000, 'max_tokens': 5}))" > log/long.json; busy @log/long.json 6 "in the middle of reading" off
date +%T; vllm/tests/up.sh $port || exit 1; busy '{"model":"qwen4-35b-a3b","prompt":"Hi","max_tokens":2}' 3 idle idle; date +%T; echo done
