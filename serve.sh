#!/usr/bin/env bash
# serve.sh : Qwen4-35B-A3B on the n300 through vLLM and Tenstorrent's plugin. More arguments go to "vllm serve".
# PORT (8000), HOST (127.0.0.1; 0.0.0.0 opens it to the network, without any password unless you add --api-key), CTX (245760), DRAFTS (on | off).
# Typed in a terminal it goes to the background and says when it is ready (FOREGROUND=1: stays here). Stop it with stop.sh, never with kill -9 (that wedges the card).
cd "$(dirname "$(readlink -f "$0")")" || exit 1; source ./config.sh; mkdir -p log
if [ -t 1 ] && [ -z "$FOREGROUND" ]; then
  u=http://127.0.0.1:${PORT:-8000}
  [ "$(health $u)" = 200 ] && { echo "already running on $u"; exit 0; }
  card_free || { echo "the n300 is busy with another job or server (its lock is held); try again when it is free"; exit 1; }
  setsid nohup "$PWD/serve.sh" "$@" > log/serve.log 2>&1 < /dev/null & me=$!
  echo "starting Qwen4 with vLLM, about 50 s (log: $PWD/log/serve.log) ..."
  for i in $(seq 1 300); do
    [ "$(health $u)" = 200 ] && { echo "ready: $u/v1, model qwen4-35b-a3b. It keeps running and holds the n300 until $PWD/stop.sh"; exit 0; }
    kill -0 $me 2>/dev/null || break; sleep 1
  done
  echo "the server did not come up; the last lines of its log:"; grep -vE "DEBUG|^Config" log/serve.log | tail -12 | cut -c1-250; exit 1
fi
card_env
[ -f vllm/model/config.json ] || python vllm/make_model.py "$Q4_WEIGHTS" vllm/model || exit 1
export EXTRA_MODELS_DIR=$PWD/vllm/bundles TT_VLLM_BUILTIN_MODELS=0 TORCHDYNAMO_DISABLE=1 VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1
export VLLM_WORKER_SHUTDOWN_TIMEOUT_SECONDS=100   # vLLM gives its engine 0 s to end and then kills it (kill -9), in the middle of closing the card. Never lower this.
spec=(--speculative-config '{"method":"custom_class","model":"vllm_tt_plugin.model_owned_drafter","num_speculative_tokens":1}'); [ "${DRAFTS:-on}" = on ] || spec=()
trap '' HUP                                       # a closed terminal must not kill the engine while it has the card open
exec 9> "$N300_LOCK"; flock 9                     # queues behind any other job on the card
echo $$ > "$LLM_SERVE/logs/q4vllm.pid"
exec vllm serve "$PWD/vllm/model" --served-model-name qwen4-35b-a3b --host "${HOST:-127.0.0.1}" --port "${PORT:-8000}" \
  --max-model-len "${CTX:-245760}" --max-num-seqs 1 --max-num-batched-tokens 2944 --block-size 64 --no-enable-prefix-caching --no-async-scheduling "${spec[@]}" \
  --additional-config '{"tt": {"sample_on_device_mode": "all", "trace_region_size": 25165824}}' \
  --reasoning-parser qwen3 --enable-auto-tool-choice --tool-call-parser qwen3_xml --default-chat-template-kwargs '{"enable_thinking": false}' "$@"
