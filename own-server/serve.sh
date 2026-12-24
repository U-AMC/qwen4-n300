#!/usr/bin/env bash
# own-server/serve.sh : the same model behind our own small server (port/tt_qwen4/serve_n300.py): a little faster than vLLM, OpenAI and Anthropic style API.
# PORT (8010), HOST (127.0.0.1; 0.0.0.0 opens it to the network, without any password), CTX (245760), DRAFTS (on | off), Q4_EFFORT = reasoning when a request names none
# (off | low | high | xhigh; default off). Queues behind any other job on the card. Stop it with own-server/stop.sh, never with kill -9 (that wedges the card).
cd "$(dirname "$(readlink -f "$0")")/.." || exit 1; source ./config.sh; card_env; trap '' HUP
exec 9> "$N300_LOCK"; flock 9
echo $$ > "$LLM_SERVE/logs/q4n300.pid"
exec python -m tt_qwen4.serve_n300 --host "${HOST:-127.0.0.1}" --port "${PORT:-8010}" --ctx "${CTX:-245760}" --effort "${Q4_EFFORT:-off}" --drafts "${DRAFTS:-on}"
