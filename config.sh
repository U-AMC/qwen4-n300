# config.sh : settings that every script here reads (source it from the repository's root)
export LLM_SERVE=${LLM_SERVE:-$HOME/llm-serve}                          # Python environment (env.sh), weights, kernel cache, logs: docs/SETUP.md
export N300_LOCK=${N300_LOCK:-$HOME/ttxla/run/device.lock}              # whoever uses the card holds this lock
export Q4_WEIGHTS=${Q4_WEIGHTS:-$LLM_SERVE/ext/lottolabs/hf} Q4_PORT=${Q4_PORT:-$PWD/port}
card_env() { source "$LLM_SERVE/env.sh"; export TT_METAL_CACHE=$LLM_SERVE/cache/q4n300 TT_LOGGER_LEVEL=error PYTHONUNBUFFERED=1 PYTHONPATH=$Q4_PORT:$PYTHONPATH; }
health() { curl -s -m 3 -o /dev/null -w '%{http_code}' "$1/health"; }  # 200 = up
card_free() { flock -n "$N300_LOCK" true; }
