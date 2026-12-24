#!/bin/bash
# sim/run.sh NAME wh|n300|bh TIMEOUT test args...  -> log/NAME.log (own kernel cache per name, so runs can go in parallel)
Q="$(cd "$(dirname "$(readlink -f "$0")")/.." && pwd)"; Q4SIM=${Q4SIM:-$HOME/llm-serve/q4sim}; n=$1; dev=$2; to=$3; shift 3; mkdir -p "$Q/log"; [ -e "$Q/cache" ] || ln -s "$Q4SIM/cache" "$Q/cache"
export TT_METAL_CACHE="$Q4SIM/cache/$n"; source "$Q/sim/env.sh" "$dev"; cd /tmp
timeout "$to" "$PY" "$Q/tests/$1" "${@:2}" > "$Q/log/$n.log" 2>&1; echo "exit $?" >> "$Q/log/$n.log"
