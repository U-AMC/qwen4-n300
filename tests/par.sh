#!/bin/bash
# simulator tests at the same time: par.sh SECONDS PATTERN "NAME wh|n300 CHIPS TEST args"...   prints the lines that match, stops waiting when all have ended
sec=$1 pat=$2; shift 2; cd "$(dirname "$(readlink -f "$0")")/.." || exit 1; mkdir -p log; names=()
for v in "$@"; do set -- $v; n=$1 m=$2 c=$3; shift 3; rm -f log/$n.log; (CHIPS=$c setsid sim/run.sh $n $m $sec "$@" >/dev/null 2>&1 &); names+=($n); done
tests/wait_logs.sh $((sec + 15)) "$pat" "${names[@]}"
