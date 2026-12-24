#!/bin/bash
# sim/all.sh [SECONDS]   every simulator check at the same time (no card; about 25 jobs with 4 threads each); prints the results and "ALL PASSED" or what failed. Logs: log/s_*.log
# layer_test needs random weights and a reference made once: sim/run.sh NAME wh 900 gen_rand.py 0 (also 1, 2, 3) and sim/run.sh NAME wh 900 model_test.py ref 0 8 4 4 -
cd "$(dirname "$(readlink -f "$0")")/.." || exit 1; mkdir -p log; sec=${1:-600}; export OMP_NUM_THREADS=4; names=(); rm -f log/s_*.log log/s_*.done log/s_*.again
# with this many at once the simulator sometimes hits a time limit of its own ("Timeout waiting for Ethernet core"): such jobs get a second try at the end, when the rest is done
one() { sim/run.sh "$@"; touch log/$1.done; }; export -f one; declare -A args chips
go() { local n=s_$1 m=$2 c=$3; shift 3; args[$n]="$n $m $sec $*" chips[$n]="$c ${WIDE:-0}"; (CHIPS=$c setsid bash -c 'one "$@"' _ "$n" "$m" "$sec" "$@" > /dev/null 2>&1 &); names+=("$n"); }
go moe n300 2 moe_test.py 2 56 1 HiFi3;      go hc n300 2 hc_test.py ours 56 1;          go gdn wh 1 gdn_test.py 4 56;          go gdn23 wh 1 gdn_test.py 23 56;       go qsa wh 1 qsa_test.py 23 24576 512 64
go pick n300 2 pick_test.py 23;              go route wh 1 route_test.py 23;             go attn n300 2 attn_test.py 50 3501;   go attnw n300 2 attnw_test.py 23 3501
go gdns n300 2 gdns_test.py;                 go moes n300 2 moes_test.py 1;              go outs n300 2 outs_test.py 1;         go hcs1 n300 2 hcs_test.py 1
go hcs2 n300 2 hcs_test.py 2;                go hcx n300 2 hcs_test.py 23;               go moes2 n300 2 moes_test.py 2;        go outs2 n300 2 outs_test.py 2
go gdn2 n300 2 gdn2_test.py 4;               go attn2 n300 2 attn2_test.py 2051 38 d100; go ple wh 1 ple_test.py;               go head n300 2 head_test.py 2 200
WIDE=1 go moew n300 2 moe_test.py 2 56 23 HiFi3 random;  go ahead wh 1 ahead_test.py;                 go convs1 wh 1 convs_test.py 1 40;          go convs2 wh 1 convs_test.py 2 40
go layer0 n300 2 layer_test.py ours 0 1 chained; go layer1 n300 2 layer_test.py ours 1 1 chained; go layer3 n300 2 layer_test.py ours 3 1 chained
bad=0; for ((i = 0; i < sec + 15; i++)); do n=0; for j in "${names[@]}"; do [ -e log/$j.done ] && n=$((n + 1)); done; [ $n = ${#names[@]} ] && break; sleep 1; done
for j in "${names[@]}"; do grep -q "Timeout waiting for Ethernet core" log/$j.log && { set -- ${chips[$j]}; e=(CHIPS=$1); [ $2 = 0 ] || e+=(WIDE=$2); env "${e[@]}" sim/run.sh ${args[$j]}; echo "(second try)" > log/$j.again; }; done
for j in "${names[@]}"; do x=$(tail -1 log/$j.log); f=$(grep -cE "^FAIL|FAILED| failed" log/$j.log); [ "$x" = "exit 0" ] && [ "$f" = 0 ] && r=ok || { r=FAILED; bad=$((bad + 1)); }
  printf "%-10s %-7s %-9s %s\n" "$j" "$r" "$x" "$(cat log/$j.again 2>/dev/null) $(grep -vE "^exit|^ *$" log/$j.log | tail -1 | cut -c1-170)"; done
[ $bad = 0 ] && echo "ALL PASSED (${#names[@]} checks, $i s)" || { echo "$bad of ${#names[@]} FAILED"; exit 1; }
