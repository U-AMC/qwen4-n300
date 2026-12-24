#!/bin/bash
# on_hang.sh   run by the library when the card makes no progress (TT_METAL_DISPATCH_TIMEOUT_COMMAND_TO_EXECUTE): which programs and kernels are stuck. The worker cores
# first: after one Ethernet core does not answer, the inspector gives up on the chip. Needs ~/llm-serve/triage_env. Output: ~/llm-serve/logs/hang_DATE/
cd ~/llm-serve; T=$PWD/env/lib/python3.12/site-packages/triage; H=logs/hang_$(date +%m%d_%H%M%S); mkdir -p $H; export TT_METAL_HOME=$PWD/tt-metal TT_METAL_LOGS_PATH=$PWD/logs/tt; unset PYTHONPATH
for s in "dump_running_operations --full-cores" "dump_callstacks" "dump_semaphores" "check_noc_status" "check_cb_inactive"; do set -- $s
  timeout 60 triage_env/bin/python $T/triage.py --run=$1 $2 --inspector-log-path=$TT_METAL_LOGS_PATH/generated/inspector --disable-progress --disable-colors > $H/$1.txt 2>&1; done
echo "$(date +%T) wrote $H" >> logs/hangs.log
