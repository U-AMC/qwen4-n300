#!/bin/bash
# card_job.sh NAME test args...   run a test on the n300 detached, holding the card lock; output in log/NAME.log (ends with "exit N").
# No time limit on purpose: stopping a job while the chip-to-chip link is on wedges an Ethernet core and the card needs a reset.
cd "$(dirname "$0")/.."; n=$1; shift; mkdir -p log; rm -f log/$n.log; export TT_LOGGER_LEVEL=error TT_METAL_CACHE=$HOME/llm-serve/cache/q4n300
nohup setsid bash -c 'source ~/llm-serve/env.sh; export TT_METAL_CACHE=$HOME/llm-serve/cache/q4n300; flock ~/ttxla/run/device.lock ${PYBIN:-python} "$@"; echo "exit $?"' _ "$@" > log/$n.log 2>&1 < /dev/null &
