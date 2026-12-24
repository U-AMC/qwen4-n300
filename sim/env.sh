# source sim/env.sh wh|n300|bh [ttsim version] : runs ttnn on Tenstorrent's ttsim simulator, no card needed. wh = one Wormhole chip, n300 = two, bh = Blackhole.
# Q4SIM = folder with the heavy parts: venv/ (ttnn 0.84.0), sim/VERSION/*.so, cache/ (docs/TESTING.md)
Q4SIM=${Q4SIM:-$HOME/llm-serve/q4sim}
case "${1:-wh}" in wh) L=libttsim_wh.so;; bh) L=libttsim_bh.so;; n300) L=libttsim_wh_x2.so;; *) echo "mode?"; return 2;; esac
export TT_METAL_SIMULATOR="$Q4SIM/sim/${2:-v1.19.0}/$L"
export TT_METAL_SLOW_DISPATCH_MODE=1 TT_METAL_DISABLE_SFPLOADMACRO=1
export TT_METAL_CACHE="${TT_METAL_CACHE:-$Q4SIM/cache/$1}" TT_METAL_LOGS_PATH="$Q4SIM/logs/$1" TT_LOGGER_LEVEL="${TT_LOGGER_LEVEL:-error}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-16}"
mkdir -p "$TT_METAL_CACHE" "$TT_METAL_LOGS_PATH"
PY="$Q4SIM/venv/bin/python"
