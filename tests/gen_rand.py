"""Cache one layer's random experts as quantized tiles. usage: gen_rand.py LAYER"""
import sys, os, json, time, torch, ttnn
Q = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."); sys.path.insert(0, os.path.join(Q, "port"))
from tt_qwen4.weights import RandomSource
torch.set_num_threads(4); L = int(sys.argv[1]); D = os.path.join(Q, "cache/rand"); os.makedirs(D, exist_ok=True); t0 = time.time()
s = RandomSource(json.load(open(os.path.join(Q, "ref/config/config.json")))["text_config"], L + 1)
for k in ("gate_up", "down"):
    for g in (range(17) if len(sys.argv) < 3 else range(*map(int, sys.argv[2:4]))):
        f = f"{D}/L{L}_{k}_{g}.tensorbin"
        if not os.path.exists(f): ttnn.dump_tensor(f + ".tmp.tensorbin", s.expert_group(L, k, g)); os.rename(f + ".tmp.tensorbin", f)
print("layer", L, sys.argv[2:], f"{time.time() - t0:.0f} s", flush=True); os._exit(0)
