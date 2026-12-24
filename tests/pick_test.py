"""serve_n300.pick: the same token from the likeliest 64 as from all logits, for the same seed. no card"""
import sys, os, torch
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "port")); from tt_qwen4.serve_n300 import pick
g = torch.Generator().manual_seed(1); bad = 0; n = 0
for k in range(300):
    lg = torch.randn(248320, generator=g) * 3; v, i = lg.topk(64); top = (v.numpy(), i.numpy())
    for temp, tk, tp in ((1.0, 20, .95), (.6, 32, 1.0), (1.5, 1, .9), (1.0, 5, .5)):
        a, b = (pick(x, temp, tk, tp, torch.Generator().manual_seed(k)) for x in (lg, top)); bad += a != b; n += 1
print("PASS" if not bad else "FAIL", f"{n - bad} of {n} choices the same"); sys.exit(bad > 0)
