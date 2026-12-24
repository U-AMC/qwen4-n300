"""The prompt reader's predictions against reading one token at a time: the new programs and the old ones (Q4_MOEW=0 Q4_ATTNW=0 Q4_HCX=0). Real weights and text.
usage: card_readers.py CTX TOKENS FILE...   compares the positions from 2,047 on, where every token chooses its keys"""
import sys, os, time, torch, ttnn
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "port")); os.environ.setdefault("Q4_WEIGHTS", os.path.expanduser("~/llm-serve/ext/lottolabs/hf"))
from tt_qwen4.fast import Qwen4Fast
from tt_qwen4.mesh import open_n300
from tt_qwen4.source_n300 import ServerSource
from tt_qwen4.tok import tokenizer
ctx, n, P = int(sys.argv[1]), int(sys.argv[2]), 23; torch.set_num_threads(16); torch.set_grad_enabled(False); t0 = time.time(); n = n // P * P; at = 89 * P
ids = tokenizer().encode("\n\n".join(open(f).read() for f in sys.argv[3:]))[:n]; assert len(ids) == n, len(ids)
def log(*a): print(f"[{time.time() - t0:5.1f}s]", *a, flush=True)
dev = open_n300(2, trace_region_size=60 << 20)
try:
    m = Qwen4Fast(dev, ServerSource(), T=1, max_ctx=ctx, verbose=False); new = m.sibling(P); os.environ.update(Q4_MOEW="0", Q4_ATTNW="0", Q4_HCX="0"); old = m.sibling(P); assert new.hx is not None and old.hx is None and new.aw is not None and new.moe_k.w is not None and old.aw is None and old.moe_k.w is None
    for x in (m, new, old): x.warm()
    for x in (m, new, old): x.capture(warm=False)
    log("ready")
    def read(x):
        x.reset(); out = []; T = x.T; t = time.perf_counter()
        for i in range(0, n, T): r = x.verify(ids[i: i + T], logits=i >= at, head=i >= at or T == 1); x.commit(T); out += [r[1][:T].clone()] if i >= at else []
        log(f"{T} at a time: {(time.perf_counter() - t) / n * 1e3:.2f} ms a token, logits of {n - at} positions included"); return torch.log_softmax(torch.cat(out).double(), -1)
    L = {"one at a time": read(m), "new": read(new), "old": read(old)}; true = torch.tensor(ids[at + 1:])
    for k, v in L.items(): print(f"NLL {k:14s} mean surprise at the real next token {-float(v[torch.arange(n - at - 1), true].mean()):.4f}", flush=True)
    for a, b in (("new", "one at a time"), ("old", "one at a time"), ("new", "old")):
        kl = (L[b].exp() * (L[b] - L[a])).sum(-1); print(f"KL {a} against {b}: mean {float(kl.mean()):.2e}, median {float(kl.median()):.1e}, largest {float(kl.max()):.1e}; same first choice {int((L[a].argmax(-1) == L[b].argmax(-1)).sum())} of {n - at}", flush=True)
finally: ttnn.close_mesh_device(dev); ttnn.set_fabric_config(ttnn.FabricConfig.DISABLED)
print("done", flush=True)
