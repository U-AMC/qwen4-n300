"""New prompt reader against the old one (Q4_MOEW=0 Q4_ATTNW=0 Q4_HCX=0) on many positions: surprise at the real next token, compared position by position.
usage: card_pair.py CTX TOKENS FILE...   counts the positions from 2,047 on, where every token chooses its keys"""
import sys, os, time, torch, ttnn
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "port")); os.environ.setdefault("Q4_WEIGHTS", os.path.expanduser("~/llm-serve/ext/lottolabs/hf"))
from tt_qwen4.fast import Qwen4Fast
from tt_qwen4.mesh import open_n300
from tt_qwen4.source_n300 import ServerSource
from tt_qwen4.tok import tokenizer
ctx, n, P = int(sys.argv[1]), int(sys.argv[2]), 23; torch.set_num_threads(16); torch.set_grad_enabled(False); n = n // P * P; at = 89 * P
ids = tokenizer().encode("\n\n".join(open(f).read() for f in sys.argv[3:]))[:n + 1]; assert len(ids) == n + 1, len(ids)
dev = open_n300(2, trace_region_size=60 << 20)
try:
    m = Qwen4Fast(dev, ServerSource(), T=1, max_ctx=ctx, verbose=False); new = m.sibling(P); os.environ.update(Q4_MOEW="0", Q4_ATTNW="0", Q4_HCX="0"); old = m.sibling(P); assert new.hx is not None and old.hx is None and new.aw is not None and old.aw is None
    for x in (new, old): x.warm()
    for x in (new, old): x.capture(warm=False)
    def read(x, name):
        x.reset(); s, a = [], []; t = time.perf_counter()
        for i in range(0, n, P):
            r = x.verify(ids[i: i + P], logits=i >= at, head=i >= at); x.commit(P)
            if i >= at: l = torch.log_softmax(r[1][:P].float(), -1); s.append(-l[torch.arange(P), torch.tensor(ids[i + 1: i + P + 1])]); a.append(l.argmax(-1))
        print(f"READ {name}: {(time.perf_counter() - t) / n * 1e3:.2f} ms a token, logits included", flush=True); return torch.cat(s).double(), torch.cat(a)
    (s1, a1), (s0, a0) = read(new, "new"), read(old, "old"); d = s1 - s0; k = len(d)
    print(f"NLL new {float(s1.mean()):.4f}, old {float(s0.mean()):.4f}; difference {float(d.mean()):+.4f} +- {float(d.std() / k ** 0.5):.4f} (standard error) over {k} positions; same first choice {float((a1 == a0).double().mean()) * 100:.1f} %", flush=True)
    print("NLL largest differences either way", [round(float(v), 2) for v in d.sort().values[[0, 1, -2, -1]]], flush=True)
finally: ttnn.close_mesh_device(dev); ttnn.set_fabric_config(ttnn.FabricConfig.DISABLED)
print("done", flush=True)
