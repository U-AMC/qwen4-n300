"""One position of the reference prompt through every layer, on each route: 1 row observed (plain sums), 1 row as served (packed sums; seen after one layer
at a time), and the wide prompt reader. Error of the layer's output against the host reference, and between the routes. usage: pos_probe.py CTX POSITION [ROWS]"""
import sys, os, time, torch, ttnn
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "port")); os.environ.setdefault("Q4_WEIGHTS", os.path.expanduser("~/llm-serve/ext/lottolabs/hf"))
from tt_qwen4.fast import Qwen4Fast
from tt_qwen4.mesh import open_n300
from tt_qwen4.source_n300 import ServerSource
from tt_qwen4.tok import tokenizer
from tt_qwen4 import state_n300 as st
ctx, at = int(sys.argv[1]), int(sys.argv[2]); P = int(sys.argv[3]) if len(sys.argv) > 3 else 23; torch.set_num_threads(16); torch.set_grad_enabled(False); tk = tokenizer()
A = torch.load(os.path.expanduser("~/llm-serve/q4/cache/acts_ref.pt"), weights_only=False); ids = A["ids"][0].tolist(); N = len(ids); j = at - (N - 32); dev = open_n300(2, trace_region_size=36 << 20)
print("text up to the position:", repr(tk.decode(ids[max(0, at - 30): at + 1])), "| next token of the prompt:", repr(tk.decode(ids[at + 1: at + 2])), flush=True)
rel = lambda a, b: float((a.double() - b.double()).norm() / b.double().norm()); top = lambda g: [(tk.decode([int(i)]), round(float(torch.softmax(g.double(), -1)[i]), 3)) for i in g.topk(3).indices]
try:
    m = Qwen4Fast(dev, ServerSource(), T=1, max_ctx=ctx, verbose=False); sib = m.sibling(P); n = m.cfg.n_layers; route = {k: {} for k in ("observed", "served", "wide")}; lg = {}
    def upto(): m.reset(); [(m.verify([t]), m.commit(1)) for t in ids[:at]]
    upto(); rec = st.rec_tensors(m); s0 = st.save(rec); pl = st.ple(m)
    def back(): st.load(s0, rec); m.pos, m.tokens, m.ple_state, m.uncommitted = at, ids[:at], pl, False
    lg["observed"] = m.verify([ids[at]], logits=True, observe=lambda L, R: route["observed"].__setitem__(L, R[0]))[1][0]; m.commit(1); back()
    lg["served"] = m.verify([ids[at]], logits=True)[1][0]; m.commit(1)
    for L in range(n): back(); m.verify([ids[at]], observe=lambda k, R: route["served"].__setitem__(k, R[0]), at={L}); m.commit(1)
    sib.reset(); c = at // P
    for q in range(c + 1):
        x = ids[q * P: (q + 1) * P]; nv = len(x); f = (lambda L, R: route["wide"].__setitem__(L, R[at - c * P])) if q == c else None
        r = sib.verify(x + [x[-1]] * (P - nv), n_valid=nv, logits=q == c, observe=f); sib.commit(nv)
    lg["wide"] = r[1][at - c * P]
    print("layer | error to the reference: observed, served, wide | served to observed, wide to observed | norm of the reference")
    for L in range(n):
        ref = A[f"L{L}.out"][j].reshape(-1); o, s, w = (route[k][L].reshape(-1) for k in ("observed", "served", "wide")); print(f"LAYER {L:2d} | {rel(o, ref):.3f} {rel(s, ref):.3f} {rel(w, ref):.3f} | {rel(s, o):.3f} {rel(w, o):.3f} | {float(ref.norm()):.1f}", flush=True)
    print("TOP reference", top(A["logits"][j]), *[f"| {k} {top(v)}" for k, v in lg.items()], flush=True)
finally:
    ttnn.close_mesh_device(dev); ttnn.set_fabric_config(ttnn.FabricConfig.DISABLED)
print("done", flush=True)
