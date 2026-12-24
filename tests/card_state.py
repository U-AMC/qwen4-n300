"""The wide prompt reader against the host reference, and saving / restoring the model state. usage: card_state.py CTX ROWS"""
import sys, os, time, torch, ttnn
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "port")); os.environ.setdefault("Q4_WEIGHTS", os.path.expanduser("~/llm-serve/ext/lottolabs/hf"))
from tt_qwen4.fast import Qwen4Fast
from tt_qwen4.mesh import open_n300
from tt_qwen4.source_n300 import ServerSource
from tt_qwen4 import state_n300 as st
ctx, P = map(int, sys.argv[1:3]); torch.set_num_threads(16); torch.set_grad_enabled(False); t0 = time.time()
A = torch.load(os.path.expanduser("~/llm-serve/q4/cache/acts_ref.pt"), weights_only=False); ids = A["ids"][0].tolist(); ref = next(A[k] for k in A if "logits" in k).float(); ref = ref.reshape(-1, ref.shape[-1])[-32:]
dev = open_n300(2, trace_region_size=int(os.environ.get("TRACE_MB", 64)) << 20)
def ck(ok, s): print("PASS" if ok else "FAIL", s, flush=True)
def med(f, n=5):
    ts = []
    for _ in range(n): t = time.perf_counter(); r = f(); ttnn.synchronize_device(dev); ts.append(time.perf_counter() - t)
    return sorted(ts)[n // 2] * 1e3, r
def sync(a, b): b.__dict__.update({k: a.__dict__[k] for k in ("pos", "tokens", "ple_state")})
def read(mm, x, start=0):
    if not start: m.reset()
    sync(m, mm); out = []; i = start
    while i < len(x):
        c = x[i: i + mm.T]; nv = len(c); r = mm.verify(c + [c[-1]] * (mm.T - nv), n_valid=nv, logits=True)[1]; out.append(r[:nv].clone()); mm.commit(nv); i += nv
    sync(mm, m); return torch.cat(out)
try:
    m = Qwen4Fast(dev, ServerSource(), T=1, max_ctx=ctx, verbose=False); sib = m.sibling(P); m.warm(); sib.warm(); m.capture(warm=False); sib.capture(warm=False)
    v = ttnn.get_memory_view(dev, ttnn.BufferType.DRAM); print(f"[{time.time() - t0:.0f}s] ready, DRAM a chip {v.total_bytes_allocated_per_bank * v.num_banks / 1e9:.2f} of {v.total_bytes_per_bank * v.num_banks / 1e9:.2f} GB", flush=True)
    got = {}
    for name, mm in (("1 row", m), (f"{P} rows", sib)):
        g = got[name] = read(mm, ids)[-32:]; lp = torch.log_softmax(ref, -1); q = torch.log_softmax(g, -1)
        kl = (lp.exp() * (lp - q)).sum(-1); print(f"CHECK {name:8s} vs reference: same next token {int((g.argmax(-1) == ref.argmax(-1)).sum())}/32, logits rel err {float((g - ref).norm() / ref.norm()):.3f}, KL mean {float(kl.mean()):.4f} max {float(kl.max()):.3f}", flush=True)
    rec, kv = st.rec_tensors(m), st.kv_tensors(m); mb = lambda ts: sum(t.volume() * (4 if t.dtype == ttnn.float32 else 2) for t in ts) / 1e6
    x = (ids * 5)[:P * 16 + 7]; cut = P * 9; read(sib, x[:cut]); a, r = med(lambda: st.save(rec)); pl = st.ple(m); full = read(sib, x, cut)
    print(f"TIME recurrent state {mb(rec):.0f} MB a chip: save {a:.0f} ms", flush=True)
    b, k = med(lambda: st.save(kv), 3); print(f"TIME attention caches {mb(kv):.0f} MB a chip: save {b:.0f} ms", flush=True)
    a, _ = med(lambda: st.load(r, rec)); m.pos, m.tokens, m.ple_state = cut, x[:cut], pl; ck(torch.equal(read(sib, x, cut), full), f"rewound {len(x) - cut} tokens (recurrent state only): identical logits; load {a:.0f} ms")
    read(sib, ids[::-1] * 5); st.load(r, rec); b, _ = med(lambda: st.load(k, kv), 3); m.pos, m.tokens, m.ple_state = cut, x[:cut], pl
    ck(torch.equal(read(sib, x, cut), full), f"back after another conversation (all state): identical logits; load {b:.0f} ms")
    st.load(r, rec); m.pos, m.tokens, m.ple_state = cut, x[:cut], pl; read(sib, [t + 1 for t in x[:cut]]); st.load(r, rec); m.pos, m.tokens, m.ple_state = cut, x[:cut], pl
    print("control, attention caches of another text: identical", torch.equal(read(sib, x, cut), full), "(must be False)", flush=True)
    st.load(k, kv); outs = []                                          # answers: one row a pass, which moves the recurrent state on inside the pass
    for _ in range(3): st.load(r, rec); m.pos, m.tokens, m.ple_state = cut, x[:cut], pl; outs.append(read(m, x[:cut + 40], cut))
    ck(all(torch.equal(o, outs[0]) for o in outs[1:]), "rewound and answered with 1 row a pass, 3 times: identical logits"); d = float((outs[0] - full[:40]).norm() / full[:40].norm())
    print(f"CHECK 1 row against {P} rows after the rewind: logits rel err {d:.3f}, same next token {int((outs[0].argmax(-1) == full[:40].argmax(-1)).sum())}/40", flush=True)
    t = time.perf_counter(); [sib.verify(x[:P]) for _ in range(6)]; print(f"TIME one {P}-row pass {(time.perf_counter() - t) / 6 * 1e3:.0f} ms", flush=True)
finally:
    ttnn.close_mesh_device(dev); ttnn.set_fabric_config(ttnn.FabricConfig.DISABLED)
print("done", flush=True)
