"""The prompt reader working ahead of the card, against waiting for every pass: same bits, and the time. Also where the host's time goes.
usage: read_test.py CTX TOKENS FILE...   (the text: the files one after the other)"""
import sys, os, time, torch, ttnn
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "port")); os.environ.setdefault("Q4_WEIGHTS", os.path.expanduser("~/llm-serve/ext/lottolabs/hf"))
from tt_qwen4.fast import Qwen4Fast
from tt_qwen4.mesh import open_n300
from tt_qwen4.source_n300 import ServerSource
from tt_qwen4.tok import tokenizer
from tt_qwen4 import state_n300 as st
ctx, n = int(sys.argv[1]), int(sys.argv[2]); P = 23; torch.set_num_threads(16); torch.set_grad_enabled(False); t0 = time.time(); bad = 0
ids = tokenizer().encode("\n\n".join(open(f).read() for f in sys.argv[3:]))[:n]; assert len(ids) == n, len(ids)
def ck(ok, s): global bad; bad += not ok; print("PASS" if ok else "FAIL", s, flush=True)
dev = open_n300(2, trace_region_size=int(os.environ.get("TRACE_MB", 36)) << 20)
try:
    m = Qwen4Fast(dev, ServerSource(), T=1, max_ctx=ctx, verbose=False); s = m.sibling(P); m.warm(); s.warm(); m.capture(warm=False); s.capture(warm=False); rec = st.rec_tensors(m)
    v = ttnn.get_memory_view(dev, ttnn.BufferType.DRAM); print(f"[{time.time() - t0:.0f}s] ready, {n} tokens, DRAM a chip {v.total_bytes_allocated_per_bank * v.num_banks / 1e9:.2f} of {v.total_bytes_per_bank * v.num_banks / 1e9:.2f} GB", flush=True)
    def read(ahead):
        m.reset(); s.reset(); ttnn.synchronize_device(dev); t = time.perf_counter(); i = 0
        while i < n:
            c = ids[i: i + P]; nv = len(c); last = i + nv == n; r = s.verify(c + [c[-1]] * (P - nv), n_valid=nv, logits=last, head=last or not ahead); s.commit(nv); i += nv
        t = time.perf_counter() - t; state = [ttnn.to_torch(q) for x in rec for q in ttnn.get_device_tensors(x)]; [setattr(m, k, getattr(s, k)) for k in ("pos", "tokens", "ple_state")]
        ans = []; am = int(r[1][nv - 1].argmax())
        for _ in range(8): ans.append(am); am = m.verify([am])[0]; m.commit(1)
        return t, r[1][:nv].clone(), state, ans
    a = read(False); b = read(True); c = read(True); d = read(False)
    for nm, x in (("working ahead", b), ("working ahead, again", c), ("waiting, again", d)):
        ck(torch.equal(x[1], a[1]) and all(torch.equal(p, q) for p, q in zip(x[2], a[2])) and x[3] == a[3], f"{nm}: same logits, recurrent state and next 8 tokens as waiting for every pass")
    for nm, x in (("waiting (first: table rows from disk)", a), ("working ahead", b), ("working ahead", c), ("waiting", d)): print(f"READ {nm:40s} {x[0] / n * 1e3:6.2f} ms a token, {x[0] / n * P * 1e3:6.1f} ms a pass", flush=True)
    parts = {}
    def clock(o, k, nm):
        f = getattr(o, k)
        def g(*z, **q): t = time.perf_counter(); r = f(*z, **q); parts.setdefault(nm, []).append(time.perf_counter() - t); return r
        setattr(o, k, g)
    ttnn.synchronize_device(dev); clock(s.src, "rows", "embedding rows"); clock(s.host, "ngram_ids", "n-gram numbers"); clock(s.host, "ngram_embed", "n-gram rows"); clock(s, "_write", "writes"); clock(s, "_rope_rows", "rope rows"); clock(s, "_inputs", "ALL")
    for i in range(20): s.pos = i * P; s._inputs(ids[i * P: i * P + P]); ttnn.synchronize_device(dev)
    for k, x in parts.items(): print(f"HOST {k:18s} {sum(x) / 20 * 1e3:6.2f} ms a pass", flush=True)
finally: ttnn.close_mesh_device(dev); ttnn.set_fabric_config(ttnn.FabricConfig.DISABLED)
print("RESULT", "all passed" if not bad else f"{bad} failed", flush=True); print("done", flush=True); sys.exit(bad)
