"""Where the time of a round (pass, commit, draft) goes. usage: round_time.py CTX DUMP.pt [cprofile]   env TRACE_MB"""
import sys, os, time, collections, torch, ttnn
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "port")); torch.set_grad_enabled(False); torch.set_num_threads(16)
from tt_qwen4.serve_n300 import Card, pick
from tt_qwen4 import fast; from tt_qwen4.fast import Residual, MTP_LAYER, RM, DRAM
ctx, data = int(sys.argv[1]), torch.load(sys.argv[2], weights_only=False); card = Card(ctx, 23, int(os.environ.get("TRACE_MB", 90)), True); m, d = card.m, card.dev; print("ready", flush=True); w = m.w
def traced(name, fn, reps=10):
    fn(); ttnn.synchronize_device(d); tid = ttnn.begin_trace_capture(d, cq_id=0); [fn() for _ in range(reps)]; ttnn.end_trace_capture(d, tid, cq_id=0); ts = []
    for _ in range(7): t = time.perf_counter(); ttnn.execute_trace(d, tid, cq_id=0, blocking=True); ts.append((time.perf_counter() - t) / reps * 1e3)
    ttnn.release_trace(d, tid); print(f"PART {name:44s} {sorted(ts)[3]:.3f} ms", flush=True)
try:
    q = data[0]; ids, s = q["ids"], q["start"]
    while card.pos < s: card.read(ids[card.pos: min(s, card.pos + 23)], None)
    # the loop as it is, with a clock around the host's steps
    C = collections.OrderedDict(); depth = [0]
    def clock(o, name, label=None):
        f = getattr(o, name)
        def g(*a, **k):
            t = time.perf_counter(); r = f(*a, **k); l = label or name; C[l] = C.get(l, 0) + time.perf_counter() - t; return r
        setattr(o, name, g)
    clock(m, "_rows"); clock(m.src, "rows", " embedding rows"); clock(m.host, "ngram_embed", " n-gram rows"); clock(m, "_write", "_write (all)"); clock(m, "_rope_rows"); clock(m, "_run", "_run (start traces)"); clock(fast, "per_chip_host", "wait for and read ids"); clock(m, "_inputs"); clock(m, "verify"); clock(m, "commit"); clock(m, "draft"); clock(m, "_inputs_pos"); clock(fast, "best_rows", "wait for and read tokens")
    for want, temp in (("id", 0), ("top", 1.0)):
        x, n, k = ids[s], 0, 0; C.clear(); rng = torch.Generator().manual_seed(1); t = time.perf_counter()
        while k < 100: o = card.answer(x, want, (lambda r: r) if want == "id" else (lambda r: pick(r, 1.0, 20, .95, rng)), lambda v: True); x = o[-1]; n += len(o); k += 1
        t = time.perf_counter() - t; print(f"LOOP {want}: {t / k * 1e3:.2f} ms a round, {n / k:.2f} tokens a round, {n / t:.1f} tokens/s | ms a round: " + ", ".join(f"{a} {v / k * 1e3:.2f}" for a, v in C.items()), flush=True)
    R4 = lambda: ttnn.to_memory_config(m.hs.R, DRAM); r4 = R4(); sel = m.c_draft[2]
    traced("draft: residual to DRAM", R4); y = m._mmf(sel, r4); traced("draft: choice of rows", lambda: m._mmf(sel, r4)); nr = m._norm(y, w["mtp.pre_h"]); traced("draft: norm of the residual", lambda: m._norm(y, w["mtp.pre_h"])); xh = m._mm(nr, w["mtp.fc_h"]); traced("draft: fc_hidden", lambda: m._mm(nr, w["mtp.fc_h"]))
    E = lambda: m._mm(m._norm(m._pad32(m.emb_m), w["mtp.pre_e"]), w["mtp.fc_e"]); e = E(); traced("draft: embedding part", E); S = lambda: ttnn.where(m._row0_4, ttnn.add(xh, ttnn.repeat(e, ttnn.Shape([1, 4, 1, 1]))), m._zero_4); z = S(); traced("draft: sum", S); traced("draft: into L1", lambda: Residual(m, z)); p = "layers.40."
    h = m.hs(w["mtp.mixer"]["dnw"], w["mtp.mixer"]["up"], w["mtp.mixer"]["wfull"]); M = lambda: m._mm(h, w["lm_head"]); lg = M(); traced("head: matmul", M); U = lambda: ttnn.slice(ttnn.to_layout(lg, RM), [0, 0, 0, 0], [1, 1, 2, lg.shape[-1]]); rm = U(); traced("head: to rows", U); am = ttnn.argmax(rm, dim=-1); traced("head: argmax", lambda: ttnn.argmax(rm, dim=-1)); traced("head: value at the argmax", lambda: fast.pick(rm, am))
    traced("whole draft", lambda: m.seg_draft(2), 3); traced("ple", lambda: m.ple_t(r4, y[:, :1] if False else ttnn.slice(m._pad32(m.inp), [0, 0, 0, 2048], [1, 1, 32, 4096])))
    t = time.perf_counter(); [fast.per_chip_host(rm, 2) for _ in range(10)]; print(f"PART logits of 2 rows to the host {(time.perf_counter() - t) * 100:.2f} ms"); l = torch.randn(248320); rng = torch.Generator(); t = time.perf_counter(); [pick(l, 1.0, 20, .95, rng) for _ in range(20)]; print(f"PART choosing a token from logits on the host {(time.perf_counter() - t) * 50:.2f} ms", flush=True)
finally: card.close()
print("done", flush=True)
