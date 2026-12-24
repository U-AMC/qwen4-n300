"""Every operation of an attention layer (sparse, one or few rows) and of a recurrent layer traced alone on the card, to see where their time goes.
Real weights of the first 4 layers. usage: part_prof.py ROWS   (env CTX, Q4_...)"""
import sys, os, time, torch, ttnn
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "port")); os.environ.setdefault("Q4_WEIGHTS", os.path.expanduser("~/llm-serve/ext/lottolabs/hf"))
from tt_qwen4.fast import Qwen4Fast, RM, TILE
from tt_qwen4.mesh import open_n300
from tt_qwen4.source_n300 import ServerSource
T = int(sys.argv[1]); torch.set_num_threads(16); torch.set_grad_enabled(False); torch.manual_seed(0); t0 = time.time(); dev = open_n300(2, trace_region_size=200 << 20)
def traced(fn, reps=8, runs=5):
    fn(); fn(); ttnn.synchronize_device(dev); tid = ttnn.begin_trace_capture(dev, cq_id=0)
    for _ in range(reps): fn()
    ttnn.end_trace_capture(dev, tid, cq_id=0); ts = []
    for _ in range(runs): t = time.perf_counter(); ttnn.execute_trace(dev, tid, cq_id=0, blocking=True); ts.append((time.perf_counter() - t) / reps * 1e6)
    ttnn.release_trace(dev, tid); return sorted(ts)[runs // 2]
def record(name, fn):
    """runs fn once with every ttnn operation and every fused program of the port replaced by a recorder, then times each recorded call alone"""
    calls, saved, depth = [], [], [0]
    def wrap(f, nm):
        def g(*a, **k):
            if depth[0]: return f(*a, **k)
            depth[0] += 1
            try: o = f(*a, **k)
            finally: depth[0] -= 1
            calls.append((nm, f, a, k)); return o
        return g
    for n in ("matmul", "to_layout", "slice", "reshape", "typecast", "multiply", "add", "subtract", "rms_norm", "sigmoid", "softmax", "permute", "repeat_interleave", "all_gather", "copy", "generic_op", "to_memory_config"):
        saved.append((n, getattr(ttnn, n))); setattr(ttnn, n, wrap(getattr(ttnn, n), n))
    tr = ttnn.transformer.paged_scaled_dot_product_attention_decode; ttnn.transformer.paged_scaled_dot_product_attention_decode = wrap(tr, "attention, dense")
    try: fn()
    finally:
        [setattr(ttnn, n, f) for n, f in saved]; ttnn.transformer.paged_scaled_dot_product_attention_decode = tr
    whole, tot = traced(fn), 0.0; print(f"TIME {name}: {whole:.0f} us in {len(calls)} operations", flush=True)
    for i, (nm, f, a, k) in enumerate(calls):
        sh = " ".join(str(tuple(t.shape)) for t in (a[0] if nm == "generic_op" else a) if isinstance(t, ttnn.Tensor))[:110]; us = traced(lambda: f(*a, **k), runs=3); tot += us; print(f"PART {name} {i:2d} {nm:18s} {us:7.1f} us  {sh}", flush=True)
    print(f"SUM {name}: {tot:.0f} us", flush=True)
try:
    m = Qwen4Fast(dev, ServerSource(), T=T, max_ctx=int(os.environ.get("CTX", 16384)), n_layers=4, verbose=False); w, c = m.w, m.cfg; print(f"[{time.time() - t0:.0f}s] loaded", flush=True); m.verify([198] * T); m.commit(T)
    x1 = torch.zeros(1, 1, 32, 2048); x1[0, 0, :T] = torch.randn(T, 2048); x = ttnn.from_torch(x1, dtype=ttnn.float32, layout=TILE, device=dev, memory_config=ttnn.L1_MEMORY_CONFIG, mesh_mapper=ttnn.ReplicateTensorToMesh(dev))
    record("recurrent layer", lambda: m.gdn_t(0, x)); m.pos = min(m.S, 3000) - T; m._inputs([198] * T); m.sparse = True; rope = m._rope_set(m.ropes)
    ttnn.copy(ttnn.from_torch(torch.randn(1, 1, m.nb, 128), dtype=m.bk[3].dtype, layout=TILE, device=dev, mesh_mapper=ttnn.ReplicateTensorToMesh(dev)), m.bk[3]); record("attention layer, sparse", lambda: m.attn_t(3, x, rope)); record("rope tables", lambda: m._rope_set(m.ropes))
    if m.hs: ttnn.copy(ttnn.from_torch(torch.cat([x1] * 4, 1), dtype=ttnn.float32, layout=TILE, device=dev, mesh_mapper=ttnn.ReplicateTensorToMesh(dev)), m.hs.R); y = m.gdn_t(0, x); h = w["layers.0.hcm"]; r = w["layers.0.mlp.router"] if m.ms else None; record("fused step before the experts", lambda: m.hs(h["dnw"], h["up"], h["wfull"], y, router=r)); record("experts and gather", lambda: m.moe_t(0, x, plain=False))
    record("commit of a recurrent layer", lambda: (m.kcommit(m.Sg[0], *m.keep[0][1:]), m.khist(m.keep[0][0], m.hist3[0], m.csel))); record("n-gram block", lambda: m.ple_t(ttnn.to_memory_config(m.hs.R, ttnn.DRAM_MEMORY_CONFIG), x))
finally: ttnn.close_mesh_device(dev); ttnn.set_fabric_config(ttnn.FabricConfig.DISABLED)
print("done", flush=True)
