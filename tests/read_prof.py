"""Where the prompt reader spends its time, on a real text: reads it untraced, then traces the parts of a pass alone with the inputs they really had, then
times whole traced passes. usage: read_prof.py CTX TOKENS [ROWS] FILE...   (the text: the files one after the other)"""
import sys, os, time, torch, ttnn
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "port")); os.environ.setdefault("Q4_WEIGHTS", os.path.expanduser("~/llm-serve/ext/lottolabs/hf"))
from tt_qwen4.fast import Qwen4Fast
from tt_qwen4.mesh import open_n300, cross_chip_sum
from tt_qwen4.source_n300 import ServerSource
from tt_qwen4.tok import tokenizer
ctx, n = int(sys.argv[1]), int(sys.argv[2]); a = sys.argv[3:]; P = int(a.pop(0)) if a[0].isdigit() else 23; torch.set_num_threads(16); torch.set_grad_enabled(False); t0 = time.time()
ids = tokenizer().encode("\n\n".join(open(f).read() for f in a))[:n]; ids = ids[: len(ids) // P * P]; assert len(ids) >= 60 * P, len(ids)
def log(*x): print(f"[{time.time() - t0:5.1f}s]", *x, flush=True)
dev = open_n300(2, trace_region_size=int(os.environ.get("TRACE_MB", 200)) << 20)
def timed(name, fn, n=0, reps=6, runs=5):
    fn(); fn(); ttnn.synchronize_device(dev); tid = ttnn.begin_trace_capture(dev, cq_id=0)
    for _ in range(reps): fn()
    ttnn.end_trace_capture(dev, tid, cq_id=0); ts = []
    for _ in range(runs): t = time.perf_counter(); ttnn.execute_trace(dev, tid, cq_id=0, blocking=True); ts.append((time.perf_counter() - t) / reps * 1e3)
    ttnn.release_trace(dev, tid); ms = sorted(ts)[runs // 2]; print(f"PART {name:60s} {ms:7.3f} ms" + (f" x {n:2d} = {ms * n:6.2f} ms" if n else ""), flush=True); return ms
try:
    m = Qwen4Fast(dev, ServerSource(), T=1, max_ctx=ctx, verbose=False); s = m.sibling(P); c, w = s.cfg, s.w; log("loaded")
    hold, seen, r = {}, {}, s.moe_k.r; route, experts = s.moe_k.route_rows, s.moe_k.experts; KEEP = (2, 13, 26, 38); on = [False]
    def spy(x, gu, dn, ctl, y, gs=None, ds=None):
        L = len(seen) if on[0] else None
        if on[0]:
            seen[L] = [int(ttnn.to_torch(t).reshape(-1)[0]) for t in ttnn.get_device_tensors(r.ctl)]
            if L in KEEP: hold[L] = (ttnn.clone(x), ttnn.clone(r.ctl))
        return experts(x, gu, dn, ctl, y, gs=gs, ds=ds)
    iqs, sc = {}, s.qg_s
    def spy_iq(iq, bk, qc):
        if on[0]: iqs.setdefault('iq', ttnn.clone(iq)); iqs.setdefault('bk', bk)
        return sc(iq, bk, qc)
    s.qg_s = spy_iq; s.moe_k.experts = spy; q = len(ids) // P - 24
    for i in range(q): on[0] = i == q - 1; s.verify(ids[i * P: i * P + P]); s.commit(P)
    on[0] = False; s.qg_s = sc; log(f"{q * P} tokens read untraced")
    print("experts a chip and layer, shared one included:", " ".join(f"{x}+{y}" for x, y in seen.values()), "| mean", sum(map(sum, seen.values())) / 2 / len(seen), flush=True)
    keep = r.ctl; run = r._run
    for L, (x, ctl) in hold.items():
        W = [w[f"layers.{L}.mlp.{k}"] for k in ("gate_up", "down", "gate_up_s8", "down_s8")]; r.ctl = ctl; k = [0]
        def only(which):
            def f(*z): k[0] += 1; return run(*z) if k[0] % 2 == which else None
            return f
        nm = f"experts of layer {L} ({'+'.join(map(str, seen[L]))}): "; full = lambda: r.experts(x, W[0], W[1], W[2], W[3], s.moe_k.part)
        timed(nm + "both programs", full); r._run = only(1); k[0] = 0; timed(nm + "gate + up", full); r._run = only(0); k[0] = 0; timed(nm + "down", full); r._run = run
        if s.moe_k.w is not None:
            new = lambda: s.moe_k.w(x, ctl, W[0], W[1], W[2], W[3], s.moe_k.part); hst = lambda t: [ttnn.to_torch(q).float()[0, 0, :P] for q in ttnn.get_device_tensors(t)]
            timed(nm + "one program", new); full(); A = hst(s.moe_k.part); new(); B = hst(s.moe_k.part); print("SAME", nm, "difference of the two, relative:", *(f"{float((p - q).norm() / p.norm()):.1e}" for p, q in zip(A, B)), flush=True)
    r.ctl = keep; timed("sum of the chips", lambda: cross_chip_sum(s.moe_k.part, s.y_moe), 40)
    x = ttnn.typecast(hold[13][0], ttnn.float32); z = torch.randn(1, 4, 32, 2048); R = ttnn.from_torch(z, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=dev, mesh_mapper=ttnn.ReplicateTensorToMesh(dev)); _, cc = s.hc_read(R, w["layers.2.hca"])
    timed("hyper-connection read", lambda: s.hc_read(R, w["layers.2.hca"]), 80); timed("hyper-connection write", lambda: s.hc_write(R, cc, x, w["layers.2.hca"]), 80)
    if s.hx is not None: h_ = w["layers.2.hca"]; ttnn.copy(R, s.hx.R); timed("hyper-connection write + read, one program", lambda: s.hx(h_["dnw"], h_["up"], h_["wfull"], x), 80)
    timed("recurrent layer", lambda: s.gdn_t(2, x), 30); rope = s._rope_set(s.ropes); sp = s.sparse; print("sparse:", sp, "position", s.pos, flush=True); timed("attention layer as in the last pass", lambda: s.attn_t(3, x, rope), 10)
    if s.aw is not None and sp:
        lists = sc(iqs["iq"], iqs["bk"], s.qcols); g8 = lambda dt: ttnn.from_torch(torch.randn(1, 1, 8 * P, 256), dtype=dt, layout=ttnn.ROW_MAJOR_LAYOUT, device=dev, mesh_mapper=ttnn.ReplicateTensorToMesh(dev)); qr, gt = g8(ttnn.bfloat16), g8(ttnn.float32)
        timed("  of it: scores and short lists (first attention layer)", lambda: sc(iqs["iq"], iqs["bk"], s.qcols), 10); timed("  of it: choice, keys, attention, gate", lambda: s.aw(qr, gt, s.kc[3], s.vc[3], s.qcols, lists), 10); timed("  of it: output projection and sum", lambda: s._out(s.aw.y, w["layers.3.self_attn.o"]), 10)
        c0 = [int(ttnn.to_torch(ttnn.get_device_tensors(lists)[0]).reshape(P, sc.P, -1)[r, :, 0].sum()) for r in (0, P - 1)]; print("entries in the lists of the first and last row:", *c0, flush=True)
    timed("router + choice", lambda: route(ttnn.matmul(x, w["layers.2.mlp.router"], dtype=ttnn.float32, compute_kernel_config=s.ck), None, s.nvalid), 40)
    timed("n-gram block", lambda: s.ple_t(R, x), 1); timed("commit", s.seg_commit, 1)
    def head(): lg = s._mm(x, w["lm_head"]); rm = ttnn.slice(ttnn.to_layout(lg, ttnn.ROW_MAJOR_LAYOUT), [0, 0, 0, 0], [1, 1, P, lg.shape[-1]]); return ttnn.argmax(rm, dim=-1)
    timed("head and choice of the token", head, 1); [ttnn.deallocate(t) for h in hold.values() for t in h]; s.moe_k.experts = experts
    pos, tok, pl = s.pos, list(s.tokens), s.ple_state; m.warm(); s.warm(); m.capture(warm=False); s.capture(warm=False); s.pos, s.tokens, s.ple_state = pos, tok, pl; log("traces captured (the state is zero from here on: only the times count)")
    ts = {k: [] for k in ("inputs", "pass", "readback", "commit", "all")}; inp, go = s._inputs, s._run
    def T_inp(t): a = time.perf_counter(); inp(t); ts["inputs"].append(time.perf_counter() - a)
    def T_run(nm, fn): a = time.perf_counter(); o = go(nm, fn); ttnn.synchronize_device(dev); ts["commit" if nm == "commit" else "pass"].append(time.perf_counter() - a); T_run.end = time.perf_counter(); return o
    s._inputs, s._run = T_inp, T_run
    for i in range(q, q + 12): t = time.perf_counter(); s.verify(ids[i * P: i * P + P]); ts["readback"].append(time.perf_counter() - T_run.end); s.commit(P); ts["all"].append(time.perf_counter() - t)
    for k, v in ts.items(): print(f"PASS_TIME {k:10s} {sorted(v)[len(v) // 2] * 1e3:7.2f} ms", flush=True)
    s._inputs, s._run = inp, go; t = time.perf_counter()
    for i in range(q + 12, q + 24): s.verify(ids[i * P: i * P + P]); s.commit(P)
    ttnn.synchronize_device(dev); print(f"PASS_TIME as served {(time.perf_counter() - t) / 12 * 1e3:.2f} ms a pass, {(time.perf_counter() - t) / 12 / P * 1e3:.2f} ms a token", flush=True)
finally: ttnn.close_mesh_device(dev); ttnn.set_fabric_config(ttnn.FabricConfig.DISABLED)
print("done", flush=True)
