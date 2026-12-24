"""Where a pass spends its time: every stage traced alone, real weights of the first 4 layers, and candidate replacements for the slow ones.
usage: card_prof.py T [stages,mm,head,sum]   (T = rows a pass, 1 or 23)"""
import sys, os, time, math, torch, ttnn
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "port")); os.environ.setdefault("Q4_WEIGHTS", os.path.expanduser("~/llm-serve/ext/lottolabs/hf"))
from tt_qwen4.fast import Qwen4Fast, RM, TILE
from tt_qwen4.mesh import open_n300, per_chip, cross_chip_sum, worker_grid
from tt_qwen4.source_n300 import ServerSource
T = int(sys.argv[1]); what = (sys.argv[2] if len(sys.argv) > 2 else "stages,mm,head,sum").split(","); torch.set_num_threads(16); torch.set_grad_enabled(False); torch.manual_seed(0); t0 = time.time()
dev = open_n300(2, trace_region_size=200 << 20); DR, L1 = ttnn.DRAM_MEMORY_CONFIG, ttnn.L1_MEMORY_CONFIG; total = 0.0; res = {}
def timed(name, fn, n=0, reps=8, runs=5):
    """n: how often a pass runs it"""
    global total
    try:
        fn(); fn(); ttnn.synchronize_device(dev); tid = ttnn.begin_trace_capture(dev, cq_id=0)
        for _ in range(reps): o = fn()
        ttnn.end_trace_capture(dev, tid, cq_id=0); ts = []
        for _ in range(runs): t = time.perf_counter(); ttnn.execute_trace(dev, tid, cq_id=0, blocking=True); ts.append((time.perf_counter() - t) / reps * 1e3)
        ttnn.release_trace(dev, tid); ms = sorted(ts)[runs // 2]; res[name] = ms; total += ms * n
        print(f"TIME {name:58s} {ms:7.3f} ms" + (f" x {n:2d} = {ms * n:6.2f} ms" if n else ""), flush=True); return o
    except Exception as e: print(f"ERROR {name}: {' | '.join(str(e).splitlines()[:3])[:420]}", flush=True)
try:
    m = Qwen4Fast(dev, ServerSource(), T=T, max_ctx=int(os.environ.get("CTX", 16384)), n_layers=4, verbose=False); w, c, ck = m.w, m.cfg, m.ck; print(f"[{time.time() - t0:.0f}s] loaded", flush=True)
    up = lambda t, dt=ttnn.float32, mc=DR: ttnn.from_torch(t.contiguous(), dtype=dt, layout=TILE, device=dev, memory_config=mc, mesh_mapper=ttnn.ReplicateTensorToMesh(dev))
    m.verify([198] * T); m.commit(T); x1 = torch.zeros(1, 1, 32, 2048); x1[0, 0, :T] = torch.randn(T, 2048); x = up(x1); xb = up(x1, ttnn.bfloat16); R = up(torch.cat([x1] * 4, 1)); g, a = "layers.0.linear_attn.", "layers.3.self_attn."
    if "stages" in what:
        rope = timed("rope tables", lambda: m._rope_set(m.ropes), 1)
        old = 0 if m.hs else 80; _, cc = timed("hyper-connection read (attention / MoE)", lambda: m.hc_read(R, w["layers.0.hca"]), old)
        if m.hs:
            h = w["layers.0.hca"]; ttnn.copy(R, m.hs.R); f = lambda d: m.hs(d, h["up"], h["wfull"], x); timed("hyper-connection write + read, fused", lambda: f(h["dnw"]), 80); d8 = ttnn.typecast(h["dnw"], ttnn.bfloat8_b); timed("  the same with BFP8 down weights", lambda: f(d8)); timed("  the read alone", lambda: m.hs(h["dnw"], h["up"], h["wfull"]))
        timed("hyper-connection read (final)", lambda: m.hc_read(R, w["mixer"]), 1); timed("hyper-connection write", lambda: m.hc_write(R, cc, x, w["layers.0.hca"]), old)
        pin = timed("recurrent: in matmul", lambda: m._mm(x, w[g + "in"]), 30)
        timed("recurrent: conv", lambda: m.kconv(pin, m.hist3[0], [w[g + f"conv{t}"] for t in range(4)], m.kg_conv, m.kg_E[0]), 30)
        timed("recurrent: core", lambda: m.kg(m.kg_conv, m.Sg[0], pin, w[g + "norm"], m.kg_y, m.kg_kn[0], m.kg_U[0], pin, w[g + "dt"], w[g + "neg_a"], m.kg_g[0], z_off=m.QKV // 32, ab_off=(m.QKV + m.NV * c.lin_dv) // 32), 30)
        timed("recurrent: out matmul + cross-chip sum", lambda: m._out(m.kg_y, w[g + "out"]), 30)
        before = total; timed("attention layer, dense", lambda: m.attn_t(3, x, rope, sparse=False), 10); total = before
        S = m.S; m.pos = S - T; m._inputs([198] * T); m.sparse = True; rope = m._rope_set(m.ropes); timed("rope tables + key mask", lambda: m._rope_set(m.ropes), 1); ttnn.copy(up(torch.randn(1, 1, m.nb, 128)), m.bk[3]) if m.bk[3].dtype == ttnn.float32 else ttnn.copy(up(torch.randn(1, 1, m.nb, 128), ttnn.bfloat16), m.bk[3]); timed(f"attention layer, sparse ({S})", lambda: m.attn_t(3, x, rope, sparse=True), 10); timed("  of it: in matmul", lambda: m._mm(x, w[a + "in"])); timed("  of it: out matmul + sum", lambda: m._out(m.kg_y, w[a + "o"]))
        rmz = lambda *sh, d=ttnn.bfloat16: ttnn.from_torch(torch.randn(*sh), dtype=d, layout=RM, device=dev, memory_config=DR); ikr = rmz(1, T, 1, c.idx_dim); timed("  of it: block keys", lambda: m._block_keys(3, ikr, rope[-2]))
        z = torch.randn(1, 1, m.nb, 128); ttnn.copy(up(z), m.bk[3]); iq = up(torch.randn(1, 4, 32, 128)); lists = timed("  of it: score the blocks, short lists", lambda: m.qg_s(iq, m.bk[3], m.qcols)); print("candidates of row 0:", int(ttnn.to_torch(ttnn.get_device_tensors(lists)[0]).reshape(T, m.qg_s.P, -1)[0, :, 0].long().sum()))
        kq = rmz(1, T, m.NKV, c.head_dim); timed("  of it: write K / V", lambda: m.kvw([m.kd[3], m.vd[3]], [kq, kq], m.cur, blocks=[m.kc[3], m.vc[3]]))
        from tt_qwen4.kqsa import packed_attention
        timed(f"  of it: choose + gather keys, {m.qg_k.parts} cores a row", lambda: m.qg_k(lists, m.qcols, m.kc[3], m.vc[3], m.qg_kc, m.qg_vc))
        qr = rmz(1, 1, m.NQ * T, c.head_dim); timed("  of it: attention over them", lambda: packed_attention(qr, m.qg_kc, m.qg_vc, rope[-1], ck, 1 / 16)); m.sparse = False; m.pos = T
        r = w["layers.0.mlp.router"]; lg = timed("router matmul", lambda: ttnn.matmul(x, r, dtype=ttnn.float32, compute_kernel_config=ck), 40); timed("route", lambda: m.moe_k.route_rows(lg, m.ctl[0], m.nvalid), 40)
        timed("experts + cross-chip sum", lambda: m.moe_k.experts(ttnn.typecast(x, ttnn.bfloat16), w["layers.0.mlp.gate_up"], w["layers.0.mlp.down"], m.ctl[0], m.y_moe, gs=w["layers.0.mlp.gate_up_s8"], ds=w["layers.0.mlp.down_s8"]), 40)
        timed("n-gram block", lambda: m.ple_t(R, x), 1)
    if "hc" in what:                                                      # hyper-connections, program by program, and what other settings give
        from tt_qwen4.khc import HcRead, HcWrite
        h = w["layers.0.hca"]; dn = h["dnw"].shape[-1] // 32; RL = up(torch.cat([x1] * 4, 1), mc=L1); d8 = ttnn.typecast(h["dnw"], ttnn.bfloat8_b); x_ = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, 32, 2048]), ttnn.float32, TILE, dev, DR); xL = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, 32, 2048]), ttnn.float32, TILE, dev, L1); cc_ = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, 32, 32]), ttnn.float32, TILE, dev, L1); print("down tiles", dn, h["dnw"].dtype, h["up"].dtype)
        for ngc in (1, 3):
            q_ = HcRead(dev, dn, NGC=ngc)
            for tag, r_, d_ in (("DRAM", R, h["dnw"]), ("L1", RL, h["dnw"]), ("L1, BFP8 weights", RL, d8)): timed(f"  read 1: squares + down, {16 * ngc} cores, residual in {tag}", lambda: q_._p1(r_, d_))
        timed("  read 2: norm + silu", lambda: q_._p2(cc_)); timed("  read 3: gate + mix, all in DRAM", lambda: q_._p3(R, h["up"], h["wfull"], x_)); timed("  read 3: gate + mix, residual and result in L1", lambda: q_._p3(RL, h["up"], h["wfull"], xL)); timed("  empty program, 64 cores", lambda: q_.empty(64))
        oD, oL = up(torch.zeros(1, 4, 32, 2048)), up(torch.zeros(1, 4, 32, 2048), mc=L1); timed("  write, DRAM", lambda: m.hw(R, x, cc_, oD)); timed("  write, L1", lambda: m.hw(RL, xL, cc_, oL))
        q2 = HcRead(dev, dn, NGC=3); q2.dbg = [("SKIP_MATH", "1")]; timed("  read 1, 48 cores, L1, no math", lambda: q2._p1(RL, h["dnw"])); timed("  read 3, L1, no math", lambda: q2._p3(RL, h["up"], h["wfull"], xL)); q2.dbg = [("SKIP_READ", "1")]; timed("  read 1, 48 cores, no reads", lambda: q2._p1(RL, h["dnw"])); timed("  read 3, no reads", lambda: q2._p3(RL, h["up"], h["wfull"], xL))
    if "experts" in what:
        from tt_qwen4.kmoe import Moe
        r = w["layers.0.mlp.router"]; lg = ttnn.matmul(x, r, dtype=ttnn.float32, compute_kernel_config=ck); xb = ttnn.typecast(x, ttnn.bfloat16)
        for ch, kc_ in ((8, 4), (16, 8), (32, 16), (64, 16)):
            k_ = Moe(dev, picks_T=T, chunk=ch, kc=kc_); k_.route_rows(lg, None, m.nvalid); timed(f"experts + sum, {ch} gate/up and {kc_} down tiles a read", lambda: k_.experts(xb, w["layers.0.mlp.gate_up"], w["layers.0.mlp.down"], None, m.y_moe, gs=w["layers.0.mlp.gate_up_s8"], ds=w["layers.0.mlp.down_s8"]))
        print("experts per chip", [int(ttnn.to_torch(t).reshape(-1)[0]) for t in ttnn.get_device_tensors(k_.r.ctl)], flush=True)
    if "stages" in what or "head" in what:
        h = timed("head: matmul", lambda: m._mm(x, w["lm_head"]), 1); rm = timed("head: to rows", lambda: ttnn.slice(ttnn.to_layout(h, RM), [0, 0, 0, 0], [1, 1, T, h.shape[-1]]), 1)
        timed("head: argmax", lambda: ttnn.argmax(rm, dim=-1), 1); from tt_qwen4.mesh import pick; am = ttnn.argmax(rm, dim=-1); timed("head: value at argmax", lambda: pick(rm, am), 1); print(f"SUM of a 40-layer pass with sparse attention {total:.1f} ms", flush=True); s = total; total = 0
        timed("commit, recurrent state (kernel)", lambda: m.kcommit(m.Sg[0], *m.keep[0][1:]), 30); timed("commit, conv history", lambda: m.khist(m.keep[0][0], m.hist3[0], m.csel), 30); print(f"SUM of a commit {total:.1f} ms", flush=True)
    if "head" in what:
        hb = ttnn.typecast(h, ttnn.bfloat16); timed("head: argmax, second reader on", lambda: ttnn.argmax(rm, dim=-1, enable_secondary_dm=True)); timed("head: argmax, bf16 rows", lambda: ttnn.argmax(ttnn.to_layout(hb, RM), dim=-1)); timed("head: topk 32 on tiles", lambda: ttnn.topk(hb, 32, dim=-1))
    if "mm" in what:
        g_ = worker_grid(dev); full = lambda n: ttnn.num_cores_to_corerangeset(n, g_, True); nb = dev.dram_grid_size().x; bank = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(nb - 1, 0))]); print("DRAM banks", nb, flush=True)
        def ws(cores, h_, w_): return ttnn.MemoryConfig(ttnn.TensorMemoryLayout.WIDTH_SHARDED, ttnn.BufferType.L1, ttnn.ShardSpec(cores, [h_, w_], ttnn.ShardOrientation.ROW_MAJOR))
        def variants(name, K, N, dt=ttnn.bfloat8_b):
            Kt, Nt = K // 32, N // 32; W = torch.randn(K, N) * .02; X = torch.zeros(1, 1, 32, K); X[0, 0, :T] = torch.randn(T, K); want = X[0, 0, :T] @ W; xi = up(X, ttnn.bfloat16); mb = K * N * 1.0625 / 1e6
            def ck_(o):
                y = ttnn.to_torch(ttnn.get_device_tensors(o)[1]).float()[0, 0, :T, :N]; return float((y - want).norm() / want.norm())
            wi = up(W[None, None], dt); f = lambda: ttnn.matmul(xi, wi, dtype=ttnn.float32, compute_kernel_config=ck); o = timed(f"{name} {K}x{N}: as now", f); print(f"     error {ck_(o):.4f}, {mb:.1f} MB = {mb / res.get(f'{name} {K}x{N}: as now', 1e9):.0f} GB/s", flush=True)
            for cores in (64, 32):
                pc = ttnn.MatmulMultiCoreReuseMultiCast1DProgramConfig(compute_with_storage_grid_size=(8, cores // 8), in0_block_w=min(Kt, 16), out_subblock_h=1, out_subblock_w=1, per_core_M=1, per_core_N=math.ceil(Nt / cores), fuse_batch=True, fused_activation=None, mcast_in0=True)
                tag = f"{name} {K}x{N}: 1D multicast, {cores} cores"; o = timed(tag, lambda: ttnn.matmul(xi, wi, dtype=ttnn.float32, compute_kernel_config=ck, program_config=pc))
                if o is not None: print(f"     error {ck_(o):.4f}, {mb / res[tag]:.0f} GB/s", flush=True)
            ttnn.deallocate(wi); Np = math.ceil(Nt / nb) * nb; Wp = torch.zeros(1, 1, K, Np * 32); Wp[0, 0, :, :N] = W
            wd = ttnn.from_torch(Wp, dtype=dt, layout=TILE, device=dev, mesh_mapper=ttnn.ReplicateTensorToMesh(dev), memory_config=ttnn.MemoryConfig(ttnn.TensorMemoryLayout.WIDTH_SHARDED, ttnn.BufferType.DRAM, ttnn.ShardSpec(bank, [K, Np * 32 // nb], ttnn.ShardOrientation.ROW_MAJOR)))
            for cores in (16, 32):
                pc = ttnn.MatmulMultiCoreReuseMultiCastDRAMShardedProgramConfig(in0_block_w=max(1, Kt // cores // (4 if N > 60000 else 1)), per_core_M=1, per_core_N=math.ceil(Np / cores), fused_activation=None); mc = ws(full(cores), 32, K // cores)
                def ds(): return ttnn.sharded_to_interleaved(ttnn.matmul(ttnn.interleaved_to_sharded(xi, mc), wd, program_config=pc, memory_config=ttnn.L1_WIDTH_SHARDED_MEMORY_CONFIG, dtype=ttnn.float32, compute_kernel_config=ck), DR)
                tag = f"{name} {K}x{N}: DRAM-sharded, {cores} cores + moves"; o = timed(tag, ds)
                if o is not None: print(f"     error {ck_(o):.4f}, {mb / res[tag]:.0f} GB/s", flush=True)
            ttnn.deallocate(wd)
        for a_ in (("recurrent in", 2048, 12352), ("recurrent in, half", 2048, 6176), ("recurrent out", 4096, 2048), ("recurrent out, half", 2048, 2048), ("head, one chip's half", 2048, 124160)): variants(*a_)
    if "sum" in what:
        p = torch.randn(2, 1, 32, 2048); part = ttnn.from_torch(p, dtype=ttnn.float32, layout=TILE, device=dev, memory_config=DR, mesh_mapper=ttnn.ShardTensorToMesh(dev, dim=0)); pre = up(torch.zeros(1, 2, 32, 2048)); preL = up(torch.zeros(1, 2, 32, 2048), mc=L1); half = up(torch.randn(1, 1, 32, 1024))
        def add(q): return ttnn.add(ttnn.slice(q, [0, 0, 0, 0], [1, 1, 32, 2048]), ttnn.slice(q, [0, 1, 0, 0], [1, 2, 32, 2048]))
        ag = lambda t, d, **k: ttnn.all_gather(t, dim=d, cluster_axis=1, **k); want = p.sum(0)[0]
        for name, f in (("as now", lambda: cross_chip_sum(part, m.y_moe)), ("gather + add", lambda: add(ag(part, 1))), ("gather into a kept buffer + add", lambda: add(ag(part, 1, output_tensor=pre))), ("gather into a kept L1 buffer + add", lambda: add(ag(part, 1, output_tensor=preL)))):
            o = timed("cross-chip sum: " + name, f)
            if o is not None: print("     largest error", max(float((ttnn.to_torch(q).reshape(32, 2048) - want).abs().max()) for q in ttnn.get_device_tensors(o)), flush=True)
        timed("gather only, 2 x 1024 columns", lambda: ag(half, 3)); timed("  of the sum: gather alone, kept buffer", lambda: ag(part, 1, output_tensor=pre))
finally: ttnn.close_mesh_device(dev); ttnn.set_fabric_config(ttnn.FabricConfig.DISABLED)
print("done", flush=True)
