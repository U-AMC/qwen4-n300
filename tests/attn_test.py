"""An attention layer for one token as fused programs (kattn.AttnStep) against torch: caches, block key, output; random weights and caches.
usage: attn_test.py POS...   (position of the token; past 2,050 the keys are chosen by score)   env CHIPS"""
import sys, os, time, math, torch, ttnn
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "port")); t0 = time.time()
from tt_qwen4.kattn import AttnStep; from tt_qwen4.mesh import open_n300; from tt_qwen4.kqsa import QsaScore, select_reference; from tt_qwen4.kkv import to_pages, from_pages
C = int(os.environ.get("CHIPS", 1)); torch.manual_seed(13); TL, RM, DR = ttnn.TILE_LAYOUT, ttnn.ROW_MAJOR_LAYOUT, ttnn.DRAM_MEMORY_CONFIG; bad = 0; d = open_n300(C); each, rep = ttnn.ShardTensorToMesh(d, dim=0), ttnn.ReplicateTensorToMesh(d); S, SD, K = 4096, 2080, 512; nb = S // 4
f32, b16, b8 = ttnn.float32, ttnn.bfloat16, ttnn.bfloat8_b; put = lambda t, dt=f32, lay=TL, mm=each: ttnn.from_torch(t.contiguous(), dtype=dt, layout=lay, device=d, memory_config=DR, mesh_mapper=mm); q = lambda t, dt: ttnn.to_torch(ttnn.from_torch(t.contiguous(), dtype=dt, layout=TL)).double()
chips = lambda t: [ttnn.to_torch(o) for o in ttnn.get_device_tensors(t)]
def check(name, a, b, lim):
    global bad; a, b = a.double(), b.double(); rel = float((a - b).norm() / b.norm()); gain = float((a * b).sum() / (b * b).sum()); ok = rel < lim and bool(torch.isfinite(a).all()); bad += not ok
    print(f"[{time.time() - t0:5.1f}s] {'PASS' if ok else 'FAIL'} {name:46s} rel err {rel:.2e} (limit {lim:.0e}) gain {gain:.5f}", flush=True)
def unpack(t): t = t[0].reshape(-1, 32, 2, 32).permute(0, 2, 1, 3); return torch.cat([t[:, :, a:a + 16, b:b + 16].reshape(-1, 256) for a in (0, 16) for b in (0, 16)], -1).reshape(-1)
Wi, Wo = torch.randn(C, 1, 2048, 5248) * 0.02, torch.randn(C, 1, 2048, 2048) * 0.02; Wi[1:, ..., 4608:] = Wi[:1, ..., 4608:]; twi, two = put(Wi, b8), put(Wo, b8); wi, wo = q(Wi, b8)[:, 0], q(Wo, b8)[:, 0]
nq, nk, niq, nik = [1.3 + 0.2 * torch.randn(n) for n in (256, 256, 128, 128)]; tn = [put(v.reshape(1, 1, 1, -1), mm=rep) for v in (nq, nk, niq, nik)]
Kc, Vc = (torch.randn(C, 1, S, 256) * s for s in (1.3, 1.0)); Kb, Vb = Kc.bfloat16().float(), Vc.bfloat16().float(); tkd, tvd = (put(v[:, :, :SD], b16) for v in (Kb, Vb)); kp, vp = to_pages(Kb), to_pages(Vb); tkc, tvc = (put(v, ttnn.uint32, RM) for v in (kp, vp))
Ring, Bk = torch.randn(1, 1, 32, 128), torch.randn(1, 1, nb, 128); tr, tb = put(Ring, b16, mm=rep), put(Bk, b16, mm=rep); Ring, Bk = Ring.bfloat16().double(), Bk.bfloat16().double()
spec = ttnn.ShardSpec(ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(7, 7))]), [160, 32], ttnn.ShardOrientation.ROW_MAJOR); mc = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.HEIGHT_SHARDED, ttnn.BufferType.L1, spec)
def xbuf(x):                   # x as khc.HcStep leaves it: bf16 tiles of 4 rows, on every core
    f = torch.zeros(5, 1024, dtype=torch.int32); xs = torch.zeros(64, 2, 4, 16, dtype=torch.bfloat16); xs[:, :, 0] = x.bfloat16().reshape(64, 2, 16); f[:4] = xs.reshape(-1).contiguous().view(torch.int16).view(torch.int32).reshape(4, 1024); fc = f.reshape(5, 4, 16, 16)
    t = torch.cat([torch.cat([fc[:, 0], fc[:, 1]], -1), torch.cat([fc[:, 2], fc[:, 3]], -1)], 1).contiguous().view(torch.float32); return ttnn.from_torch(t.reshape(1, 1, 160, 32).repeat(1, 1, 64, 1), dtype=f32, layout=TL, memory_config=mc, mesh_mapper=rep)
inp = ttnn.to_device(xbuf(torch.zeros(2048)), d, memory_config=mc); step = AttnStep(d, inp, SD=SD, K=K); score = QsaScore(d, 1, nb, K); inv = 1 / 1e6 ** (torch.arange(0, 64, 2).float() / 64)
def cs(p, D): a = p * inv; c, s = torch.ones(D), torch.zeros(D); c[:64], s[:64] = torch.cat([a.cos()] * 2), torch.cat([a.sin()] * 2); return c, s
def rot(t, c, s): u = torch.zeros_like(t); u[..., :32], u[..., 32:64] = -t[..., 32:64], t[..., :32]; return t * c.double() + u * s.double()
norm = lambda t, w: t / torch.sqrt((t ** 2).mean(-1, keepdim=True) + 1e-6) * w.double()
for pos in map(int, sys.argv[1:] or ["37"]):
    x = torch.randn(2048); ttnn.copy_host_to_device_tensor(xbuf(x), inp); b, vis = pos // 4, pos + 1; (c, s), (ci, si), (cb, sb) = cs(pos, 256), cs(pos, 128), cs(4 * b, 128); br = torch.zeros(1, 1, 32, 256); br[..., :128] = 1; br[0, 0, b % 8] = torch.cat([cb, sb]); n = vis if vis // 4 <= K else 4 * K + vis % 4
    qc = torch.zeros(1, 1, 32, 32); qc[..., 0], qc[..., 2], qc[..., 3] = vis, vis // 4, n; sp = vis // 4 > K; ropes, brope, cur, tq = put(torch.cat([c, s, ci, si]).reshape(1, 1, 1, -1), lay=RM, mm=rep), put(br, lay=RM, mm=rep), put(torch.tensor([pos], dtype=torch.int32), ttnn.int32, RM, rep), put(qc, lay=RM, mm=rep)
    iq = step.begin(twi, tn, ropes, brope, cur, tkd, tvd, tkc, tvc, tr, tb); p = x.bfloat16().double() @ wi; IQ = rot(norm(p[0, 4608:5120].reshape(4, 128), niq), ci, si); print(f"position {pos}, {'sparse' if sp else 'dense'}: {n} keys", flush=True)
    for i, o in enumerate(chips(iq)): check(f"chip {i}: indexer queries", o[0, :, 0], IQ, 3e-3)
    Ring[0, 0, pos % 32] = p[0, 5120:].float().bfloat16().double(); Bk[0, 0, b] = rot(norm(Ring[0, 0, b % 8 * 4: b % 8 * 4 + 4].mean(0), nik), cb, sb); check("ring of raw keys", chips(tr)[-1], Ring, 1e-2); check("block key", chips(tb)[-1][0, 0, b], Bk[0, 0, b], 5e-3); Bk = chips(tb)[0].double()
    k, v = rot(norm(p[:, 4096:4352], nk), c, s), p[:, 4352:4608]
    for cache, pages, new, nm in ((tkd, tkc, k, "key"), (tvd, tvc, v, "value")):
        for i in range(C):
            if pos < SD: check(f"chip {i}: {nm} in the bf16 cache", chips(cache)[i][0, 0, pos], new[i], 4e-3)
            pg = from_pages(chips(pages)[i], 256); check(f"chip {i}: {nm} in the 8-bit cache", pg[0, 0, pos], new[i], 1e-2)
    KK, VV = (torch.cat(chips(t)).double()[:, 0] if not sp else torch.stack([from_pages(o, 256)[0, 0] for o in chips(pg)]).double() for t, pg in ((tkd, tkc), (tvd, tvc)))
    if sp:                     # the card's own scores decide; blocks it chooses differently must be ties within its precision
        score(iq, tb, tq); sc = torch.nn.functional.relu(IQ @ Bk[0, 0].T).sum(0)[: vis // 4]; o = chips(score.out)[0].reshape(score.P, -1).to(torch.int32); ent = torch.cat([o[p, 8: 8 + 2 * int(o[p, 0])].reshape(-1, 2) for p in range(score.P)]); own = torch.full((nb,), -1.); own[ent[:, 1].long()] = ent[:, 0].contiguous().view(torch.float32)
        sel, exact = select_reference(own[None].double(), qc[0, 0], K)[0], select_reference(sc[None], qc[0, 0], K)[0]; dif = sorted(set(sel) ^ set(exact)); cutoff = float(sc.sort(descending=True)[0][K - 1]); off = max((abs(float(sc[j]) / cutoff - 1) for j in dif), default=0.); ok = off < 1e-3; bad += not ok
        print("PASS" if ok else "FAIL", f"choice of blocks: {len(dif)} differ from the exact one, their scores within {off:.1e} of the limit", flush=True); ix = torch.tensor([4 * j + r for j in sel for r in range(4) if 4 * j + r < vis]); assert len(ix) == n
    else: ix = torch.arange(n)
    y = step.finish(two, *((tkc, tvc) if sp else (tkd, tvd)), tq, score if sp else None); Q = rot(norm(p[:, :4096].reshape(C, 8, 2, 256)[:, :, 0], nq), c, s); G = p[:, :4096].reshape(C, 8, 2, 256)[:, :, 1]
    a = torch.softmax(torch.einsum("chd,cnd->chn", Q, KK[:, ix]) / 16, -1); o = torch.einsum("chn,cnd->chd", a, VV[:, ix]) * torch.sigmoid(G); want = torch.einsum("ci,cij->cj", o.reshape(C, 2048), wo)
    for i, z in enumerate(chips(y)): check(f"chip {i}: output (largest weight of a key {float(a.max()):.2f})", unpack(z), want[i], 1e-2)
print("RESULT", "all passed" if not bad else f"{bad} failed", flush=True); os._exit(bad)
