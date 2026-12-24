"""Block selection + gathering of the sparse attention (kernels/qsag) and the block pages written by KvWrite, against the reference rule.
usage: qsa_test.py ROWS NB K CORES [PARTS]   (CORES score the blocks, PARTS cores gather a row)"""
import sys, os, time, torch, ttnn
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "port")); t0 = time.time()
from tt_qwen4.kqsa import QsaGather, QsaScore, select_reference
from tt_qwen4.kkv import KvWrite, from_pages, page_words, to_pages
from tt_qwen4.mesh import open_n300
T, nb, K, CO = map(int, sys.argv[1:5]); parts = int(sys.argv[5]) if len(sys.argv) > 5 else None; S, W, H = nb * 4, 256, int(os.environ.get("HEADS", 1)); dev = open_n300(int(os.environ.get("CHIPS", 1))); bad = 0; torch.manual_seed(5); RM = ttnn.ROW_MAJOR_LAYOUT
up = lambda t, d, l=ttnn.TILE_LAYOUT: ttnn.from_torch(t.contiguous(), dtype=d, layout=l, device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG)
kc, vc = (torch.randn(H, S, W).to(torch.bfloat16).float() for _ in range(2)); KC, VC = (up(to_pages(t)[:, None], ttnn.uint32, RM) for t in (kc, vc)); sco = QsaScore(dev, T, nb, K, max_cores=CO); g = QsaGather(dev, T, H, W, S, K, sco, parts=parts)
SD = 4 * K + 32; KD, VD = (up(torch.zeros(H, 1, SD, W), ttnn.bfloat16) for _ in range(2)); kw = KvWrite(dev, T, H, W, SD, stride=H, blocks=nb); kd = torch.zeros(H, SD, W)
def say(ok, *a): global bad; bad += not ok; print("PASS" if ok else "FAIL", *a, f"[{time.time() - t0:.0f}s]", flush=True)
for case in range(5):
    BK = ttnn.bfloat16 if os.environ.get("BK", "bf16") == "bf16" else ttnn.float32
    pos = [S - T - 3, 4 * K + 1, S // 2 + 2, 4 * K + 133, max(0, 4 * K - T)][case]; iq, bk = torch.zeros(4, 32, 128), torch.randn(nb, 128); iq[:, :T] = torch.randn(4, T, 128)      # distinct; many equal; fewer than K above zero; just past K; not more than K
    if case == 1: iq, bk = iq.sign(), (torch.rand(nb, 128) < .02).float()
    if case == 2: bk[torch.rand(nb) > K / nb / 2] = 0
    if BK == ttnn.bfloat16: bk = bk.to(torch.bfloat16).float()
    new = [(torch.randn(T, H, W) * 2. ** torch.randint(-12, 6, (T, H, W))).to(torch.bfloat16).float() for _ in range(2)]; cur = up(torch.tensor([pos + u // H for u in range(H * T)], dtype=torch.int32), ttnn.int32, RM)
    kw([KD, VD], [up(t[None], ttnn.bfloat16, RM) for t in new], cur, blocks=[KC, VC])
    for t, n in zip((kc, vc), new): t[:, pos: pos + T] = n.permute(1, 0, 2)
    e = min(T, max(0, SD - pos)); kd[:, pos: pos + e] = new[0][:e].permute(1, 0, 2); same = lambda a, b: all(torch.equal(ttnn.to_torch(q).float().reshape(b.shape), b) for q in ttnn.get_device_tensors(a)); pages = lambda a, b: all(torch.equal(ttnn.to_torch(q).long().reshape(H, nb, -1) & 0xFFFFFFFF, b.long() & 0xFFFFFFFF) for q in ttnn.get_device_tensors(a)); pk, pv = to_pages(kc), to_pages(vc); say(pages(KC, pk) and pages(VC, pv) and same(KD, kd), f"case {case}: {T} rows written at {pos}, {e} of them also as tiles")
    q = torch.zeros(32, 32); vis = torch.tensor([pos + r + 1. if r < T else 1. for r in range(32)]); q[:, 0], q[:, 2] = vis, vis // 4
    kg, vg = (up(torch.zeros(H * T, 1, g.SG, W), ttnn.bfloat8_b) for _ in range(2)); lists = sco(up(iq[None], ttnn.float32), up(bk[None, None], BK), up(q[None, None], ttnn.float32, RM)); ok = True; ns = []; sc = torch.zeros(32, nb); most = 0; err = 0.; why = set()
    for h in ttnn.get_device_tensors(lists):                     # the scores in the lists against torch, then the reference choice made from the card's own scores
        h = ttnn.to_torch(h).long().reshape(T, sco.P, -1) & 0xFFFFFFFF; true = torch.relu(iq.double() @ bk.double().T).sum(0)
        for r in range(T):
            e = torch.cat([h[r, p, 8: 8 + 2 * h[r, p, 0]].reshape(-1, 2) for p in range(sco.P)]); v = e[:, 0].to(torch.int32).view(torch.float32); sc[r] = 0; sc[r, e[:, 1]] = v; most = max(most, len(e)); cb = int(vis[r]) // 4; w = true[r, :cb]
            err = max(err, float((v.double() - true[r, e[:, 1]]).abs().max() / true[r].max()) if len(e) else 0.)
            if err > 3e-3: why.add('scores')
            if not (e[:, 1] < cb).all() or len(e) < min(K, cb): why.add('blocks')
            left = torch.ones(cb, dtype=bool); left[e[:, 1]] = False; 
            if left.any() and float(w[left].max()) > float(v.sort(descending=True).values[K - 1]) + 3e-3 * float(true.max()): why.add('missed one')
    sel = select_reference(sc, q, K)
    g(lists, up(q[None, None], ttnn.float32, RM), KC, VC, kg, vg)
    for have, src in ((kg, from_pages(pk, W)), (vg, from_pages(pv, W))):
        for h in ttnn.get_device_tensors(have):
            h = ttnn.to_torch(h).float()[:, 0]; ok &= bool(torch.isfinite(h).all())
            for r in range(T):
                p = [4 * b + i for b in sel[r] for i in range(4) if 4 * b + i < vis[r]]; ns.append(len(p)); ok &= all(torch.equal(h[H * r + a, :len(p)], src[a, p]) for a in range(H))
    if not ok: why.add('packed keys')
    say(not why, *why, f"case {case}: score error {err:.1e}, keys a row {ns[:3]}, {sco.P} cores score, longest list {most} for {K} kept, {g.parts} cores gather a row")
print("RESULT", "all passed" if not bad else f"{bad} failed", flush=True); os._exit(bad)
