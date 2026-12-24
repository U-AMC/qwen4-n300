"""Sparse attention of a prompt pass (kqsa.QsaScore + kattnw.AttnWide) against torch, with random keys, values, queries and gates.
usage: attnw_test.py ROWS CASE...    CASE: position of the first row, + "z" at the end: all scores equal (0)     env CHIPS, KEEP (blocks a row, 512), S (positions)"""
import sys, os, time, torch, ttnn
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "port")); t0 = time.time()
from tt_qwen4.kattnw import AttnWide; from tt_qwen4.mesh import open_n300; from tt_qwen4.kqsa import QsaScore, select_reference; from tt_qwen4.kkv import to_pages, from_pages
C, K, S, T = int(os.environ.get("CHIPS", 1)), int(os.environ.get("KEEP", 512)), int(os.environ.get("S", 4096)), int(sys.argv[1]); torch.manual_seed(17); torch.set_num_threads(16); d = open_n300(C); bad = 0; nb = S // 4
TL, RM = ttnn.TILE_LAYOUT, ttnn.ROW_MAJOR_LAYOUT; each, rep = ttnn.ShardTensorToMesh(d, dim=0), ttnn.ReplicateTensorToMesh(d); f32, b16 = ttnn.float32, ttnn.bfloat16
put = lambda t, dt=f32, lay=TL, mm=each: ttnn.from_torch(t.contiguous(), dtype=dt, layout=lay, device=d, memory_config=ttnn.DRAM_MEMORY_CONFIG, mesh_mapper=mm); chips = lambda t: [ttnn.to_torch(o) for o in ttnn.get_device_tensors(t)]
kp, vp = (to_pages((torch.randn(C, 1, S, 256) * s).bfloat16().float()) for s in (1.3, 1.0)); kc, vc = (put(p, ttnn.uint32, RM) for p in (kp, vp)); KK, VV = (from_pages(p, 256)[:, 0].double() for p in (kp, vp))
Bk = torch.randn(1, 1, nb, 128).bfloat16().float(); bk = put(Bk, b16, mm=rep); score = QsaScore(d, T, nb, K); wide = AttnWide(d, T, score, K)
print(f"[{time.time() - t0:5.1f}s] {T} rows, {wide.rows} tile rows of keys a row, at most {wide.items} a core and {wide.parts} cores a row", flush=True)
for case in sys.argv[2:]:
    zero, pos = case.endswith("z"), int(case.rstrip("z")); vis = torch.tensor([pos + r + 1 if r < T else 1 for r in range(32)]); cb = vis // 4; n = 4 * cb.clamp(max=K) + vis % 4
    qc = torch.zeros(1, 1, 32, 32); qc[0, 0, :, 0], qc[0, 0, :, 2], qc[0, 0, :, 3] = vis, cb, n; Q, G = torch.randn(C, 1, 8 * T, 256) * 1.4, torch.randn(C, 1, 8 * T, 256) * 2; Q = Q.bfloat16().float()
    IQ = torch.zeros(1, 4, 32, 128); IQ[:, :, :T] = torch.randn(1, 4, T, 128) * (0 if zero else 1); tq = put(qc, lay=RM, mm=rep); lists = score(put(IQ, mm=rep), bk, tq)
    y = chips(wide(put(Q, b16, RM), put(G, f32, RM), kc, vc, tq, lists)); again = chips(wide(put(Q, b16, RM), put(G, f32, RM), kc, vc, tq, lists)); L = chips(score.out)[0].reshape(T, score.P, -1).to(torch.int64) & 0xFFFFFFFF
    exact = torch.relu(torch.einsum("hrd,nd->hrn", IQ[0, :, :T].double(), Bk[0, 0].double())).sum(0); worst = off = 0.; ties = slips = 0; ok = all(torch.equal(a, b) for a, b in zip(y, again)) and all(float(a[0, 0, T:].abs().sum()) == 0 for a in y)
    for r in range(T):
        own = torch.full((nb,), -1.0, dtype=torch.float64)
        for p in range(score.P): e = L[r, p, 8: 8 + 2 * int(L[r, p, 0])].reshape(-1, 2); own[e[:, 1]] = e[:, 0].to(torch.int32).view(torch.float32).double()
        sel, ref = select_reference(own[None], qc[0, 0, r:r + 1], K)[0], select_reference(exact[r:r + 1], qc[0, 0, r:r + 1], K)[0]; dif = set(sel) ^ set(ref); ties += len(dif)
        if dif: cut, mid = float(exact[r, :cb[r]].sort(descending=True)[0][K - 1]), float(exact[r, :cb[r]].mean()); off = max(off, max(abs(float(exact[r, j]) - cut) / mid for j in dif))       # chosen differently: only blocks that tie within the card's precision
        ix = torch.tensor([4 * j + i for j in sel for i in range(4) if 4 * j + i < vis[r]]); ok &= len(ix) == int(n[r])
        for c in range(C):
            q, g = Q[c, 0, 8 * r: 8 * r + 8].double(), G[c, 0, 8 * r: 8 * r + 8].double(); o = (torch.softmax(q @ KK[c, ix].T / 16, -1) @ VV[c, ix] * torch.sigmoid(g)).reshape(-1); got = y[c][0, 0, r].double()
            # the chip's matrix engine sometimes misses by a power of two when a sum passes one (slip_test.py: ttnn.matmul too): such single numbers are counted, not judged
            se = torch.exp(q @ KK[c, ix].T / 16).sum(-1, keepdim=True); miss = ((got - o).reshape(8, 256) / torch.sigmoid(g) * se); lg = miss.abs().clamp_min(1e-9).log2(); far = (got - o).reshape(8, 256).abs() > 8 * float((got - o).abs().median()) + .02 * float(o.abs().mean())
            slip = far & ((lg - lg.round()).abs() < .03) & (lg > 3); slips += int(slip.sum()); got = torch.where(slip.reshape(-1), o, got)
            e = float((got - o).norm() / o.norm())
            if e > 5e-3:                             # which keys were really used? least squares over leaving one block out
                hd = int(((got - o).reshape(8, 256).norm(dim=1) / o.reshape(8, 256).norm(dim=1)).argmax()); z = q[hd] @ KK[c, ix].T / 16; a = torch.softmax(z, -1); D = (got - o).reshape(8, 256)[hd] / torch.sigmoid(g[hd]); V = VV[c, ix]
                top = z.argsort(descending=True)[:4].tolist(); coef = torch.linalg.lstsq((a[top, None] * V[top]).T, D[:, None]).solution[:, 0]
                print(f"   row {r} visible {int(vis[r])} keys {int(n[r])} err {e:.2e} all in head {hd}: strongest keys " + "; ".join(f"no. {k} of the row, position {int(ix[k])}, logit {float(z[k]):.2f}, weight {float(a[k]):.3f}, weight error {float(x) * 100:+.1f} %" for k, x in zip(top, coef)), flush=True)
                ch = (got - o).reshape(8, 256)[hd]; w_ = ch.abs().argsort(descending=True)[:4].tolist(); print(f"   channels most off in head {hd}: " + "; ".join(f"{k}: is {float(got.reshape(8, 256)[hd, k]):+.5f}, should be {float(o.reshape(8, 256)[hd, k]):+.5f}, gate {float(g[hd, k]):+.9g}" for k in w_) + f"; share of the error in the first {float(ch[w_[0]] ** 2 / (ch ** 2).sum()):.3f}", flush=True)
                k = w_[0]; un = o.reshape(8, 256)[hd, k] / torch.sigmoid(g[hd, k]); p = float(got.reshape(8, 256)[hd, k] / un); eff = float(torch.log(torch.tensor(p / (1 - p)))) if 0 < p < 1 else float("nan"); off_ = hd * 1024 + k // 32 * 128 + k % 32 // 16 * 64 + k % 16 * 4
                raw = Q[c, 0, 8 * r + off_ // 512].bfloat16().contiguous().view(torch.int16).to(torch.int64) & 0xFFFF; w0 = off_ % 512 // 2; st = torch.tensor([int(raw[w0]) | int(raw[w0 + 1]) << 16]).to(torch.int32).view(torch.float32)
                near = [(int(b[0]), int(b[1])) for b in ((G[c, 0].double() - eff).abs() < 4e-3).nonzero()[:6].tolist()]
                print(f"   gate used {eff:+.4f}; what the queries left at that place of the scratch memory: {float(st):+.4f}; sum there {float(un):+.5f}; gates of that size at (row, channel) {near}", flush=True)
                E = torch.exp(z); S1 = float(E.sum()); bound = [r * wide.rows + j for j in range(wide.rows)]; cores = sorted({b * 64 // (T * wide.rows) for b in bound}); part = [torch.tensor([m for m in range(len(ix)) if bound[m // 32] * 64 // (T * wide.rows) == u]) for u in cores]
                print(f"   sum of all weights {S1:.1f}; the wrong sum is off by {(float(got.reshape(8, 256)[hd, k] / torch.sigmoid(g[hd, k])) - float(un)) * S1:+.1f}; right sums of the cores for this channel: " + ", ".join(f"core {u}: {float((E[m] * V[m, k]).sum()):+.3f}" for u, m in zip(cores, part)) + "; passing through: " + ", ".join(f"{float(v):+.1f}" for v in torch.cumsum(torch.stack([(E[m * 32: m * 32 + 32] * V[m * 32: m * 32 + 32, k]).sum() for m in range((len(ix) + 31) // 32)]), 0)[:65:8]), flush=True)
                print(f"   the same place in the second run of this case: {float(again[c][0, 0, r].reshape(8, 256)[hd, k]):+.5f}, first run {float(got.reshape(8, 256)[hd, k]):+.5f}; places where the two runs differ: {int((y[c] != again[c]).sum())}", flush=True)
                if hd < 8 and len(ix) % 4: b4 = [4 * sel[-1] + i for i in range(4)]; zz = q[hd] @ KK[c, b4].T / 16; print(f"   the unfinished block: positions {b4}, logits {[round(float(x), 2) for x in zz]}, visible below {int(vis[r])}", flush=True)
            worst = max(worst, e if torch.isfinite(got).all() else 9.)
        wrong = float((torch.softmax(q @ KK[c, ix[4:]].T / 16, -1) @ VV[c, ix[4:]] * torch.sigmoid(g)).reshape(-1).sub(o).norm() / o.norm()) if len(ix) > 4 else 1.
    ok &= worst < 5e-3 and off < 2e-3 and slips <= 2; bad += not ok
    print(f"[{time.time() - t0:5.1f}s] {'PASS' if ok else 'FAIL'} rows at {pos}..{pos + T - 1}{' equal scores' if zero else ''}: worst row rel err {worst:.2e}, one block missing would be {wrong:.1e}; {ties} blocks chosen differently, within {off:.0e} of the limit (in mean scores); slips by a power of two {slips}; keys {int(n[0])}..{int(n[T - 1])}", flush=True)
print("RESULT", "all passed" if not bad else f"{bad} failed", flush=True)
ttnn.close_mesh_device(d)          # on the card the link between the chips must be shut down
if C > 1: ttnn.set_fabric_config(ttnn.FabricConfig.DISABLED)
os._exit(bad)
