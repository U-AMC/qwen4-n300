"""Routing in the fused step (khc.HcStep, router=) and the experts for few rows (kmoes.MoeStep) against torch, with a handful of random experts.
usage: moes_test.py ROWS   (env CHIPS)"""
import sys, os, time, struct, torch, ttnn
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "port")); t0 = time.time()
from tt_qwen4 import khc; from tt_qwen4.kmoes import MoeStep; from tt_qwen4.mesh import open_n300
T = int(sys.argv[1]); torch.manual_seed(5); H = 2048; L1, DR = ttnn.L1_MEMORY_CONFIG, ttnn.DRAM_MEMORY_CONFIG; bad = 0; C = int(os.environ.get("CHIPS", 1)); PC = 256 // C; TL = ttnn.TILE_LAYOUT
d = open_n300(C); rep = ttnn.ReplicateTensorToMesh(d); up_ = lambda t, dt=ttnn.float32, mc=DR, mm=rep: ttnn.from_torch(t.contiguous(), dtype=dt, layout=TL, device=d, memory_config=mc, mesh_mapper=mm)
q = lambda t, dt: ttnn.to_torch(ttnn.from_torch(t.contiguous(), dtype=dt, layout=TL)).double(); chips = lambda t: [ttnn.to_torch(o) for o in ttnn.get_device_tensors(t)]; fl = lambda w: struct.unpack("<f", struct.pack("<I", w & 0xffffffff))[0]
def ck(ok, s):
    global bad; bad += not ok; print(f"[{time.time() - t0:5.1f}s] {'PASS' if ok else 'FAIL'} {s}", flush=True)
s = khc.HcStep(d, T); moe = MoeStep(d, T, s.moe); Z = torch.zeros(1, 4, 32, H); Z[:, :, :T] = torch.randn(1, 4, T, H); ttnn.copy(up_(Z), s.R)
dn, wf = khc.HcRead.weights(torch.randn(4, H, 288) * 0.02, 0.25 + 0.1 * torch.randn(4, H)); W = (up_(dn, ttnn.bfloat8_b), up_(torch.randn(1, 4, 256, H) * 0.05, ttnn.bfloat8_b), up_(wf)); s(*W); y = torch.randn(1, 1, 32, H)
router = torch.randn(H, 288) * 0.15; router[:, 257:] = 0; x = s(*W, up_(y, mc=L1), router=up_(router[None, None])); X = [c[0, 0, :T].double() for c in chips(x)]; ctls = []
for c, raw in enumerate(chips(s.moe)):
    raw = raw.reshape(64, 5 * 32, 32); face = raw.reshape(64, 5, 32, 32); f = torch.stack([face[:, :, a:a + 16, b:b + 16] for a in (0, 16) for b in (0, 16)], 2).reshape(64, -1).contiguous().view(torch.int32)       # words in memory order
    same = all(torch.equal(f[0], w) for w in f); hw = f[0, :4096].contiguous().view(torch.int16).view(torch.bfloat16).double().reshape(64, 2, 4, 16); xs = torch.cat([hw[:, 0], hw[:, 1]], -1).permute(1, 0, 2).reshape(4, H); rel = float((xs[:T] - X[c]).norm() / X[c].norm())
    ck(same and rel < 4e-3 and float(xs[T:].abs().sum()) == 0, f"chip {c}: x in bf16 on all 64 cores, rel err {rel:.1e}, unused rows clear")
    w = [int(v) & 0xffffffff for v in f[0, 4096:4096 + 256]]; M = 8 * T + 1; n = w[0]; slots = w[2:2 + n]; have = {(slots[j], r): fl(w[2 + M + j * T + r]) for j in range(n) for r in range(T) if w[2 + M + j * T + r]}; want = {}; lg = X[c] @ router.double(); gap = 9.
    for r in range(T):
        v, i = torch.sort(lg[r, :256], descending=True); gap = min(gap, float(v[7] - v[8])); p = torch.softmax(v[:8], 0); own = [(int(e) % PC, float(z)) for e, z in zip(i[:8], p) if int(e) // PC == c]; want.update({(e, r): z for e, z in own})
        if C == 1 or 2 * len(own) < 8 or (2 * len(own) == 8 and c == 0): want[(PC, r)] = float(torch.sigmoid(lg[r, 256]))
    err = max((abs(have.get(k, 9) - v) for k, v in want.items()), default=0); ck(set(have) == set(want) and err < 5e-3 and w[1] == T, f"chip {c}: {n} experts, the ones torch picks, weights within {err:.1e} (8th and 9th logit at least {gap:.1e} apart)"); ctls.append((slots, have))
E_ = 10; w_ = lambda *sh: torch.randn(*sh) * 0.03; gu, dw, gs, ds = w_(1, E_, H, 1024), w_(1, E_, 512, H), w_(1, 1, H, 1024), w_(1, 1, 512, H); tw = [up_(gu, ttnn.bfloat4_b), up_(dw, ttnn.bfloat4_b), up_(gs, ttnn.bfloat8_b), up_(ds, ttnn.bfloat8_b)]
gu, dw, gs, ds = q(gu, ttnn.bfloat4_b)[0], q(dw, ttnn.bfloat4_b)[0], q(gs, ttnn.bfloat8_b)[0], q(ds, ttnn.bfloat8_b)[0]
def expect(x, slots, weight):
    out = torch.zeros(T, H).double()
    for e in slots:
        a, b = (gs[0], ds[0]) if e == PC else (gu[e], dw[e]); h = torch.nn.functional.silu(x @ a[:, :512]) * (x @ a[:, 512:]); out += (h * torch.tensor([weight.get((e, r), 0.) for r in range(T)]).double()[:, None]) @ b
    return out
def unpack(t):               # [1,k,32,64 T] as stored -> k x T x 2048, see kernels/packed.hpp
    k = t.shape[1]; t = t[0].reshape(k, 32, 2 * T, 32).permute(0, 2, 1, 3); return torch.cat([t[:, :, a:a + 16, b:b + 16].reshape(k, 2 * T, 256) for a in (0, 16) for b in (0, 16)], -1).reshape(k, T, H)
def setctl(slots, weight):                      # our own choice of experts (the test holds only a few), in the words of route.hpp
    M = 8 * T + 1; w = [len(slots), T] + slots + [0] * (M - len(slots)) + [struct.unpack("<i", struct.pack("<f", weight.get((e, r), 0.)))[0] for e in slots for r in range(T)]; f = torch.zeros(5, 1024, dtype=torch.int32); f[4, :len(w)] = torch.tensor(w, dtype=torch.int32)
    hw = X[0].float().bfloat16(); xs = torch.zeros(64, 2, 4, 16, dtype=torch.bfloat16); xr = hw.reshape(T, 64, 2, 16).permute(1, 2, 0, 3); xs[:, :, :T] = xr; f[:4] = xs.reshape(-1).contiguous().view(torch.int16).view(torch.int32).reshape(4, 1024)
    fc = f.reshape(5, 4, 16, 16); t = torch.cat([torch.cat([fc[:, 0], fc[:, 1]], -1), torch.cat([fc[:, 2], fc[:, 3]], -1)], 1).contiguous().view(torch.float32); ttnn.copy_host_to_device_tensor(ttnn.from_torch(t.reshape(1, 1, 160, 32).repeat(1, 1, 64, 1), dtype=ttnn.float32, layout=TL, memory_config=s.moe.memory_config(), mesh_mapper=rep), s.moe)
for name, slots in (("9 experts", [3, 0, 7, 1, PC, 9, 5, 2, 4]), ("4 experts", [8, 6, 1, 0]), ("the shared expert alone", [PC]), ("6 experts", [2, 9, 4, 5, PC, 7])):
    wt = {(e, r): float(torch.rand(1)) for e in slots for r in range(T) if T == 1 or torch.rand(1) < .6 or r == 0}; setctl(slots, wt); out = chips(moe(*tw)); want = expect(X[0].float().bfloat16().double(), slots, wt)
    pk = [unpack(t)[0] for t in chips(moe(*tw, pack=True))]; ck(all(torch.equal(p, o[0, 0, :T]) for p, o in zip(pk, out)), f"{name}: packed, the same bits")
    for c, o in enumerate(out): o = o[0, 0, :T].double(); rel = float((o - want).norm() / want.norm()); gain = float((o * want).sum() / (want * want).sum()); ck(rel < 1e-2 and abs(gain - 1) < 5e-3, f"{name}, chip {c}: rel err {rel:.2e} gain {gain:.4f}")
print("RESULT", "all passed" if not bad else f"{bad} failed", flush=True); os._exit(bad)
