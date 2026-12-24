"""The recurrent layer for a token and a draft as one program (kgdn2.GdnPair) against torch, over several passes with its own state; drafts are kept or taken back at random.
usage: gdn2_test.py [PASSES]   env CHIPS"""
import sys, os, time, torch, ttnn
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "port")); t0 = time.time()
from tt_qwen4.kgdn2 import GdnPair; from tt_qwen4.mesh import open_n300
N = int(sys.argv[1]) if len(sys.argv) > 1 else 4; C = int(os.environ.get("CHIPS", 1)); torch.manual_seed(11); TL = ttnn.TILE_LAYOUT; bad = 0; d = open_n300(C); each, rep = ttnn.ShardTensorToMesh(d, dim=0), ttnn.ReplicateTensorToMesh(d)
put = lambda t, dt=ttnn.float32: ttnn.from_torch(t.float().contiguous(), dtype=dt, layout=TL, device=d, memory_config=ttnn.DRAM_MEMORY_CONFIG, mesh_mapper=each); q = lambda t, dt: ttnn.to_torch(ttnn.from_torch(t.contiguous(), dtype=dt, layout=TL)).double()
chips = lambda t: [ttnn.to_torch(o) for o in ttnn.get_device_tensors(t)]; b8 = ttnn.bfloat8_b
def check(name, a, b, lim):
    global bad; a, b = a.double(), b.double(); rel = float((a - b).norm() / b.norm()); gain = float((a * b).sum() / (b * b).sum()); ok = rel < lim and bool(torch.isfinite(a).all()); bad += not ok
    print(f"[{time.time() - t0:5.1f}s] {'PASS' if ok else 'FAIL'} {name:42s} rel err {rel:.2e} (limit {lim:.0e}) gain {gain:.5f}", flush=True)
def unpack(t): t = t[0].reshape(-1, 32, 2, 32).permute(0, 2, 1, 3); return torch.cat([t[:, :, a:a + 16, b:b + 16].reshape(-1, 256) for a in (0, 16) for b in (0, 16)], -1).reshape(-1)
Wi, Wo = torch.randn(C, 1, 2048, 6208) * 0.02, torch.randn(C, 1, 2048, 2048) * 0.02; Wi[..., 6144 + 16: 6176] = 0; Wi[..., 6176 + 16:] = 0; taps = [torch.zeros(C, 1, 32, 4096) for _ in range(4)]
for t in taps: t[:, 0, 0] = torch.randn(C, 4096) * 0.6
nw = torch.zeros(C, 1, 32, 128); nw[:, 0, 0] = 1 + 0.2 * torch.randn(C, 128); nw[1:] = nw[:1]; dt, na = (torch.randn(C, 16) - 3).tolist(), (-torch.rand(C, 16) * 8 - 0.5).tolist(); hist, S = torch.zeros(C, 1, 32, 4096), torch.randn(C, 16, 128, 128) * 0.1; hist[:, 0, :3] = torch.randn(C, 3, 4096)
tw = [put(Wi, b8), put(Wo, b8)]; th, tt, tS, tn = put(hist), [put(t) for t in taps], put(S), put(nw); wi, wo = q(Wi, b8)[:, 0], q(Wo, b8)[:, 0]; h_, S_, n_, k_ = hist[:, 0, :3].double(), S.double(), nw[:, 0, 0].double(), torch.stack([t[:, 0, 0] for t in taps], 1).double()
spec = ttnn.ShardSpec(ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(7, 7))]), [160, 32], ttnn.ShardOrientation.ROW_MAJOR); mc = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.HEIGHT_SHARDED, ttnn.BufferType.L1, spec)
def xbuf(x):                   # x as khc.HcStep leaves it: bf16 tiles of 4 rows, on every core
    f = torch.zeros(5, 1024, dtype=torch.int32); xs = torch.zeros(64, 2, 4, 16, dtype=torch.bfloat16); xs[:, :, :2] = x.bfloat16().reshape(2, 64, 2, 16).permute(1, 2, 0, 3); f[:4] = xs.reshape(-1).contiguous().view(torch.int16).view(torch.int32).reshape(4, 1024); fc = f.reshape(5, 4, 16, 16)
    t = torch.cat([torch.cat([fc[:, 0], fc[:, 1]], -1), torch.cat([fc[:, 2], fc[:, 3]], -1)], 1).contiguous().view(torch.float32); return ttnn.from_torch(t.reshape(1, 1, 160, 32).repeat(1, 1, 64, 1), dtype=ttnn.float32, layout=TL, memory_config=mc, mesh_mapper=rep)
inp = ttnn.to_device(xbuf(torch.zeros(2, 2048)), d, memory_config=mc); step = GdnPair(d, inp); sel, keep, tS2 = GdnPair.new_sel(d), 0, put(S * 0 + 9); const = step.constants(d, dt, na); sg = torch.sigmoid; dt_, na_ = torch.tensor(dt).double(), torch.tensor(na).double()
def unpack2(t): return torch.stack([unpack(t[:, :, :, i * 64: (i + 1) * 64]) for i in range(2)])
for n in range(N):
    x = torch.randn(2, 2048); ttnn.copy_host_to_device_tensor(xbuf(x), inp); ttnn.copy_host_to_device_tensor(ttnn.from_torch(torch.full((1, 1, 1, 8), keep, dtype=torch.int32), dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, mesh_mapper=rep), sel)
    y = step(*tw, th, tt, tS, tS2, tn, const, sel); outs, states, hists = [], [], []; h1, S1 = h_, S_
    for r in range(2):
        X = x[r].bfloat16().double(); p = X @ wi; E = torch.cat([h1, p[:, None, :4096]], 1); cv = torch.nn.functional.silu((E * k_).sum(1)); h1 = E[:, 1:]; Q, K, V, Zg = cv[:, :1024].reshape(C, 8, 128), cv[:, 1024:2048].reshape(C, 8, 128), cv[:, 2048:].reshape(C, 16, 128), p[:, 4096:6144].reshape(C, 16, 128)
        al, be = p[:, 6144:6160], p[:, 6176:6192]; qn = (Q / torch.sqrt((Q ** 2).sum(-1, keepdim=True) + 1e-6) / 128 ** .5).repeat_interleave(2, 1); kn = (K / torch.sqrt((K ** 2).sum(-1, keepdim=True) + 1e-6)).repeat_interleave(2, 1)
        e, b = torch.exp(torch.nn.functional.softplus(al + dt_) * na_)[..., None], sg(be)[..., None]; S1 = e[..., None] * S1; S1 = S1 + kn[..., None] * (b * (V - torch.einsum("chi,chij->chj", kn, S1)))[:, :, None]; O = torch.einsum("chi,chij->chj", qn, S1)
        yy = O / torch.sqrt((O ** 2).mean(-1, keepdim=True) + 1e-6) * n_[:, None] * sg(Zg); outs.append(torch.einsum("ci,cij->cj", yy.reshape(C, 2048), wo)); states.append(S1); hists.append(h1)
    for c in range(C):
        o, s1, s2, h = unpack2(chips(y)[c]), chips(tS)[c].reshape(16, 128, 128), chips(tS2)[c].reshape(16, 128, 128), chips(th)[c][0, 0]; t = f"pass {n} chip {c}: "
        for r in range(2): check(t + f"output of row {r}", o[r], outs[r][c], 8e-3); check(t + f"state after {r + 1}", (s1, s2)[r], states[r][c], 3e-3); check(t + f"history after {r + 1}", h[8 * r: 8 * r + 3], hists[r][c], 1e-3)
    keep = int(torch.randint(0, 2, (1,))) if n else 1; print(f"kept {keep + 1} of 2", flush=True); S_, h_ = states[keep], hists[keep]
print("RESULT", "all passed" if not bad else f"{bad} failed", flush=True); os._exit(bad)
