"""The output projection as one program (kouts.OutStep), its packed result gathered from the chips, and khc.HcStep adding the parts up, against torch.
usage: outs_test.py ROWS   (env CHIPS)"""
import sys, os, time, torch, ttnn
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "port")); t0 = time.time()
from tt_qwen4 import khc; from tt_qwen4.kouts import OutStep, packed; from tt_qwen4.mesh import open_n300, cross_chip_gather
T = int(sys.argv[1]); torch.manual_seed(7); H = 2048; L1, DR, TL = ttnn.L1_MEMORY_CONFIG, ttnn.DRAM_MEMORY_CONFIG, ttnn.TILE_LAYOUT; bad = 0; C = int(os.environ.get("CHIPS", 1)); N = 4096 // C
d = open_n300(C); rep = ttnn.ReplicateTensorToMesh(d); put = lambda t, dt=ttnn.float32, mm=rep, mc=DR: ttnn.from_torch(t.contiguous(), dtype=dt, layout=TL, device=d, memory_config=mc, mesh_mapper=mm)
q = lambda t, dt: ttnn.to_torch(ttnn.from_torch(t.contiguous(), dtype=dt, layout=TL)).double(); chips = lambda t: [ttnn.to_torch(o) for o in ttnn.get_device_tensors(t)]; each = ttnn.ShardTensorToMesh(d, dim=0)
def check(name, a, b, lim=5e-3):
    global bad; a, b = a.double(), b.double(); rel = float((a - b).norm() / b.norm()); gain = float((a * b).sum() / (b * b).sum()); ok = rel < lim and bool(torch.isfinite(a).all()); bad += not ok
    print(f"[{time.time() - t0:5.1f}s] {'PASS' if ok else 'FAIL'} {name:44s} rel err {rel:.2e} (limit {lim:.0e}) gain {gain:.5f}", flush=True)
def unpack(t):               # [1,k,32,64 T] as stored -> k x T x 2048, see kernels/packed.hpp
    k = t.shape[1]; t = t[0].reshape(k, 32, 2 * T, 32).permute(0, 2, 1, 3); return torch.cat([t[:, :, a:a + 16, b:b + 16].reshape(k, 2 * T, 256) for a in (0, 16) for b in (0, 16)], -1).reshape(k, T, H)
def weights(DN):
    dn, wn, up = torch.randn(4, H, DN * 32) * 0.02, 0.25 + 0.1 * torch.randn(4, H), torch.randn(4, 256, H) * 0.05; dnw, wf = khc.HcRead.weights(dn, wn); return put(dnw, ttnn.bfloat8_b), put(up[None], ttnn.bfloat8_b), put(wf)
s = khc.HcStep(d, T); A, B = weights(9), weights(9); R = torch.zeros(1, 4, 32, H); R[:, :, :T] = torch.randn(1, 4, T, H); step = OutStep(d, T, N // 32); yall = packed(d, T, C)
W = torch.randn(4096, H) * 0.02; w = put(torch.stack([W[i * N:(i + 1) * N][None] for i in range(C)]), ttnn.bfloat8_b, each); Wq = torch.cat([q(W[i * N:(i + 1) * N], ttnn.bfloat8_b) for i in range(C)])
for dt in (ttnn.float32, ttnn.bfloat16):
    X = torch.randn(32, 4096); X[T:] = 1e3; x = put(torch.stack([X[:, i * N:(i + 1) * N][None] for i in range(C)]), dt, each); part = step(x, w); want = [X[:T, i * N:(i + 1) * N].bfloat16().double() @ Wq[i * N:(i + 1) * N] for i in range(C)]
    for i, o in enumerate(chips(part)): check(f"{str(dt)[9:]} chip {i}: its heads @ weights", unpack(o)[0], want[i])
    y = cross_chip_gather(part, yall); o = [unpack(t) for t in chips(y)]; ok = all(torch.equal(o[0], z) for z in o); bad += not ok; print("PASS" if ok else "FAIL", "the same parts on every chip", tuple(y.shape), flush=True)
    ttnn.copy(put(R), s.R); s(*A); cc = chips(s.cc)[0][0, 0, :T].double(); xo = [t for t in chips(s(*B, y))]; co = 2 * torch.sigmoid(cc[:, :4] + cc[:, 16:20]).T[:, :, None]; Rn = chips(s.R)
    ok = all(torch.equal(Rn[0], z) for z in Rn) and all(torch.equal(xo[0], z) for z in xo); bad += not ok; print("PASS" if ok else "FAIL", "the chips agree bit for bit on the residual and on x", flush=True)
    check("packed parts added to the residual", Rn[0][0, :, :T].double() - R[0, :, :T].double(), sum(want)[None] * co); left = float(Rn[0][0, :, T:].abs().max()); bad += left != 0; print("PASS" if left == 0 else "FAIL", "unused rows clear", flush=True)
    ttnn.copy(put(R), s.R); s(*A); xp = chips(s(*B, put(sum(want).float()[None, None] if T == 32 else torch.nn.functional.pad(sum(want).float(), (0, 0, 0, 32 - T))[None, None], mc=L1)))[0]; check("x, against an ordinary increment", xo[0][0, 0, :T], xp[0, 0, :T])
print("RESULT", "all passed" if not bad else f"{bad} failed", flush=True); os._exit(bad)
