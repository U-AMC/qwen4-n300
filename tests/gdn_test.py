"""Gated DeltaNet kernels on simulated Wormhole against the float64 reference. usage: gdn_test.py ROWS CONV_CORES [orig]   (one chip, which then has all 32 heads)"""
import sys, os, time, torch, ttnn
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "port"))
if len(sys.argv) > 3: sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "ref/p100a/tt_qwen4")); import kgdn as gdn  # the original
else: from tt_qwen4 import kgdn as gdn
T, nc = int(sys.argv[1]), int(sys.argv[2]); t0 = time.time(); torch.manual_seed(0); torch.set_num_threads(16)
dev = ttnn.open_mesh_device(ttnn.MeshShape(1, NCH := int(os.environ.get("CHIPS", 1)))); bad = 0
f = lambda t, sh: ttnn.from_torch(t.reshape(sh).float().contiguous(), dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG)
def to_t(t):
    global bad
    o = [ttnn.to_torch(q) for q in ttnn.get_device_tensors(t)]
    if any(not torch.equal(o[0], q) for q in o[1:]): bad += 1; print("FAIL chips disagree", flush=True)
    return o[0]
def check(name, out, g, lim):
    global bad
    out, g = out.double(), g.double(); rel = float((out - g).norm() / g.norm()); gain = float((out * g).sum() / (g * g).sum()); ok = rel < lim and bool(torch.isfinite(out).all()); bad += not ok
    big = int(((out - g).abs() > 0.02).sum())
    if big: print(f"NOTE {name}: {big} of {g.numel()} elements off by > 0.02, largest {float((out - g).abs().max()):.4f}")
    print(f"[{time.time() - t0:5.1f}s] {'PASS' if ok else 'FAIL'} {name:22s} rel err {rel:.2e} (limit {lim:.0e}) gain {gain:.5f}", flush=True)
rows = torch.arange(32)[:, None] < T
conv = torch.randn(32, 8192) * rows; dtv = (torch.randn(32) * 0.5).tolist(); av = (-torch.rand(32) * 2 - 0.1).tolist()
abm = torch.zeros(32, 64); abm[:T] = torch.randn(T, 64)
gam = torch.cumsum(torch.nn.functional.softplus(abm[:, :32].double() + torch.tensor(dtv).double()) * torch.tensor(av).double(), 0)
beta = torch.sigmoid(abm[:, 32:].double()); S0 = torch.randn(32, 128, 128) * 0.05; z = torch.randn(32, 4096); nw = 1 + 0.1 * torch.randn(128)
ts = [f(conv, (1, 1, 32, 8192)), f(S0, (1, 32, 128, 128)), f(z, (1, 1, 32, 4096)), f(nw, (1, 1, 1, 128))]
yt, kt, Ut, gt = f(torch.zeros(32, 4096), (1, 1, 32, 4096)), f(torch.zeros(32, 32, 128), (1, 32, 32, 128)), f(torch.zeros(32, 32, 128), (1, 32, 32, 128)), f(torch.zeros(32, 32, 32), (1, 32, 32, 32))
gdn.GdnCore36(dev, T)(*ts, yt, kt, Ut, f(abm, (1, 1, 32, 64)), *((dtv, av) if len(sys.argv) > 3 else ([dtv], [av])), gt)
yr, kr, Ur = gdn.reference(conv, gam.float(), beta.float(), S0, z, nw, T)
yd, Ud, kd = to_t(yt).reshape(32, 4096), to_t(Ut).reshape(32, 32, 128), to_t(kt).reshape(32, 32, 128)
gd = to_t(gt).double().reshape(32, 32, 32)[:, :, 0].T
check("core: output", yd[:T], yr[:T], 1e-2); check("core: state update U", Ud[:, :T], Ur[:, :T], 1e-2); check("core: keys", kd[:, :T], kr[:, :T], 1e-2); check("core: decay", gd[:T], gam[:T], 1e-4)
kc = gdn.GdnCommit36(dev)
for n in sorted({1, T}):
    S = torch.randn(32, 128, 128); Sd = f(S, (1, 32, 128, 128)); kc.write_sel(n); kc(Sd, kt, Ut, gt)
    g = gd.T; dc = torch.exp(g[:, n - 1:n] - g) * (torch.arange(32) < n)
    if os.environ.get("DUMP"): torch.save(dict(S0=S, S=to_t(Sd).reshape(32, 128, 128), kn=kd, U=Ud, g=gd, ref=torch.exp(g[:, n - 1])[:, None, None] * S.double() + kd.double().transpose(1, 2) @ (Ud.double() * dc[:, :, None])), f"{os.environ['DUMP']}_{n}.pt")
    check(f"commit of {n} row(s)", to_t(Sd).reshape(32, 128, 128), torch.exp(g[:, n - 1])[:, None, None] * S.double() + kd.double().transpose(1, 2) @ (Ud.double() * dc[:, :, None]), 1e-4 if n == 1 else 5e-3)
kv = gdn.GdnConv36(dev, nc); qkv = torch.randn(32, 8192); qkv[T:] = 0; hist = torch.zeros(32, 8192); hist[:3] = torch.randn(3, 8192).bfloat16().float(); w = [torch.randn(8192) * 0.3 for _ in range(4)]
co, Eo = f(torch.zeros(32, 8192), (1, 1, 32, 8192)), f(torch.zeros(32, 8192), (1, 1, 32, 8192))
kv(f(qkv, (1, 1, 32, 8192)), f(hist, (1, 1, 32, 8192)), [f(q, (1, 1, 1, 8192)) for q in w], co, Eo)
E = hist.double().clone(); E[3:] += qkv.double()[:29]; c = torch.zeros(32, 8192, dtype=torch.float64)
for k in range(4): c[:32 - k] += E[k:] * w[k].double()
check(f"conv on {len(kv.cores)} cores", to_t(co).reshape(32, 8192)[:T], torch.nn.functional.silu(c)[:T], 5e-3)
print("RESULT", "all passed" if not bad else f"{bad} failed", flush=True); os._exit(bad)
