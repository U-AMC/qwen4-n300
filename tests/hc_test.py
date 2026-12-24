"""Hyper-connection read and write on simulated Wormhole against torch. usage: hc_test.py ref|ours CORES ROWS"""
import sys, os, time, torch, ttnn
Q = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
which, cores, T = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]); t0 = time.time()
sys.path.insert(0, os.path.join(Q, "ref/p100a/tt_qwen4" if which == "ref" else "port"))
if which == "ref": import khc as hc
else: from tt_qwen4 import khc as hc
torch.manual_seed(3); H, LR = 2048, 256
d = ttnn.open_mesh_device(ttnn.MeshShape(1, NCH := int(os.environ.get("CHIPS", 1)))); kw = {} if which == "ref" else dict(max_cores=cores)
up_ = lambda t, dt: ttnn.from_torch(t.contiguous(), dtype=dt, layout=ttnn.TILE_LAYOUT, device=d, memory_config=ttnn.DRAM_MEMORY_CONFIG)
bad = 0
def to_t(t):
    global bad
    o = [ttnn.to_torch(q) for q in ttnn.get_device_tensors(t)]
    if any(not torch.equal(o[0], q) for q in o[1:]): bad += 1; print("FAIL chips disagree", flush=True)
    return o[0]
def check(name, out, g, lim):
    global bad
    out, g = out.double(), g.double(); rel = float((out - g).norm() / g.norm()); gain = float((out * g).sum() / (g * g).sum()); ok = rel < lim and bool(torch.isfinite(out).all()); bad += not ok
    print(f"[{time.time() - t0:5.1f}s] {'PASS' if ok else 'FAIL'} {name:14s} rel err {rel:.2e} (limit {lim:.0e}) gain {gain:.5f}", flush=True)
for DN, tag in ((LR // 32 + 1, "with inject"), (LR // 32, "final mixer")):
    down, wn, up = torch.randn(4, H, DN * 32) * 0.02, 0.25 + 0.1 * torch.randn(4, H), torch.randn(4, LR, H) * 0.05
    R = torch.randn(4, 32, H) * torch.tensor([0.5, 2., 8., 30.])[:, None, None]; R[:, T:] = 0
    rd = hc.HcRead(d, DN, **kw); dnw, wf = rd.weights(down, wn)
    tR, tup = up_(R[None], ttnn.float32), up_(up[None], ttnn.bfloat8_b)
    x, cc = rd(tR, up_(dnw, ttnn.bfloat16), tup, up_(wf, ttnn.float32))
    q = lambda t, dt: ttnn.to_torch(ttnn.from_torch(t.contiguous(), dtype=dt, layout=ttnn.TILE_LAYOUT)).double()
    dn_, up8, Rd = q(dnw, ttnn.bfloat16)[0], q(up[None], ttnn.bfloat8_b)[0], R[:, :T].double()
    inv = 1 / torch.sqrt((Rd ** 2).mean(-1, keepdim=True) + 1e-6)
    dd = ((Rd * inv) @ dn_).sum(0); lo = torch.nn.functional.silu(dd[:, :LR])
    gx = (torch.sigmoid(lo[None] @ up8) * Rd * inv * wn.double()[:, None]).sum(0)
    check(f"read x, {tag}", to_t(x)[0, 0, :T], gx, 5e-3)
    if cc is not None:
        c = to_t(cc)[0, 0, :T]; check("read inject", c, dd[:, LR:], 5e-3)
y, cl = torch.randn(32, H), torch.randn(32, 32) * 2; y[T:] = 0; cl[T:] = 0
w = hc.HcWrite(d, T, **kw); out = up_(torch.full((1, 4, 32, H), 7.), ttnn.float32)
w(tR, up_(y[None, None], ttnn.float32), up_(cl[None, None], ttnn.float32), out); o = to_t(out)[0]
gate = cl[:T, :4].double() + (0 if which == "ref" else cl[:T, 16:20].double())            # ours: the gate's logits come in two parts, added up by the program
gw = R[:, :T].double() + y[None, :T].double() * 2 * torch.sigmoid(gate).T[:, :, None]
check("write", o[:, :T], gw, 1e-4); inc = gw - R[:, :T].double(); check("write increment", o[:, :T].double() - R[:, :T].double(), inc, 5e-3)
z = float(o[:, T:].abs().max()); bad += z != 0; print("unused rows cleared:", z == 0)
print("RESULT", "all passed" if not bad else f"{bad} failed", flush=True); os._exit(bad)
