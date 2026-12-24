"""The fused hyper-connection step (khc.HcStep; more than 4 rows: khcx.HcWide) against torch, and against HcWrite + HcRead. usage: hcs_test.py ROWS"""
import sys, os, time, torch, ttnn
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "port")); t0 = time.time()
from tt_qwen4 import khc
T = int(sys.argv[1]); torch.manual_seed(3); H, LR = 2048, 256; L1, DR = ttnn.L1_MEMORY_CONFIG, ttnn.DRAM_MEMORY_CONFIG; bad = 0
d = ttnn.open_mesh_device(ttnn.MeshShape(1, int(os.environ.get("CHIPS", 1)))); up_ = lambda t, dt=ttnn.float32, mc=DR: ttnn.from_torch(t.contiguous(), dtype=dt, layout=ttnn.TILE_LAYOUT, device=d, memory_config=mc)
def to_t(t):
    global bad; o = [ttnn.to_torch(q) for q in ttnn.get_device_tensors(t)]
    if any(not torch.equal(o[0], q) for q in o[1:]): bad += 1; print("FAIL chips disagree", flush=True)
    return o[0]
def check(name, out, g, lim):
    global bad; out, g = out.double(), g.double(); rel = float((out - g).norm() / g.norm()); gain = float((out * g).sum() / (g * g).sum()); ok = rel < lim and bool(torch.isfinite(out).all()); bad += not ok
    print(f"[{time.time() - t0:5.1f}s] {'PASS' if ok else 'FAIL'} {name:34s} rel err {rel:.2e} (limit {lim:.0e}) gain {gain:.5f}", flush=True)
q = lambda t, dt: ttnn.to_torch(ttnn.from_torch(t.contiguous(), dtype=dt, layout=ttnn.TILE_LAYOUT)).double()
def every(cc):
    global bad; o = to_t(cc).reshape(64, 32, 32); ok = all(torch.equal(o[0], q) for q in o) and float(o[:, T:].abs().max()) == 0; bad += not ok; print("PASS" if ok else "FAIL", "the same inject logits on all 64 cores, unused rows clear", flush=True)
def weights(DN):
    down, wn, up = torch.randn(4, H, DN * 32) * 0.02, 0.25 + 0.1 * torch.randn(4, H), torch.randn(4, LR, H) * 0.05; dnw, wf = khc.HcRead.weights(down, wn)
    return (up_(dnw, ttnn.bfloat8_b), up_(up[None], ttnn.bfloat8_b), up_(wf)), (q(dnw, ttnn.bfloat8_b)[0], q(up[None], ttnn.bfloat8_b)[0], wn.double())
def read(R, w):
    dn, up, wn = w; inv = 1 / torch.sqrt((R ** 2).mean(-1, keepdim=True) + 1e-6); dd = ((R * inv) @ dn).sum(0); lo = torch.nn.functional.silu(dd[:, :LR]); return (torch.sigmoid(lo[None] @ up) * R * inv * wn[:, None]).sum(0), dd[:, LR:]
R = torch.randn(4, 32, H) * torch.tensor([0.5, 2., 8., 30.])[:, None, None] * (1 + torch.arange(32)[None, :, None]); R[:, T:] = 0; (A, a), (B, b), (C, c) = weights(9), weights(9), weights(8)
from tt_qwen4.khcx import HcWide
WIDE = T > 4; s = HcWide(d, T) if WIDE else khc.HcStep(d, T); tR, x, cc = s.R, s.x, s.cc; ttnn.copy(up_(R[None]), tR); Rd = R[:, :T].double(); refR = up_(R[None]); rd, wr = {n: khc.HcRead(d, n) for n in (8, 9)}, khc.HcWrite(d, T)
s(*A); gx, gc = read(Rd, a); check("first read: x", to_t(x)[0, 0, :T], gx, 5e-3); check("first read: inject logits", to_t(cc)[0, 0, :T], gc, 5e-3); every(cc); ox, oc = rd[9](refR, *A); check("  HcRead: x", to_t(ox)[0, 0, :T], gx, 5e-3); check("  HcRead: inject logits", to_t(oc)[0, 0, :T], gc, 5e-3); pc = to_t(cc)
for name, W, w in (("write + read", B, b), ("write + read again", A, a), ("write + final mixer", C, c)):
    y = torch.randn(32, H) * 3; ty = up_(y[None, None], mc=L1); nr = Rd + y[None, :T].double() * 2 * torch.sigmoid((pc[0, 0, :T, :4] + pc[0, 0, :T, 16:20]).double()).T[:, :, None]; last = W is C        # the logits the card itself used
    s(*W, ty); o = to_t(tR)[0]; check(name + ": increment", o[:, :T].double() - Rd, nr - Rd, 5e-3); gx, gc = read(nr, w); z = to_t(x)[0, 0]; check(name + ": x", z[:T], gx, 5e-3); left = float(z[T:].abs().max()) + float(o[:, T:].abs().max()); bad += left != 0
    r0 = to_t(refR)[0].double()[:, :T]; out = up_(torch.zeros(1, 4, 32, H)); wr(refR, up_(y[None, None]), up_(pc[:, :, :32]), out); refR = out; err = lambda got, base: float((got[:, :T].double() - (base + nr - Rd)).norm() / nr.norm()); en, eo = err(o, Rd), err(to_t(refR)[0], r0); same = en <= eo if WIDE else torch.equal(to_t(refR)[0], o); bad += not same; print('PASS' if same else 'FAIL', name + ": residual " + ("error against exact math %.2e, HcWrite's %.2e" % (en, eo) if WIDE else "bit for bit as from HcWrite"), flush=True); ox, oc = rd[8 if last else 9](refR, *W); check("  HcWrite + HcRead: x", to_t(ox)[0, 0, :T], gx, 5e-3)
    if not last: pc = to_t(cc); check(name + ": inject logits", pc[0, 0, :T], gc, 5e-3); every(cc)
    print("     unused rows clear:", left == 0, flush=True); Rd = o[:, :T].double()
print("RESULT", "all passed" if not bad else f"{bad} failed", flush=True); os._exit(bad)
