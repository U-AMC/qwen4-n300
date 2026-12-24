"""Routed experts on simulated Wormhole against torch. usage: moe_test.py CHIPS CORES ROWS [FIDELITY] [case,case]   env WIDE=1: kmoew.MoeWide"""
import sys, time, os, torch, ttnn
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "port"))
from tt_qwen4.moe_n300 import RoutedExperts, H, F, NE
chips, cores, T = map(int, sys.argv[1:4]); t0 = time.time()
def log(*a): print(f"[{time.time() - t0:5.1f}s]", *a, flush=True)
torch.manual_seed(7); torch.set_num_threads(16)
d = ttnn.open_mesh_device(ttnn.MeshShape(1, chips))
fid = sys.argv[4] if len(sys.argv) > 4 else "HiFi3"
m = RoutedExperts(d, max_active=8 * T + 1, max_cores=cores, fidelity=getattr(ttnn.MathFidelity, fid), chunk=int(os.environ.get("CHUNK", 8)), kc=int(os.environ.get("KC", 4)))
wide = None
if os.environ.get("WIDE"): from tt_qwen4.kmoew import MoeWide; wide = MoeWide(d, m.hbuf)      # the one-program version for many rows
log("chips", chips, "cores A", len(m.cores_a), "cores B", len(m.cores_b), "tiles/core B", m.nq)
s = 0.02
gate, up = (torch.randn(NE, F, H) * s for _ in range(2)); down = torch.randn(NE, H, F) * s
sh = (torch.randn(F, H) * s, torch.randn(F, H) * s, torch.randn(H, F) * s)
gu, dn, gs, ds = m.load(gate, up, down, sh); log("weights loaded", gu.shape, dn.shape)
def q4(w, dt=ttnn.bfloat4_b):  # what BFP4 (shared expert: BFP8) storage does to one expert's matrix, in the stored orientation
    return ttnn.to_torch(ttnn.from_torch(w.transpose(-1, -2)[None, None].contiguous(), dtype=dt, layout=ttnn.TILE_LAYOUT)).float()[0, 0]
cache = {}
def ex(e):
    if e not in cache:
        g, u, dd = sh if e == NE else (gate[e], up[e], down[e])
        dt = ttnn.bfloat8_b if e == NE else ttnn.bfloat4_b; gu_ = q4(torch.cat([g, u], 0), dt); cache[e] = (gu_[:, :F], gu_[:, F:], q4(dd, dt))
    return cache[e]
def golden(x, lg, swap=False):
    y = torch.zeros(T, H, dtype=torch.float64); picks = []
    for r in range(T):
        v, i = torch.sort(lg[r, :NE], descending=True, stable=True); v, i = v[:8], i[:8].tolist(); w = torch.softmax(v.double(), 0)
        picks.append((i, w))
        if swap: i = i[:7] + [int(torch.sort(lg[r, :NE], descending=True, stable=True)[1][8])]
        for e, we in list(zip(i, w)) + [(NE, torch.sigmoid(lg[r, NE].double()))]:
            g, u, dd = (q.double() for q in ex(e)); xx = x[r].double()
            y[r] += we * ((torch.nn.functional.silu(xx @ g) * (xx @ u)) @ dd)
    return y, picks
def up_(t, dt): return ttnn.from_torch(t[None, None], dtype=dt, layout=ttnn.TILE_LAYOUT, device=d, memory_config=ttnn.DRAM_MEMORY_CONFIG, mesh_mapper=ttnn.ReplicateTensorToMesh(d))
y = m._zeros((1, 1, 32, H), ttnn.float32, ttnn.DRAM_MEMORY_CONFIG)
def case(name):
    lg = torch.randn(T, 288); hot = {"all_chip0": range(3, 120, 15), "all_chip1": range(130, 250, 15), "split44": [1, 40, 77, 127, 128, 160, 200, 255]}.get(name)
    if hot:
        for r in range(T): lg[r, [(h // 128) * 128 + (h + r) % 128 for h in hot]] += 9
    if name == "near_tie":  # 12 candidates 2e-5 apart around 6.0: identical in bfloat16, distinct in float32
        for r in range(T): lg[r, torch.randperm(NE)[:12]] = 6.0 + torch.arange(12) * 2e-5
    return lg
bad = 0
for name in (sys.argv[5].split(",") if len(sys.argv) > 5 else ("random", "all_chip0", "all_chip1", "split44", "near_tie")):
    lg = case(name); x = torch.randn(T, H)
    pad = lambda a: torch.cat([a, torch.zeros(32 - T, a.shape[1])])
    m.route(up_(pad(lg), ttnn.float32), T); xb = up_(pad(x), ttnn.bfloat16); wide(xb, m.ctl, gu, dn, gs, ds, y) if wide else m.experts(xb, gu, dn, gs, ds, y)
    parts = ttnn.to_torch(y, mesh_composer=ttnn.ConcatMeshToTensor(d, dim=0)).double()[:, 0]
    ctl = ttnn.to_torch(m.ctl, mesh_composer=ttnn.ConcatMeshToTensor(d, dim=0))[:, 0, 0].long() & 0xFFFFFFFF
    out = parts.sum(0)[:T]; xq = ttnn.to_torch(ttnn.get_device_tensors(xb)[0]).float()[0, 0, :T]
    g, picks = golden(xq, lg); wrong, _ = golden(xq, lg, swap=True)
    ok_r = True; werr = 0.
    for r in range(T):
        got = {}
        for c in range(chips):
            for i in range(10):
                j, wb = ctl[c, 258 + r * 20 + 2 * i].item(), ctl[c, 258 + r * 20 + 2 * i + 1].item()
                if j != 0xFFFFFFFF:
                    slot = ctl[c, 2 + j].item(); e = NE if slot == m.per_chip else c * m.per_chip + slot
                    ok_r &= e not in got; got[e] = torch.tensor([wb], dtype=torch.int64).to(torch.int32).view(torch.float32).item()
        want = dict(zip(*[picks[r][0], picks[r][1].tolist()])); want[NE] = torch.sigmoid(lg[r, NE].double()).item()
        ok_r &= set(got) == set(want)
        if ok_r: werr = max(werr, max(abs(got[e] - want[e]) for e in want))
    rel = lambda a, b: float((a - b).norm() / b.norm())
    pcc = float(torch.corrcoef(torch.stack([out.flatten(), g.flatten()]))[0, 1])
    gain = float((out * g).sum() / (g * g).sum()); resid = rel(out / gain, g)
    e1, e2 = rel(out, g), rel(out, wrong); good = ok_r and werr < 1e-5 and e1 < 0.02 and e2 > 3 * e1; bad += not good
    log(f"{'PASS' if good else 'FAIL'} {name:9s} routing exact {ok_r} weight err {werr:.1e} | rel err {e1:.4f} gain {gain:.4f} rest {resid:.4f} pcc {pcc:.6f} | control, 1 wrong expert: {e2:.3f} | experts per chip {ctl[:, 0].tolist()}")
print("RESULT", "all passed" if not bad else f"{bad} failed", flush=True); os._exit(bad)  # skips the simulator's slow teardown
