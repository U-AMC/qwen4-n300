"""Times on the card of the programs for few rows: fused step with and without routing, experts, output projection, gathering the chips' parts; random
weights. usage: few_time.py ROWS...   (env SIM=1: only run each once, for the simulator; CHIPS)"""
import sys, os, time, struct, torch, ttnn
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "port"))
from tt_qwen4 import khc; from tt_qwen4.kmoes import MoeStep; from tt_qwen4.kouts import OutStep, packed; from tt_qwen4.mesh import open_n300, cross_chip_gather, cross_chip_sum
H, L1, DR, TL, SIM = 2048, ttnn.L1_MEMORY_CONFIG, ttnn.DRAM_MEMORY_CONFIG, ttnn.TILE_LAYOUT, os.environ.get("SIM"); C = int(os.environ.get("CHIPS", 2)); d = open_n300(C); torch.manual_seed(1); rep = ttnn.ReplicateTensorToMesh(d); PC = 256 // C
put = lambda t, dt=ttnn.float32, mc=DR: ttnn.from_torch(t.contiguous(), dtype=dt, layout=TL, device=d, memory_config=mc, mesh_mapper=rep)
def timed(name, fn, reps=40, runs=5):
    if SIM: fn(); fn(); ttnn.synchronize_device(d); print("RAN", name, flush=True); return
    fn(); fn(); ttnn.synchronize_device(d); tid = ttnn.begin_trace_capture(d, cq_id=0)
    for _ in range(reps): fn()
    ttnn.end_trace_capture(d, tid, cq_id=0); ts = []
    for _ in range(runs): t = time.perf_counter(); ttnn.execute_trace(d, tid, cq_id=0, blocking=True); ts.append((time.perf_counter() - t) / reps * 1e6)
    ttnn.release_trace(d, tid); print(f"TIME {name:62s} {sorted(ts)[runs // 2]:7.1f} us", flush=True)
def weights(DN):
    dn, wn, up = torch.randn(4, H, DN * 32) * 0.02, 0.25 + 0.1 * torch.randn(4, H), torch.randn(4, 256, H) * 0.05; dnw, wf = khc.HcRead.weights(dn, wn); return put(dnw, ttnn.bfloat8_b), put(up[None], ttnn.bfloat8_b), put(wf)
E_ = 12; w_ = lambda *sh: torch.randn(*sh) * 0.03; tw = [put(w_(1, E_, H, 1024), ttnn.bfloat4_b), put(w_(1, E_, 512, H), ttnn.bfloat4_b), put(w_(1, 1, H, 1024), ttnn.bfloat8_b), put(w_(1, 1, 512, H), ttnn.bfloat8_b)]
A, router, wo = weights(9), put(torch.randn(1, 1, H, 288) * 0.1), put(torch.randn(1, 1, H, H) * 0.02, ttnn.bfloat8_b); x32, x16 = (put(torch.randn(1, 1, 32, H), dt) for dt in (ttnn.float32, ttnn.bfloat16))
def setctl(s, T, slots):       # x and the choice of experts, as the routing leaves them (kernels/hcs/route.hpp)
    M = 8 * T + 1; w = [len(slots), T] + slots + [0] * (M - len(slots)) + [struct.unpack("<i", struct.pack("<f", .3))[0]] * (len(slots) * T); f = torch.zeros(5, 1024, dtype=torch.int32); f[4, :len(w)] = torch.tensor(w, dtype=torch.int32); xs = torch.zeros(64, 2, 4, 16, dtype=torch.bfloat16)
    xs[:, :, :T] = torch.randn(64, 2, T, 16).bfloat16(); f[:4] = xs.reshape(-1).view(torch.int16).view(torch.int32).reshape(4, 1024); fc = f.reshape(5, 4, 16, 16); t = torch.cat([torch.cat([fc[:, 0], fc[:, 1]], -1), torch.cat([fc[:, 2], fc[:, 3]], -1)], 1).contiguous().view(torch.float32)
    ttnn.copy_host_to_device_tensor(ttnn.from_torch(t.reshape(1, 1, 160, 32).repeat(1, 1, 64, 1), dtype=ttnn.float32, layout=TL, memory_config=s.moe.memory_config(), mesh_mapper=rep), s.moe)
NAMES = [["start", "gates in", "downs in"], ["start", "item 1 sent", "item 2 sent", "item 3 sent", "", "all h at COORD", "h here", "y ready"]] + [["start", "item 1", "item 2", "item 3", "", "h here", "y done"]] * 2
def stages(T, m, n):
    m.dbg = (("STAMPS", "1"),); go = lambda: m(*tw); go(); go(); ttnn.synchronize_device(d)
    if not SIM:
        tid = ttnn.begin_trace_capture(d, cq_id=0); go(); go(); ttnn.end_trace_capture(d, tid, cq_id=0); [ttnn.execute_trace(d, tid, cq_id=0, blocking=True) for _ in range(3)]; ttnn.release_trace(d, tid)
    a = ttnn.to_torch(ttnn.get_device_tensors(m.y)[0]).view(torch.int32)[0, 0, :16].reshape(16, 64, 32)[:, :, :16].permute(1, 0, 2).reshape(64, 4, 64).long(); t0 = int(a[:, 1, 0].min()); print(f"STAGE T={T}, {n} experts"); m.dbg = ()
    for k, who in enumerate(("reader", "writer", "unpack", "pack")):
        for i, nm in enumerate(NAMES[k]):
            v = (a[:, k, i] - t0) / 1e3; v = v[:max(0, n * 16 - 64 * (i - 1))] if "item" in nm else v[63:] if "COORD" in nm else v
            if nm and len(v): print(f"STAGE {who:7s}{nm:16s} first {float(v.min()):6.1f}  median {float(v.median()):6.1f}  last {float(v.max()):6.1f}", flush=True)
for T in map(int, sys.argv[1:] or ["1"]):
    s = khc.HcStep(d, T); m = MoeStep(d, T, s.moe); o = OutStep(d, T, 64); yall = packed(d, T, C); z = torch.zeros(1, 4, 32, H); z[:, :, :T] = torch.randn(1, 4, T, H); ttnn.copy(put(z), s.R); y = put(z[:, :1] * 0, mc=L1); part = packed(d, T); parts = packed(d, T, C); big = put(torch.zeros(1, 1, 32, H)); out = put(torch.zeros(1, 1, 32, H)); s(*A)
    timed(f"T={T} fused step, ordinary increment", lambda: s(*A, y)); timed(f"T={T} fused step, packed parts", lambda: s(*A, parts)); timed(f"T={T} fused step, packed parts, picks the experts", lambda: s(*A, parts, router=router))
    for n in (3, 5, 6, 9):
        setctl(s, T, list(range(n - 1)) + [PC]); timed(f"T={T} experts: {n - 1} + the shared one", lambda: m(*tw, pack=True))
        if n in (5, 9): stages(T, m, n)
    timed(f"T={T} output projection, fp32 heads", lambda: o(x32, wo)); timed(f"T={T} output projection, bf16 heads", lambda: o(x16, wo))
    if C > 1: timed(f"T={T} packed parts from chip to chip", lambda: cross_chip_gather(part, yall)); timed("sum of the chips' full tiles", lambda: cross_chip_sum(big, out))
ttnn.synchronize_device(d); ttnn.close_mesh_device(d)
if C > 1: ttnn.set_fabric_config(ttnn.FabricConfig.DISABLED)      # an exit without closing leaves messages for the next job
print("done", flush=True)
