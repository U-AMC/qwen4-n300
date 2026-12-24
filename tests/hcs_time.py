"""Time of the fused hyper-connection step (khc.HcStep) and of its parts on the card, with random weights. usage: hcs_time.py ROWS..."""
import sys, os, time, torch, ttnn
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "port"))
from tt_qwen4 import khc; from tt_qwen4.mesh import open_n300
H = 2048; L1, DR = ttnn.L1_MEMORY_CONFIG, ttnn.DRAM_MEMORY_CONFIG; d = open_n300(int(os.environ.get("CHIPS", 2))); torch.manual_seed(1)
up_ = lambda t, dt=ttnn.float32, mc=DR: ttnn.from_torch(t.contiguous(), dtype=dt, layout=ttnn.TILE_LAYOUT, device=d, memory_config=mc, mesh_mapper=ttnn.ReplicateTensorToMesh(d))
def timed(name, fn, reps=50, runs=5):
    if os.environ.get('SIM'): fn(); fn(); ttnn.synchronize_device(d); print('RAN', name, flush=True); return                 # the simulator has no traces and no real times
    fn(); fn(); ttnn.synchronize_device(d); tid = ttnn.begin_trace_capture(d, cq_id=0)
    for _ in range(reps): fn()
    ttnn.end_trace_capture(d, tid, cq_id=0); ts = []
    for _ in range(runs): t = time.perf_counter(); ttnn.execute_trace(d, tid, cq_id=0, blocking=True); ts.append((time.perf_counter() - t) / reps * 1e6)
    ttnn.release_trace(d, tid); print(f"TIME {name:50s} {sorted(ts)[runs // 2]:7.1f} us", flush=True)
down, wn, u = torch.randn(4, H, 288) * 0.02, 0.25 + 0.1 * torch.randn(4, H), torch.randn(1, 4, 256, H) * 0.05; dn, wf = khc.HcRead.weights(down, wn)
W = {n: (up_(dn, a), up_(u, b), up_(wf)) for n, a, b in (("bf16 down", ttnn.bfloat16, ttnn.bfloat8_b), ("BFP8 down", ttnn.bfloat8_b, ttnn.bfloat8_b))}; WL = tuple(up_(t, dt, L1) for t, dt in ((dn, ttnn.bfloat16), (u, ttnn.bfloat8_b), (wf, ttnn.float32)))
NAMES = [["start", "increment in", "down group 0 in", "down group 1 in", "down group 2 in", "up 0 in", "up 1 in", "up 2 in", "up 3 in"],
         ["start", "buffers cleared", "sums ready", "sums sent", "1/rms here", "partial d ready", "partial d sent", "(adders) all parts here", "own sending done", "lo here", "x ready"]] + [
         ["start", "set up", "constants here", "gate of the write", "times y", "R + y, squares", "row sums", "(before 1/rms)", "1/rms here", "Rn", "down", "(before lo)", "lo here", "up 0-1", "up 2-3"]] * 2
def stages(T, s, w, y):
    """clock of every stage, us after the first core started; also the time from the end of one step to the start of the next on the same core"""
    xs = [up_(torch.zeros(1, 1, 32, H), mc=L1) for _ in range(3)]; s.dbg = (("STAMPS", "1"),); go = lambda: [s(*w, y, x) for x in xs]; go(); ttnn.synchronize_device(d)
    if not os.environ.get("SIM"):
        tid = ttnn.begin_trace_capture(d, cq_id=0); go(); ttnn.end_trace_capture(d, tid, cq_id=0); [ttnn.execute_trace(d, tid, cq_id=0, blocking=True) for _ in range(3)]; ttnn.release_trace(d, tid)
    q = [ttnn.to_torch(ttnn.get_device_tensors(x)[0]).view(torch.int32)[0, 0, :16].reshape(16, 64, 32)[:, :, :16].permute(1, 0, 2).reshape(64, 4, 64).long() for x in xs]; a, b = q[1], q[2]
    t0 = int(a[:, 1, 0].min()); print(f"STAGE T={T}: one step to the next {(int(b[:, 1, 0].min()) - t0) / 1e3:.1f} us; last x ready -> next start {(int(b[:, 1, 0].min()) - int(a[:, 1, 10].max())) / 1e3:.1f} us")
    for k, who in enumerate(("reader", "writer", "unpack", "pack")):
        for i, n in enumerate(NAMES[k]):
            v = (a[:, k, i] - t0) / 1e3; v = v[:9] if "adders" in n else v; print(f"STAGE {who:7s}{n:26s} first {float(v.min()):6.1f}  median {float(v.median()):6.1f}  last {float(v.max()):6.1f}  core 0 {float(v[0]):6.1f}  core 63 {float(v[-1]):6.1f}")
    s.dbg = ()
for T in map(int, sys.argv[1:] or ["1"]):
    s = khc.HcStep(d, T); z = torch.zeros(1, 4, 32, H); z[:, :, :T] = torch.randn(1, 4, T, H); y = up_(z[:, :1] * 0, mc=L1); ttnn.copy(up_(z), s.R)
    for n, w in list(W.items())[:0 if os.environ.get("STAGES") else 2]:
        for tag, dbg in (("", ()), (", no matmuls", (("SKIP_MATH", "1"),)), (", no weight reads", (("SKIP_READ", "1"),)), (", neither", (("SKIP_READ", "1"), ("SKIP_MATH", "1"))), (", no waiting for other cores", (("SKIP_WAIT", "1"),)), (", none of the three", (("SKIP_READ", "1"), ("SKIP_MATH", "1"), ("SKIP_WAIT", "1")))):
            s.dbg = dbg; timed(f"T={T} write + read, {n}{tag}", lambda: s(*w, y))
    stages(T, s, W["bf16 down"], y)
    s.dbg = (); timed(f"T={T} write + read, weights in L1", lambda: s(*WL, y)); timed(f"T={T} read alone, bf16 down", lambda: s(*W["bf16 down"]))
print("done", flush=True); os._exit(0)
