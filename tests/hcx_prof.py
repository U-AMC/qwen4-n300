"""Time of the wide hyper-connection step (khcx.HcWide) on the card and, with time stamps in its kernels, of its steps. Random data. usage: hcx_prof.py [ROWS]"""
import sys, os, time, torch, ttnn
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "port")); T = int((sys.argv[1:] + ["23"])[0]); H, LR = 2048, 256
from tt_qwen4 import khc; from tt_qwen4.khcx import ADDERS, HcWide; from tt_qwen4.mesh import open_n300
torch.manual_seed(1); dev = open_n300(2, trace_region_size=60 << 20)
put = lambda t, dt=ttnn.float32, mc=ttnn.DRAM_MEMORY_CONFIG: ttnn.from_torch(t.contiguous(), dtype=dt, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=mc, mesh_mapper=ttnn.ReplicateTensorToMesh(dev))
def timed(name, fn, reps=20, runs=7):
    fn(); fn(); ttnn.synchronize_device(dev); tid = ttnn.begin_trace_capture(dev, cq_id=0); [fn() for _ in range(reps)]; ttnn.end_trace_capture(dev, tid, cq_id=0); ts = []
    for _ in range(runs): t = time.perf_counter(); ttnn.execute_trace(dev, tid, cq_id=0, blocking=True); ts.append((time.perf_counter() - t) / reps * 1e3)
    ttnn.release_trace(dev, tid); print(f"TIME {name:60s} {sorted(ts)[runs // 2]:7.3f} ms", flush=True)
try:
    s = HcWide(dev, T); R = torch.randn(1, 4, 32, H); R[:, :, T:] = 0; ttnn.copy(put(R), s.R)
    dnw, wf = khc.HcRead.weights(torch.randn(4, H, 288) * 0.02, 0.25 + 0.1 * torch.randn(4, H)); a = put(dnw, ttnn.bfloat8_b), put(torch.randn(1, 4, LR, H) * 0.05, ttnn.bfloat8_b), put(wf)
    y = put(torch.randn(1, 1, 32, H) * 0.01, mc=ttnn.L1_MEMORY_CONFIG); timed("read alone", lambda: s(*a)); timed("write + read", lambda: s(*a, y)); s.dbg = [("STAMPS", "1")]
    for _ in range(3): s(*a, y)
    u = ttnn.to_torch(ttnn.get_device_tensors(s.x)[0])[0, 0]                             # tile c of x = the stamps of core c, 4 kernels x 64 words, in tile order
    u = torch.stack([torch.cat([u[f // 2 * 16:f // 2 * 16 + 16, 32 * c + f % 2 * 16:32 * c + f % 2 * 16 + 16].reshape(-1) for f in range(4)])[:256] for c in range(64)])
    u = u.contiguous().view(torch.int32).to(torch.int64).reshape(64, 4, 64) & 0xFFFFFFFF; t0 = min(int(u[:, k, 0].min()) for k in range(4))
    names = [(0, 1, "reader: the increment is here"), (0, 2, "reader: norm and down weights are here"), (2, 0, "math: set up"), (2, 1, "math: starts on the increment"), (3, 2, "math: R updated, sums of squares"),
             (1, 1, "writer: sums sent"), (0, 3, "reader: 1 / rms is here"), (2, 3, "math: starts to normalize"), (1, 2, "writer: up weights are here"), (3, 4, "math: normalized"), (3, 5, "math: down products"), (1, 3, "writer: down products sent"),
             (0, 4, "reader: all parts are here (9 cores)"), (3, 7, "math: lo is here"), (0, 5, "reader: lo is here"), (3, 8, "math: x done"), (1, 5, "writer: x ready to leave")]
    print("STEP (microseconds from the first core's start)              first   mean   last core")
    for k, i, nm in names:
        v = [float(u[c, k, i] - t0) / 1000 for c in (ADDERS if "9 cores" in nm else range(64))]; print(f"STEP {nm:55s} {min(v):7.1f} {sum(v) / len(v):6.1f} {max(v):6.1f}", flush=True)
finally: ttnn.close_mesh_device(dev); ttnn.set_fabric_config(ttnn.FabricConfig.DISABLED)
