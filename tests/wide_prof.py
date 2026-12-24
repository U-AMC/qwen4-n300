"""Time of the wide attention program on the card and, with time stamps in its kernels, of its steps. Random data, lists as long as a real text's.
usage: wide_prof.py [ROWS] [POSITIONS]"""
import sys, os, time, torch, ttnn
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "port")); T, S = (int(a) for a in (sys.argv[1:] + ["23", "65536"][len(sys.argv) - 1:])); pos = min(6300, S - 40)
from tt_qwen4.kattnw import AttnWide; from tt_qwen4.mesh import open_n300; from tt_qwen4.kqsa import QsaScore; from tt_qwen4.kkv import page_words
torch.manual_seed(1); dev = open_n300(2, trace_region_size=60 << 20); TL, RM = ttnn.TILE_LAYOUT, ttnn.ROW_MAJOR_LAYOUT; f32, b16 = ttnn.float32, ttnn.bfloat16
put = lambda t, dt=f32, lay=TL: ttnn.from_torch(t, dtype=dt, layout=lay, device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG, mesh_mapper=ttnn.ReplicateTensorToMesh(dev))
def timed(name, fn, reps=10, runs=5):
    fn(); fn(); ttnn.synchronize_device(dev); tid = ttnn.begin_trace_capture(dev, cq_id=0); [fn() for _ in range(reps)]; ttnn.end_trace_capture(dev, tid, cq_id=0); ts = []
    for _ in range(runs): t = time.perf_counter(); ttnn.execute_trace(dev, tid, cq_id=0, blocking=True); ts.append((time.perf_counter() - t) / reps * 1e3)
    ttnn.release_trace(dev, tid); print(f"TIME {name:60s} {sorted(ts)[runs // 2]:7.3f} ms", flush=True)
try:
    vis = torch.tensor([pos + r + 1 if r < T else 1 for r in range(32)]); cb = vis // 4; qc = torch.zeros(1, 1, 32, 32); qc[0, 0, :, 0], qc[0, 0, :, 2], qc[0, 0, :, 3] = vis, cb, 4 * cb.clamp(max=512) + vis % 4; tq = put(qc, lay=RM)
    kc, vc = (put(torch.zeros(1, 1, S // 4, page_words(256), dtype=torch.int32), ttnn.uint32, RM) for _ in range(2)); score = QsaScore(dev, T, S // 4, 512); wide = AttnWide(dev, T, score, 512)
    bk = put(torch.randn(1, 1, S // 4, 128), b16); iq = torch.zeros(1, 4, 32, 128); iq[:, :, :T] = torch.randn(1, 4, T, 128); iq = put(iq); q, g = put(torch.randn(1, 1, 8 * T, 256), b16, RM), put(torch.randn(1, 1, 8 * T, 256), f32, RM)
    timed("scores and short lists", lambda: score(iq, bk, tq)); L = score(iq, bk, tq); o = ttnn.to_torch(ttnn.get_device_tensors(L)[0]).reshape(T, score.P, -1); print("entries in a row's lists:", int(o[0, :, 0].sum()), int(o[T - 1, :, 0].sum()), flush=True)
    timed("choice, keys, attention, gate", lambda: wide(q, g, kc, vc, tq, L)); wide.dbg = [("STAMPS", "1")]
    for _ in range(3): wide(q, g, kc, vc, tq, L)
    u = ttnn.to_torch(ttnn.get_device_tensors(g)[0])[0, 0, :64].contiguous().view(torch.int32).to(torch.int64).reshape(64, 4, 64) & 0xFFFFFFFF; t0 = u[:, 0, 0].min(); us = lambda v: float(v - t0) / 1000
    names = {(0, 2): "reader: blocks chosen (homes)", (0, 3): "reader: first block numbers are here", (0, 4): "reader: all keys read", (1, 1): "writer: all values read", (1, 2): "writer: parts sent", (1, 3): "writer: all parts here (homes)", (1, 4): "writer: done",
             (2, 1): "math: first segment's weights", (2, 2): "math: first segment's values are here", (2, 3): "math: first segment done", (2, 6): "math: second segment done", (2, 7): "math: parts are here (homes)", (2, 8): "math: homes done"}
    homes = sorted({r * 64 // T for r in range(T)}); print("STEP (microseconds from the first core's start)              first   mean   last core")
    for (k, i), nm in names.items():
        c = homes if "homes" in nm else [c for c in range(64) if u[c, k, i] >= t0 and u[c, k, i] - t0 < 5e6]; v = [us(u[x, k, i]) for x in c]
        if v: print(f"STEP {nm:55s} {min(v):7.0f} {sum(v) / len(v):6.0f} {max(v):6.0f}   ({len(v)} cores)", flush=True)
finally: ttnn.close_mesh_device(dev); ttnn.set_fabric_config(ttnn.FabricConfig.DISABLED)
