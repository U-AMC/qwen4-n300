"""Time on the card of the output table (khead.HeadStep) at its real size, random weights. usage: head_time.py ROWS..."""
import sys, os, time, torch, ttnn
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "port")); from tt_qwen4.mesh import open_n300; from tt_qwen4.khead import HeadStep, best_rows, logit_rows; from tt_qwen4.khc import HcStep
d = open_n300(2); N = 3880; b = torch.randn(1, 1, 2048, 32 * 388) * 0.02; w = ttnn.from_torch(b.repeat(1, 1, 1, 10), dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT, device=d, memory_config=ttnn.DRAM_MEMORY_CONFIG, mesh_mapper=ttnn.ReplicateTensorToMesh(d))
for T in map(int, sys.argv[1:] or ["2"]):
    s = HcStep(d, T); h = HeadStep(d, T, s.moe, N); h(w); h(w); ttnn.synchronize_device(d); tid = ttnn.begin_trace_capture(d, cq_id=0); [h(w) for _ in range(10)]; ttnn.end_trace_capture(d, tid, cq_id=0); ts = []
    for _ in range(7): t = time.perf_counter(); ttnn.execute_trace(d, tid, cq_id=0, blocking=True); ts.append((time.perf_counter() - t) * 100)
    ttnn.release_trace(d, tid); m = sorted(ts)[3]; print(f"TIME output table, {T} rows: {m:.3f} ms = {N * 64 * 1088 / m / 1e6:.0f} GB/s", flush=True)
    for name, fn in (("32 best of each row", lambda: best_rows(h.best, T, 32 * N)), ("all logits", lambda: logit_rows(h.logits, T))):
        fn(); ts = []
        for _ in range(9): t = time.perf_counter(); fn(); ts.append((time.perf_counter() - t) * 1e3)
        print(f"TIME to the host, {name}: {sorted(ts)[4]:.3f} ms", flush=True)
ttnn.synchronize_device(d); ttnn.close_mesh_device(d); ttnn.set_fabric_config(ttnn.FabricConfig.DISABLED); print("done")
