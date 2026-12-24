"""Whole passes of few rows, traced, dense and sparse: what checking drafts costs. usage: few_rows.py CTX ROWS..."""
import sys, os, time, torch, ttnn
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "port")); os.environ.setdefault("Q4_WEIGHTS", os.path.expanduser("~/llm-serve/ext/lottolabs/hf"))
from tt_qwen4.fast import Qwen4Fast
from tt_qwen4.mesh import open_n300
from tt_qwen4.source_n300 import ServerSource
ctx, rows = int(sys.argv[1]), [int(x) for x in sys.argv[2:]]; torch.set_num_threads(16); torch.set_grad_enabled(False); t0 = time.time(); dev = open_n300(2, trace_region_size=100 << 20)
try:
    m = Qwen4Fast(dev, ServerSource(), T=rows[0], max_ctx=ctx, verbose=False); ms = [m] + [m.sibling(t) for t in rows[1:]]; print(f"loaded after {time.time() - t0:.0f} s", flush=True)
    for x in ms: x.warm()
    for x in ms: x.capture(warm=False)
    v = ttnn.get_memory_view(dev, ttnn.BufferType.DRAM); print(f"DRAM a chip {v.total_bytes_allocated_per_bank * v.num_banks / 1e9:.2f} of {v.total_bytes_per_bank * v.num_banks / 1e9:.2f} GB, context {ctx}", flush=True)
    for x in ms:
        for flavour in ("pass", "pass_q", "commit"):
            ts = []
            for _ in range(11): t = time.perf_counter(); ttnn.execute_trace(dev, x.traces[flavour][0], cq_id=0, blocking=True); ts.append(time.perf_counter() - t)
            print(f"ROWS {x.T} {flavour:7s} {sorted(ts)[5] * 1e3:6.2f} ms", flush=True)
finally: ttnn.close_mesh_device(dev); ttnn.set_fabric_config(ttnn.FabricConfig.DISABLED)
print("done", flush=True)
