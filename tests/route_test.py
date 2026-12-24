"""Routing of many rows: route_rows (a core per row + merge) must give the control row of route() bit for bit. usage: route_test.py ROWS   env CHIPS (2)"""
import sys, os, torch, ttnn
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "port"))
from tt_qwen4.moe_n300 import RoutedExperts
T = int(sys.argv[1]); chips = int(os.environ.get("CHIPS", 2)); d = ttnn.open_mesh_device(ttnn.MeshShape(1, chips)); m = RoutedExperts(d, max_active=9); torch.manual_seed(3); bad = 0
up = lambda t, dt, l=ttnn.TILE_LAYOUT: ttnn.from_torch(t, dtype=dt, layout=l, device=d, memory_config=ttnn.DRAM_MEMORY_CONFIG, mesh_mapper=ttnn.ReplicateTensorToMesh(d))
host = lambda: [ttnn.to_torch(t).long().reshape(-1) & 0xFFFFFFFF for t in ttnn.get_device_tensors(m.ctl)]
for name in ("random", "one chip", "ties"):
    lg = torch.randn(1, 1, 32, 288)
    if name == "one chip": lg[..., 128:256] -= 20
    if name == "ties": lg = (lg * 2).round() / 2
    x = up(lg, ttnn.float32); m.route(x, T); a = host()
    for nv in (T, max(1, T // 3)):
        m.route_rows(x, T, up(torch.full((1, 1, 1, 8), nv, dtype=torch.int32), ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT)); b = host(); m.route(x, nv); c = host(); ok = True
        for p, q, s in zip(a, b, c):
            n = int(q[0]); e = 258 + nv * 20; ok &= n == int(s[0]) and torch.equal(q[2:2 + n], s[2:2 + n]) and torch.equal(q[258:e], s[258:e]) and bool((q[258 + nv * 20: 258 + T * 20: 2] == 0xFFFFFFFF).all()) and int(q[1]) == T
            if nv == T: ok &= n == int(p[0]) and torch.equal(q[258:e], p[258:e])
        bad += not ok; print("PASS" if ok else "FAIL", f"{name}: {T} rows, {nv} real, experts per chip {[int(q[0]) for q in b]}", flush=True)
print("RESULT", "all passed" if not bad else f"{bad} failed", flush=True); os._exit(bad)
