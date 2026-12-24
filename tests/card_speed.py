"""Real time of the ported kernels on the n300, traced, random weights. usage: card_speed.py [experts,sum,hc,gdn]   (needs the card; Q4_XSUM=fabric turns the link on)"""
import sys, os, time, torch, ttnn
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "port"))
from tt_qwen4 import khc, kgdn
from tt_qwen4.moe_n300 import RoutedExperts
what = (sys.argv[1] if len(sys.argv) > 1 else "sum,experts,hc,gdn").split(","); torch.manual_seed(0); torch.set_num_threads(16); t0 = time.time()
fabric = os.environ.get("Q4_XSUM") == "fabric"
if fabric: ttnn.set_fabric_config(ttnn.FabricConfig.FABRIC_1D)
dev = ttnn.open_mesh_device(ttnn.MeshShape(1, 2), trace_region_size=64 << 20); g = dev.compute_with_storage_grid_size()
print(f"[{time.time() - t0:5.1f}s] open, grid {g.x}x{g.y}, fabric {fabric}", flush=True)
DR, L1 = ttnn.DRAM_MEMORY_CONFIG, ttnn.L1_MEMORY_CONFIG
up = lambda t, dt=ttnn.float32, mc=DR: ttnn.from_torch(t.contiguous(), dtype=dt, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=mc, mesh_mapper=ttnn.ReplicateTensorToMesh(dev))
def timed(name, fn, reps=10, runs=5):
    try:
        fn(); ttnn.synchronize_device(dev); tid = ttnn.begin_trace_capture(dev, cq_id=0)
        for _ in range(reps): fn()
        ttnn.end_trace_capture(dev, tid, cq_id=0); ttnn.execute_trace(dev, tid, cq_id=0, blocking=True); ts = []
        for _ in range(runs):
            t = time.perf_counter(); ttnn.execute_trace(dev, tid, cq_id=0, blocking=True); ts.append((time.perf_counter() - t) / reps * 1e3)
        ttnn.release_trace(dev, tid); ts.sort(); print(f"TIME {name:46s} {ts[runs // 2]:7.3f} ms  (min {ts[0]:.3f} max {ts[-1]:.3f})", flush=True)
    except Exception as e: print(f"ERROR {name}: {str(e).splitlines()[0][:300]}", flush=True)
try:
    if "sum" in what and fabric:
        p = torch.randn(2, 1, 32, 2048); part = ttnn.from_torch(p, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=DR, mesh_mapper=ttnn.ShardTensorToMesh(dev, dim=0))
        def ar(**k): return ttnn.all_reduce(part, cluster_axis=1, topology=ttnn.Topology.Linear, **k)
        def ag(**k):        # exact: ttnn.add works in float32, all_reduce adds at lower precision. num_links=2 hung the card (2026-12-22)
            a = ttnn.all_gather(part, dim=1, cluster_axis=1, topology=ttnn.Topology.Linear, num_links=1, **k)
            return ttnn.add(ttnn.slice(a, [0, 0, 0, 0], [1, 1, 32, 2048]), ttnn.slice(a, [0, 1, 0, 0], [1, 2, 32, 2048]))
        for name, f in (("all_gather + add", ag), ("all_gather + add in L1", lambda: ag(memory_config=L1)), ("all_reduce", ar)):
            try:
                o = [ttnn.to_torch(t).reshape(32, 2048) for t in ttnn.get_device_tensors(f())]; e = max(float((q - p.sum(0)[0]).abs().max()) for q in o); print(f"{'PASS' if e < 1e-5 else 'FAIL'} cross-chip sum {name}: largest error {e:.1e}, chips agree {torch.equal(o[0], o[1])}", flush=True)
                timed("cross-chip sum: " + name, f)
            except Exception as e: print(f"ERROR {name}: {str(e).splitlines()[0][:300]}", flush=True)
    if "experts" in what:
        # the speed does not depend on the weight values, so one random expert fills every slot
        put = lambda t: ttnn.from_torch(t.contiguous(), dtype=ttnn.bfloat4_b, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=DR, mesh_mapper=ttnn.ReplicateTensorToMesh(dev))
        gu, dn = put((torch.randn(1, 1, 2048, 1024) * .02).expand(1, 128, 2048, 1024)), put((torch.randn(1, 1, 512, 2048) * .02).expand(1, 128, 512, 2048)); gs, ds = up(torch.randn(1, 1, 2048, 1024) * .02, ttnn.bfloat8_b), up(torch.randn(1, 1, 512, 2048) * .02, ttnn.bfloat8_b); y = up(torch.zeros(1, 1, 32, 2048)); x = torch.zeros(1, 1, 32, 2048); x[0, 0, 0] = torch.randn(2048); xb = up(x, ttnn.bfloat16)
        for fid in ("HiFi3", "HiFi2"):
            m = RoutedExperts(dev, max_active=9, fidelity=getattr(ttnn.MathFidelity, fid))
            for tag, hot in (("5 + 4", [1, 40, 77, 127, 128, 160, 200, 255]), ("9 + 0, worst", [3, 18, 33, 48, 63, 78, 93, 108])):
                lg = torch.zeros(1, 1, 32, 288); lg[0, 0, 0] = torch.randn(288); lg[0, 0, 0, hot] += 9; l = up(lg)
                if fid == "HiFi3" and tag[0] == "5": timed("route", lambda: m.route(l, 1))
                m.route(l, 1); timed(f"experts {fid}, {tag}", lambda: m.experts(xb, gu, dn, gs, ds, y))
    if "hc" in what:
        R = torch.zeros(1, 4, 32, 2048); R[:, :, 0] = torch.randn(4, 2048); tR, o = up(R), up(R)
        h = khc.HcRead(dev, 9); dnw, wf = h.weights(torch.randn(4, 2048, 288) * .02, 0.25 + 0.1 * torch.randn(4, 2048)); a = (up(dnw, ttnn.bfloat16), up((torch.randn(1, 4, 256, 2048) * .05), ttnn.bfloat8_b), up(wf))
        timed("hyper-connection read", lambda: h(tR, *a)); w = khc.HcWrite(dev, 1); yy, cc = up(R[:, :1]), up(torch.zeros(1, 1, 32, 32)); timed("hyper-connection write", lambda: w(tR, yy, cc, o))
    if "gdn" in what:
        z = lambda *s: up(torch.zeros(*s)); conv, S0, zz, nw, ab = z(1, 1, 32, 8192), z(1, 32, 128, 128), z(1, 1, 32, 4096), up(torch.ones(1, 1, 1, 128)), z(1, 1, 32, 64); y, kn, U, go, E = z(1, 1, 32, 4096), z(1, 32, 32, 128), z(1, 32, 32, 128), z(1, 32, 32, 32), z(1, 1, 32, 8192)
        core, com, cv = kgdn.GdnCore36(dev, 1), kgdn.GdnCommit36(dev), kgdn.GdnConv36(dev); com.write_sel(1); ws = [up(torch.randn(1, 1, 1, 8192)) for _ in range(4)]
        c2, E2 = z(1, 1, 32, 8192), z(1, 1, 32, 8192); timed("recurrent: conv", lambda: cv(conv, E, ws, c2, E2)); timed("recurrent: core", lambda: core(conv, S0, zz, nw, y, kn, U, ab, [0.1] * 32, [-1.] * 32, go)); timed("recurrent: commit", lambda: com(S0, kn, U, go))
finally:
    ttnn.close_mesh_device(dev)
    if fabric: ttnn.set_fabric_config(ttnn.FabricConfig.DISABLED)
print("done", flush=True)
