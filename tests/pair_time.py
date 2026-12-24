"""Times on the card of the programs for a token and a draft (kgdn2, kattn2) against those for one token; random weights. usage: pair_time.py gdn|attn   (SIM=1: run once)"""
import sys, os, time, torch, ttnn
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "port")); what = sys.argv[1]; SIM = os.environ.get("SIM"); C = int(os.environ.get("CHIPS", 2)); torch.manual_seed(1)
from tt_qwen4.mesh import open_n300; from tt_qwen4.khc import HcStep; d = open_n300(C); rep = ttnn.ReplicateTensorToMesh(d); f32, b8, b16, TL, RM, DR = ttnn.float32, ttnn.bfloat8_b, ttnn.bfloat16, ttnn.TILE_LAYOUT, ttnn.ROW_MAJOR_LAYOUT, ttnn.DRAM_MEMORY_CONFIG
put = lambda t, dt=f32, lay=TL: ttnn.from_torch(t.contiguous(), dtype=dt, layout=lay, device=d, memory_config=DR, mesh_mapper=rep); r = lambda *s: torch.randn(*s) * 0.02
def timed(name, fn, reps=40, runs=5):
    fn(); fn(); ttnn.synchronize_device(d)
    if SIM: print("RAN", name, flush=True); return
    tid = ttnn.begin_trace_capture(d, cq_id=0); [fn() for _ in range(reps)]; ttnn.end_trace_capture(d, tid, cq_id=0); ts = []
    for _ in range(runs): t = time.perf_counter(); ttnn.execute_trace(d, tid, cq_id=0, blocking=True); ts.append((time.perf_counter() - t) / reps * 1e6)
    ttnn.release_trace(d, tid); print(f"TIME {name:50s} {sorted(ts)[runs // 2]:7.1f} us", flush=True)
moe = HcStep(d, 2).moe
if what == "gdn":
    from tt_qwen4.kgdns import GdnStep; from tt_qwen4.kgdn2 import GdnPair
    wi, wo, h, taps, S, S2, nw = put(r(1, 1, 2048, 6208), b8), put(r(1, 1, 2048, 2048), b8), put(r(1, 1, 32, 4096)), [put(r(1, 1, 32, 4096)) for _ in range(4)], put(r(1, 16, 128, 128)), put(r(1, 16, 128, 128)), put(torch.ones(1, 1, 32, 128))
    a, b, sel = GdnStep(d, moe), GdnPair(d, moe), GdnPair.new_sel(d); k = a.constants(d, [[-3.0] * 16] * C, [[-2.0] * 16] * C)
    timed("recurrent layer, one token", lambda: a(wi, wo, h, taps, S, nw, k)); timed("recurrent layer, token and draft", lambda: b(wi, wo, h, taps, S, S2, nw, k, sel))
else:
    from tt_qwen4.kattn import AttnStep; from tt_qwen4.kattn2 import AttnPair; from tt_qwen4.kqsa import QsaScore
    ctx = int(sys.argv[2]) if len(sys.argv) > 2 else 16384; nb = ctx // 4; wi, wo = put(r(1, 1, 2048, 5248), b8), put(r(1, 1, 2048, 2048), b8); tn = [put(torch.ones(1, 1, 1, n)) for n in (256, 256, 128, 128)]
    kd, vd = put(r(1, 1, 2080, 256), b16), put(r(1, 1, 2080, 256), b16); kc, vc = (put(torch.full((1, 1, nb, 272), 0x3f3f3f3f, dtype=torch.int32), ttnn.uint32, RM) for _ in range(2)); ring, bk = put(torch.randn(1, 1, 32, 128), b16), put(torch.randn(1, 1, nb, 128), b16)
    for T, cls in ((1, AttnStep), (2, AttnPair)):
        a, sc = cls(d, moe), QsaScore(d, T, nb, 512); ro, br, cur = put(torch.ones(1, 1, T, 768), lay=RM), put(torch.ones(1, 1, 32, 256), lay=RM), put(torch.arange(T, dtype=torch.int32) + ctx - 9, ttnn.int32, RM); q = torch.zeros(1, 1, 32, 32); vis = torch.arange(32) + ctx - 8.0; q[0, 0, :, 0], q[0, 0, :, 2], q[0, 0, :, 3] = vis, vis // 4, 2048 + vis % 4; tq = put(q, lay=RM)
        q[0, 0, :, 0] = 2000 + torch.arange(32); td = put(q, lay=RM); n = "one token" if T == 1 else "token and draft"; begin = lambda: a.begin(wi, tn, ro, br, cur, kd, vd, kc, vc, ring, bk); timed(f"attention, input part, {n}", begin); iq = begin()
        timed(f"attention, scores of {nb} blocks, {n}", lambda: sc(iq, bk, tq)); timed(f"attention, output part, dense, {n}", lambda: a.finish(wo, kd, vd, td)); timed(f"attention, output part, chosen blocks, {n}", lambda: a.finish(wo, kc, vc, tq, sc))
ttnn.synchronize_device(d); ttnn.close_mesh_device(d); (ttnn.set_fabric_config(ttnn.FabricConfig.DISABLED) if C > 1 else None); print("done", flush=True)
