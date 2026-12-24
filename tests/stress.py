"""Repeats one program of the prompt reader on the card until it hangs or the time is up. A hang is reported after 15 s without progress; the card then needs a reset
(tt-smi -r 0). Random data; also compares the output at the end with the first one. usage: stress.py hcx|moew|pair SECONDS [ROWS]   pair: hcx, moew in turn"""
import sys, os, time, threading, torch, ttnn
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "port")); what, secs, T = sys.argv[1], float(sys.argv[2]), int((sys.argv[3:] + ["23"])[0]); H, LR = 2048, 256
from tt_qwen4 import khc; from tt_qwen4.khcx import HcWide; from tt_qwen4.kmoew import MoeWide; from tt_qwen4.moe_n300 import RoutedExperts, F, NE; from tt_qwen4.mesh import open_n300
torch.manual_seed(1); torch.set_num_threads(16); dev = open_n300(2, trace_region_size=60 << 20); beat, runs, done = [time.time()], [0], [False]
def watch():
    while not done[0]:
        time.sleep(1)
        if time.time() - beat[0] > 15: print(f"HANG {what} after {runs[0]} to {runs[0] + reps} runs a chip", flush=True); print("exit 9", flush=True); os._exit(9)
put = lambda t, dt=ttnn.float32, mc=ttnn.DRAM_MEMORY_CONFIG: ttnn.from_torch(t.contiguous(), dtype=dt, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=mc, mesh_mapper=ttnn.ReplicateTensorToMesh(dev))
host = lambda t: torch.stack([ttnn.to_torch(p) for p in ttnn.get_device_tensors(t)]); steps, outs = [], []; reps = 100 if what != "moew" else 30
if what in ("hcx", "pair"):
    s = HcWide(dev, T); R = torch.randn(1, 4, 32, H); R[:, :, T:] = 0; R0 = put(R); dnw, wf = khc.HcRead.weights(torch.randn(4, H, 288) * 0.02, 0.25 + 0.1 * torch.randn(4, H))
    a = put(dnw, ttnn.bfloat8_b), put(torch.randn(1, 4, LR, H) * 0.05, ttnn.bfloat8_b), put(wf); yy = put(torch.randn(1, 1, 32, H) * 0.01, mc=ttnn.L1_MEMORY_CONFIG); ttnn.copy(R0, s.R)
    steps.append(lambda: s(*a, yy)); outs.append(lambda: s.x)
if what in ("moew", "pair"):
    m = RoutedExperts(dev, max_active=8 * T + 1, max_cores=64); w = MoeWide(dev, m.hbuf); r = lambda *k: torch.randn(*k) * 0.02
    W = m.load(r(NE, F, H), r(NE, F, H), r(NE, H, F), (r(F, H), r(F, H), r(H, F))); lg = torch.randn(T, 288); pad = lambda t: torch.cat([t, torch.zeros(32 - T, t.shape[1])])[None, None]
    m.route(put(pad(lg)), T); xb = put(pad(torch.randn(T, H)), ttnn.bfloat16); y = m._zeros((1, 1, 32, H), ttnn.float32, ttnn.DRAM_MEMORY_CONFIG); steps.append(lambda: w(xb, m.ctl, *W, y)); outs.append(lambda: y)
def once(): [f() for f in steps]
def fresh():                                                # the hyper-connection step changes R: start from the same values
    if what != "moew": ttnn.copy(R0, s.R); ttnn.copy(cc0, s.cc)
if what != "moew": cc0 = ttnn.clone(s.cc)
fresh(); once(); fresh(); once(); first = [host(o()) for o in outs]; ttnn.synchronize_device(dev); tid = ttnn.begin_trace_capture(dev, cq_id=0); [once() for _ in range(reps)]; ttnn.end_trace_capture(dev, tid, cq_id=0)
beat[0] = t0 = time.time(); threading.Thread(target=watch, daemon=True).start()
while time.time() - t0 < secs:
    fresh(); ttnn.execute_trace(dev, tid, cq_id=0, blocking=True); runs[0] += reps; beat[0] = time.time()
el = time.time() - t0; fresh(); once(); same = all(torch.equal(host(o()), f) for o, f in zip(outs, first)); done[0] = True
print(f"{'PASS' if same else 'FAIL'} no hang in {runs[0]} runs a chip, {el / runs[0] * 1e6:.0f} us each; output {'the same bits as' if same else 'DIFFERENT from'} the first", flush=True)
ttnn.release_trace(dev, tid); ttnn.close_mesh_device(dev); ttnn.set_fabric_config(ttnn.FabricConfig.DISABLED)
