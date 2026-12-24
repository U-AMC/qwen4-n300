"""kple.PleConv against torch over several passes, drafts kept or taken back at random. usage: ple_test.py [PASSES]   one chip"""
import sys, os, time, torch, ttnn
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "port")); t0 = time.time()
from tt_qwen4.kple import PleConv; from tt_qwen4.kgdn2 import GdnPair; from tt_qwen4.mesh import open_n300
d = open_n300(1); torch.manual_seed(2); put = lambda t: ttnn.from_torch(t.contiguous(), dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=d, memory_config=ttnn.DRAM_MEMORY_CONFIG); bad = 0; H = 2048
W = torch.randn(4, 4, H) * .5; w = [put(W[k].reshape(1, 4, 1, H)) for k in range(4)]; h = torch.zeros(4, 32, H); h[:, :9] = torch.randn(4, 9, H); hist = put(h[None]); past = h[:, :9].clone(); sel, p, off = GdnPair.new_sel(d), PleConv(d), 0
for n in range(int(sys.argv[1]) if len(sys.argv) > 1 else 5):
    R, g, m = torch.zeros(1, 4, 32, H), torch.zeros(1, 4, 32, H), torch.randn(1, 4, 32, H); R[:, :, :2], g[:, :, :2] = torch.randn(4, 2, H), torch.randn(4, 2, H)
    ttnn.copy_host_to_device_tensor(ttnn.from_torch(torch.tensor([[[[7, off] + [0] * 6]]], dtype=torch.int32), dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT), sel); tR = put(R); o = ttnn.to_torch(p(tR, put(g), put(m), hist, w, sel, tR))[0]
    E = torch.cat([past, m[0, :, :2]], 1); conv = sum(E[:, 3 * k: 3 * k + 2].double() * W[k][:, None].double() for k in range(4)); want = R[0, :, :2].double() + g[0, :, :2].double() + torch.nn.functional.silu(conv)
    rel = float((o[:, :2].double() - want).norm() / want.norm()); ok = rel < 1e-5 and float(o[:, 2:].abs().max()) == 0 and torch.equal(ttnn.to_torch(hist)[0, :, :11], E); bad += not ok; off = int(torch.randint(1, 3, (1,))); past = E[:, off: off + 9]
    print(f"[{time.time() - t0:4.1f}s] {'PASS' if ok else 'FAIL'} pass {n}: rel err {rel:.1e}, other rows zero {float(o[:, 2:].abs().max()) == 0}, history exact {torch.equal(ttnn.to_torch(hist)[0, :, :11], E)}; next keeps {off}", flush=True)
print("RESULT", "all passed" if not bad else f"{bad} failed", flush=True); os._exit(bad)
