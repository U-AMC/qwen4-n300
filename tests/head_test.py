"""The output table as one program (khead.HeadStep) against torch. usage: head_test.py ROWS COLS   env CHIPS"""
import sys, os, time, torch, ttnn, numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "port")); t0 = time.time()
from tt_qwen4.khead import HeadStep, best_rows, logit_rows; from tt_qwen4.mesh import open_n300
T, N, C = int(sys.argv[1]), int(sys.argv[2]), int(os.environ.get("CHIPS", 1)); torch.manual_seed(3); d = open_n300(C); bad = 0; rep, each = ttnn.ReplicateTensorToMesh(d), ttnn.ShardTensorToMesh(d, dim=0)
W = torch.randn(C, 1, 2048, 32 * N) * 0.02; W[:, :, :, 7] = W[:, :, :, 5]; w = ttnn.from_torch(W, dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT, device=d, memory_config=ttnn.DRAM_MEMORY_CONFIG, mesh_mapper=each); Wq = ttnn.to_torch(ttnn.from_torch(W, dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT)).double()[:, 0]
mc = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.HEIGHT_SHARDED, ttnn.BufferType.L1, ttnn.ShardSpec(ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(7, 7))]), [160, 32], ttnn.ShardOrientation.ROW_MAJOR))
def xbuf(x):                   # as khc.HcStep leaves it: bf16 tiles of 4 rows, on every core
    f = torch.zeros(5, 1024, dtype=torch.int32); xs = torch.zeros(64, 2, 4, 16, dtype=torch.bfloat16); xs[:, :, :T] = x.bfloat16().reshape(T, 64, 2, 16).permute(1, 2, 0, 3); f[:4] = xs.reshape(-1).contiguous().view(torch.int16).view(torch.int32).reshape(4, 1024); fc = f.reshape(5, 4, 16, 16)
    t = torch.cat([torch.cat([fc[:, 0], fc[:, 1]], -1), torch.cat([fc[:, 2], fc[:, 3]], -1)], 1).contiguous().view(torch.float32); return ttnn.from_torch(t.reshape(1, 1, 160, 32).repeat(1, 1, 64, 1), dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, memory_config=mc, mesh_mapper=rep)
inp = ttnn.to_device(xbuf(torch.zeros(T, 2048)), d, memory_config=mc); h = HeadStep(d, T, inp, N)
for sign in (1, -1):
    x = torch.randn(T, 2048); x = x if sign > 0 else x * 1e-3 - Wq[0].mean(-1).float() * 500       # second: all logits negative
    ttnn.copy_host_to_device_tensor(xbuf(x), inp); h(w); want = torch.cat([x.bfloat16().double() @ Wq[i] for i in range(C)], -1); got = logit_rows(h.logits, T).double(); rel = float((got - want).norm() / want.norm()); ok = rel < 3e-3; bad += not ok
    print(f"[{time.time() - t0:5.1f}s] {'PASS' if ok else 'FAIL'} logits {tuple(got.shape)}: rel err {rel:.2e}, gain {float((got * want).sum() / (want * want).sum()):.5f}, {float((want < 0).double().mean()):.2f} negative", flush=True)
    for r, (v, i) in enumerate(best_rows(h.best, T, 32 * N)):
        g = got[r].reshape(C, -1); ev, ei = g.topk(32); okv = np.array_equal(np.sort(v), np.sort(ev.reshape(-1).numpy().astype(np.float32))) and all(float(got[r, int(b)]) == float(a) for a, b in zip(v, i)) and len(set(i.tolist())) == 32 * C and int(i[0]) == int(got[r].argmax()); bad += not okv
        print("PASS" if okv else "FAIL", f"row {r}: the 32 best of each chip; first {int(i[0])} {v[0]:.3f}, torch {int(got[r].argmax())} {float(got[r].max()):.3f}", flush=True)
print("RESULT", "all passed" if not bad else f"{bad} failed", flush=True); os._exit(bad)
