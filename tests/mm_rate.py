"""How often a Wormhole fp32-dest matmul returns a badly wrong element. usage: mm_rate.py FIDELITY SEED [fp16]"""
import sys, os, torch, ttnn
fid, seed = sys.argv[1], int(sys.argv[2]); fp32 = len(sys.argv) < 4; dev = ttnn.open_mesh_device(ttnn.MeshShape(1, 1)); torch.manual_seed(seed)
f = lambda t: ttnn.from_torch(t, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=dev)
cfg = ttnn.init_device_compute_kernel_config(dev.arch(), math_fidelity=getattr(ttnn.MathFidelity, fid), math_approx_mode=False, fp32_dest_acc_en=fp32, packer_l1_acc=False)
n = tot = 0; ex = []
for k in range(4):
    a, b = torch.randn(1, 64, 128, 32) * 0.1, torch.randn(1, 64, 32, 128)
    o = ttnn.to_torch(ttnn.matmul(f(a), f(b), dtype=ttnn.float32, compute_kernel_config=cfg)).double(); r = a.double() @ b.double(); d = (o - r).abs()
    m = d > 0.015; n += int(m.sum()); tot += d.numel(); ex += [(round(float(x), 6), round(float(y), 6)) for x, y in zip(o[m][:3], r[m][:3])]
print(f"RESULT {dev.arch()} {fid} fp32_dest={fp32} seed {seed}: {n} of {tot} elements off by > 0.015 (typical size {float(r.std()):.3f}); (got, right): {ex[:6]}", flush=True); os._exit(0)
