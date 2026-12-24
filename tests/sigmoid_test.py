"""ttnn's sigmoid, exp and reciprocal on fp32 against torch, on many numbers: is any single result far off?   usage: sigmoid_test.py MILLIONS [VALUE...]"""
import sys, time, torch, ttnn
t0 = time.time(); M = float(sys.argv[1]); d = ttnn.open_mesh_device(ttnn.MeshShape(1, 1)); torch.manual_seed(3)
side = int((M * 2 ** 20) ** .5) // 32 * 32; ck = ttnn.init_device_compute_kernel_config(d.arch(), math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True, math_approx_mode=False)
for nm, x in (("gates: normal, scale 2", torch.randn(1, 1, side, side) * 2), ("small: normal, scale 0.3", torch.randn(1, 1, side, side) * .3), ("bf16 numbers, scale 4", (torch.randn(1, 1, side, side) * 4).bfloat16().float())):
    if len(sys.argv) > 2: x[0, 0, 0, : len(sys.argv) - 2] = torch.tensor([float(v) for v in sys.argv[2:]])
    t = ttnn.from_torch(x, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=d)
    for fn, f, g in (("sigmoid", lambda t: ttnn.sigmoid(t), torch.sigmoid), ("exp", lambda t: ttnn.exp(t), torch.exp), ("reciprocal", lambda t: ttnn.reciprocal(t), lambda v: 1 / v)):
        y = ttnn.to_torch(f(t)).double(); w = g(x.double()); e = ((y - w) / w).abs(); e[~torch.isfinite(y)] = 9; e[x == 0] = 0; bad = e > 1e-3; i = bad.nonzero()
        print(f"[{time.time() - t0:5.1f}s] {nm:26s} {fn:10s} of {x.numel()}: worst rel err {float(e.max()):.2e}, more than 0.1 % off: {int(bad.sum())}", *(f"| x={float(x[tuple(k)]):+.9g} ({x[tuple(k)].view(torch.int32).item() & 0xFFFFFFFF:#010x}) gives {float(y[tuple(k)]):.6g}, right is {float(w[tuple(k)]):.6g}" for k in i[:4]), flush=True)
    if len(sys.argv) > 2: print("   given values:", [(v, float(a)) for v, a in zip(sys.argv[2:], ttnn.to_torch(ttnn.sigmoid(t))[0, 0, 0])], flush=True)
ttnn.close_mesh_device(d); print("done", flush=True)
