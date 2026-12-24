"""How often does a matrix product that sums up in fp32 registers miss by a power of two?   ttnn.matmul against torch, one chip.   usage: slip_test.py [REPEATS]"""
import sys, time, torch, ttnn
t0 = time.time(); R = int((sys.argv[1:] or ["4"])[0]); d = ttnn.open_mesh_device(ttnn.MeshShape(1, 1)); torch.manual_seed(5); f32, b16, b8 = ttnn.float32, ttnn.bfloat16, ttnn.bfloat8_b; N = 2048
up = lambda t, dt: ttnn.from_torch(t[None, None], dtype=dt, layout=ttnn.TILE_LAYOUT, device=d)
def cfg(f, acc, l1): return ttnn.init_device_compute_kernel_config(d.arch(), math_fidelity=f, fp32_dest_acc_en=acc, packer_l1_acc=l1, math_approx_mode=False)
F = ttnn.MathFidelity; cases = [("HiFi4, sum in fp32 registers", cfg(F.HiFi4, True, False), f32), ("HiFi3, sum in fp32 registers", cfg(F.HiFi3, True, False), f32)]
try:
    for nm, ck, out in cases:
        n = big = 0; ex = []; rms = 0.
        for r in range(R):
            a, b = torch.randn(N, N).bfloat16(), torch.randn(N, N).bfloat16(); y = ttnn.to_torch(ttnn.matmul(up(a, b16), up(b, b16), dtype=out, compute_kernel_config=ck))[0, 0].double(); w = a.double() @ b.double()
            e = y - w; s = float(w.std()); bad = (e.abs() > .05 * s); rms += float((e[~bad] / s).pow(2).mean()) / R; n += e.numel(); big += int(bad.sum()); ex += [(round(float(w[tuple(i)]), 2), round(float(e[tuple(i)]), 3)) for i in bad.nonzero()[: 6 - len(ex)]]
        print(f"[{time.time() - t0:5.1f}s] SLIP {nm:30s} rms error without them {rms ** .5:.1e} of a typical result; more than 5 % off: {big} of {n / 1e6:.1f} M = 1 in {n // max(big, 1)}; (right, error): {ex}", flush=True)
finally: ttnn.close_mesh_device(d)
print("done", flush=True)
