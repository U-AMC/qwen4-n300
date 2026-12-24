"""Provokes the multicast fault of Wormhole's network, the way the kernels did it before or with cast.hpp (tests/kernels/cast_stress.cpp). After a hang the card needs a reset
(tt-smi -r 0). usage: cast_stress.py old|safe SECONDS [MULTICASTS A PROGRAM]"""
import sys, os, time, threading, torch, ttnn
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "port")); mode, secs, rounds = sys.argv[1], float(sys.argv[2]), int((sys.argv[3:] + ["2000"])[0]); assert mode in ("old", "safe")
from tt_qwen4.mesh import open_n300
chips = int(os.environ.get("CHIPS", 2)); dev = open_n300(2) if chips == 2 else ttnn.open_mesh_device(ttnn.MeshShape(1, 1)); g = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(7, 7))])
at = lambda c: [v for w in [dev.worker_core_from_logical_core(ttnn.CoreCoord(c % 8, c // 8))] for v in (w.x, w.y)]; beat, runs, done = [time.time()], [0], [False]
def watch():
    while not done[0]:
        time.sleep(1)
        if time.time() - beat[0] > 20: print(f"HANG {mode} after {runs[0] * rounds} to {(runs[0] + 1) * rounds} multicasts of 128 KB a chip, {time.time() - t0 - 20:.0f} s", flush=True); print("exit 9", flush=True); os._exit(9)
t = ttnn.from_torch(torch.zeros(1, 1, 32, 32), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=ttnn.L1_MEMORY_CONFIG, mesh_mapper=ttnn.ReplicateTensorToMesh(dev))
cb = lambda i, n: ttnn.CBDescriptor(total_size=n, core_ranges=g, format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=i, data_format=ttnn.uint32, page_size=n)])
def once():
    k = ttnn.KernelDescriptor(kernel_source=os.path.join(os.path.dirname(os.path.abspath(__file__)), "kernels", "cast_stress.cpp"), core_ranges=g, compile_time_args=[], runtime_args=[], config=ttnn.WriterConfigDescriptor(),
                              defines=[("ROUNDS", str(rounds))] + ([("SAFE", "1")] if mode == "safe" else [])); k.common_runtime_args = at(0) + at(63) + at(63) + [v for c in range(64) for v in at(c)]
    ttnn.generic_op([t, t], ttnn.ProgramDescriptor(kernels=[k], semaphores=[ttnn.SemaphoreDescriptor(id=0, core_ranges=g, initial_value=0)], cbs=[cb(0, 131072), cb(1, 32768)])); ttnn.synchronize_device(dev)
beat[0] = t0 = time.time(); limit = threading.Thread(target=watch, daemon=True); (limit.start() if not os.environ.get("NOWATCH") else None)
while time.time() - t0 < secs or not runs[0]: once(); runs[0] += 1; beat[0] = time.time()
done[0] = True; print(f"PASS {mode}: {runs[0] * rounds} multicasts of 128 KB a chip without a hang, {(time.time() - t0) / runs[0] / rounds * 1e6:.1f} us each", flush=True)
ttnn.close_mesh_device(dev); (ttnn.set_fabric_config(ttnn.FabricConfig.DISABLED) if chips == 2 else None); print("done", flush=True)
