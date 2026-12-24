"""A recurrent (Gated DeltaNet) layer for one token as one program on 64 cores: input projection, causal convolution, the 16 heads of this chip, the update
of the state and of the convolution's history, output projection. Kernels and the split of the work: kernels/gdns/common.hpp. Unlike kgdn.py there is no
separate commit: S and hist hold the new state as soon as the program has run. The result is packed, as from kouts.OutStep."""
from __future__ import annotations

import os
import struct

import torch
import ttnn

from .khc import CUT, _acc_args
from .kouts import PAGE, packed
from .mesh import worker_grid

KDIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "kernels", "gdns")


class GdnStep:
    dbg = ()                    # extra defines, for timing only: STAMPS

    def __init__(self, dev, inp, eps: float = 1e-6, eps_l2: float = 1e-6):
        """inp: HcStep.moe, the buffer where the step before leaves x (share=True)"""
        g = worker_grid(dev)
        assert g.x == 8 and g.y >= 8, (g.x, g.y)
        self.dev, self.inp = dev, inp
        self.grid = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(7, 7))])
        at = lambda c: [v for w in [dev.worker_core_from_logical_core(ttnn.CoreCoord(c % 8, c // 8))] for v in (w.x, w.y)]
        self.at = at(0) + at(63) + at(63) + [v for h in range(16) for v in at(h)]
        mc = lambda n: ttnn.MemoryConfig(ttnn.TensorMemoryLayout.HEIGHT_SHARDED, ttnn.BufferType.L1, ttnn.ShardSpec(self.grid, [n * 32, 32], ttnn.ShardOrientation.ROW_MAJOR))
        put = lambda t, n: ttnn.from_torch(t, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=mc(n), mesh_mapper=ttnn.ReplicateTensorToMesh(dev))
        self.z = put(torch.zeros(1, 1, 64 * 20 * 32, 32), 20)  # filled by other cores, the rest stays zero: q|k, v, z, alpha.. (4 tiles each), y of all heads (16 KB)
        self.one = put(torch.ones(1, 1, 64 * 32, 32), 1)
        self.y = packed(dev, 1)
        bits = lambda v: struct.unpack("<I", struct.pack("<f", v))[0]
        self.ct, self.loss = [bits(1 + CUT), bits((1 + CUT) / 128), bits(eps_l2), bits(eps)], bits(CUT)

    @staticmethod
    def constants(dev, dt, neg_a):
        """per chip: dt and -exp(A_log) of its 16 heads"""
        t = torch.stack([torch.tensor(list(a) + list(b), dtype=torch.float32) for a, b in zip(dt, neg_a)]).reshape(len(dt), 1, 1, 32)
        return ttnn.from_torch(t, dtype=ttnn.float32, layout=ttnn.ROW_MAJOR_LAYOUT, device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG, mesh_mapper=ttnn.ShardTensorToMesh(dev, dim=0))

    def __call__(self, w_in, w_out, hist, taps, S, nw, const):
        """w_in [1,1,2048,6208], w_out [1,1,2048,2048] BFP8; hist [1,1,32,4096] (rows 0..2: the inputs of the last 3 tokens), taps 4 x [1,1,1,4096],
        S [1,16,128,128], nw [1,1,1,128]: fp32 tiles in DRAM. hist and S are updated in place."""
        g, y, f32, b16 = self.grid, self.y, ttnn.float32, ttnn.bfloat16
        cb = lambda i, n, dt=f32, more=(): ttnn.CBDescriptor(total_size=n * PAGE[dt], core_ranges=g, format_descriptors=[
            ttnn.CBFormatDescriptor(buffer_index=k, data_format=dt, page_size=PAGE[dt]) for k in (i, *more)])
        def on(i, t, off, size, rows4=False):                  # a buffer that is on the cores already
            c = ttnn.cb_descriptor_from_sharded_tensor(i, t, off, size)
            if rows4:
                c.format_descriptors = [ttnn.CBFormatDescriptor(buffer_index=i, data_format=b16, page_size=256, tile=ttnn.TileDescriptor(4, 32))]
            return c
        cbs = [on(0, self.inp, 0, 16384, True), on(26, self.z, 65536, 16384, True), on(14, self.one, 0, 4096)] + [on(7 + i, self.z, 16384 * i, 16384) for i in range(4)]
        cbs += [cb(1, 32, w_in.dtype), cb(2, 64, w_out.dtype), cb(11, 16, more=(28,)), cb(25, 4, b16)]
        cbs += [cb(i, n) for i, n in ((3, 6), (4, 8), (5, 2), (6, 2), (12, 4), (13, 4), (15, 4), (16, 1), (17, 4), (18, 4), (19, 4), (20, 1), (21, 2), (22, 2), (23, 4), (24, 4), (27, 1), (29, 1))]
        ccfg = ttnn.ComputeConfigDescriptor(math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True)
        modes = [ttnn.UnpackToDestMode.Default] * 64
        for i in (3, 4, 7, 9, 10, 13, 16, 23, 28):
            modes[i] = ttnn.UnpackToDestMode.UnpackToDestFp32
        ccfg.unpack_to_dest_mode = ttnn._ttnn.program_descriptor.VectorUnpackToDestMode(modes)
        kd = lambda f, ct, cfg: ttnn.KernelDescriptor(kernel_source=f"{KDIR}/{f}.cpp", core_ranges=g, compile_time_args=ct, runtime_args=[], config=cfg,
                                                      defines=[("INP_FLOAT32", "1")] + list(self.dbg))
        ks = [kd("reader", _acc_args(w_in, w_out, hist, taps[0], S, nw), ttnn.ReaderConfigDescriptor()),
              kd("writer", _acc_args(hist, S, y, const) + [self.loss], ttnn.WriterConfigDescriptor()), kd("compute", self.ct, ccfg)]
        ks[0].common_runtime_args = [t.buffer_address() for t in (w_in, w_out, hist, *taps, S, nw)]
        ks[1].common_runtime_args = self.at + [t.buffer_address() for t in (hist, S, y, const)]
        sem = [ttnn.SemaphoreDescriptor(id=i, core_ranges=g, initial_value=0) for i in range(6)]
        ttnn.generic_op([self.inp, self.z, self.one, w_in, w_out, hist, *taps, S, nw, const, y], ttnn.ProgramDescriptor(kernels=ks, semaphores=sem, cbs=cbs))
        return y
