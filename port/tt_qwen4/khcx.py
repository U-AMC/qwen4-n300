"""Hyper-connections for passes of 5..32 rows: a write and the read that follows it as one program on 64 cores (khc.HcStep is the version for at most 4 rows,
khc.HcWrite + HcRead the separate programs with the same math). Kernels and the split of the work: kernels/hcx/common.hpp."""
from __future__ import annotations

import os
import struct

import torch
import ttnn

from .khc import CUT, _acc_args
from .mesh import worker_grid

KDIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "kernels", "hcx")
F32, B16, B8 = ttnn.float32, ttnn.bfloat16, ttnn.bfloat8_b
PAGE = {F32: 4096, B16: 2048, B8: 1088}
ADDERS = 7, 14, 21, 28, 35, 42, 49, 56, 24                       # kernels/hcx/common.hpp
bits = lambda v: struct.unpack("<I", struct.pack("<f", v))[0]


class HcWide:
    """R [1,4,32,H] fp32: tile column c in the memory of core c; cc [1,1,64*32,32] fp32: the inject logits, a copy on every core; x [1,1,32,H] fp32 in L1"""
    dbg = ()                    # extra defines, for timing only: STAMPS

    def __init__(self, dev, T: int, H: int = 2048, eps: float = 1e-6, fidelity=ttnn.MathFidelity.HiFi3):
        g = worker_grid(dev)
        assert 1 <= T <= 32 and H == 2048 and g.x == 8 and g.y >= 8, (T, H, g.x, g.y)
        self.dev, self.T, self.H, self.eps, self.fid = dev, T, H, eps, fidelity
        self.grid = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(7, 7))])
        at = lambda c: [v for w in [dev.worker_core_from_logical_core(ttnn.CoreCoord(c % 8, c // 8))] for v in (w.x, w.y)]
        self.at, self.adders = at(0) + at(63) + at(63), [v for c in ADDERS for v in at(c)]
        k = torch.zeros(9, 32, 32)                                        # see common.hpp: E_b, S_b, W
        for b in range(4):
            k[b, [b, 16 + b]], k[4 + b, b], k[8, b, b::4] = 1, 1, 1
        put = lambda t, dt, how, shard: ttnn.from_torch(t.contiguous(), dtype=dt, layout=ttnn.TILE_LAYOUT, device=dev, mesh_mapper=ttnn.ReplicateTensorToMesh(dev),
            memory_config=ttnn.MemoryConfig(how, ttnn.BufferType.L1, ttnn.ShardSpec(self.grid, shard, ttnn.ShardOrientation.ROW_MAJOR)))
        rows, cols = ttnn.TensorMemoryLayout.HEIGHT_SHARDED, ttnn.TensorMemoryLayout.WIDTH_SHARDED
        self.k = put(k.reshape(1, 1, -1, 32).repeat(1, 1, 64, 1), B16, rows, [9 * 32, 32])
        self.cc = put(torch.zeros(1, 1, 64 * 32, 32), F32, rows, [32, 32])
        self.R = put(torch.zeros(1, 4, 32, H), F32, cols, [4 * 32, 32])
        self.x = ttnn.from_torch(torch.zeros(1, 1, 32, H), dtype=F32, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=ttnn.L1_MEMORY_CONFIG, mesh_mapper=ttnn.ReplicateTensorToMesh(dev))

    def __call__(self, dnw, up, wfull, y=None, router=None, share=False):
        """y [1,1,32,H] fp32: the increment: first R += y * 2 sigmoid(cc), cc from the read before (rows >= T of y are ignored). Then the read with the weights
        dnw, up, wfull (khc.HcRead) -> x; the new inject logits -> cc (the final mixer has none)"""
        assert router is None and not share, "only khc.HcStep does this"
        g, DN, write, x = self.grid, dnw.shape[-1] // 32, y is not None, self.x
        NN = 3 if DN == 9 else 4
        cb = lambda i, n, dt=F32: ttnn.CBDescriptor(total_size=n * PAGE[dt], core_ranges=g, format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=i, data_format=dt, page_size=PAGE[dt])])
        cbs = [ttnn.cb_descriptor_from_sharded_tensor(i, t) for i, t in ((0, self.R), (1, self.R), (3, self.cc), (4, self.k))]
        cbs += [cb(i, n) for i, n in ((2, 1), (5, 4), (6, 1), (7, 8), (8, 1), (9, 1), (10, 4), (11, 4), (12, 4), (14, 2 * NN), (15, 64), (17, 1), (20, 1), (21, 1))]
        cbs += [cb(13, 4 * DN, dnw.dtype), cb(16, 1, B16), cb(18, 8, B16), cb(19, 32, up.dtype)] + ([cb(22, 1)] if self.dbg else [])
        ccfg = ttnn.ComputeConfigDescriptor(math_fidelity=self.fid, fp32_dest_acc_en=True)
        modes = [ttnn.UnpackToDestMode.Default] * 64
        for i in (0, 1, 2, 10, 12, 20):
            modes[i] = ttnn.UnpackToDestMode.UnpackToDestFp32
        ccfg.unpack_to_dest_mode = ttnn._ttnn.program_descriptor.VectorUnpackToDestMode(modes)
        df = [("TR", str(self.T)), ("DN", str(DN)), ("NN", str(NN))] + ([("WRITE", "1")] if write else []) + list(self.dbg)
        kd = lambda f, ct, cfg: ttnn.KernelDescriptor(kernel_source=f"{KDIR}/{f}.cpp", core_ranges=g, compile_time_args=ct, runtime_args=[], config=cfg, defines=df)
        ins = [wfull, dnw] + ([y] if write else [])
        # the squares and their sums are cut once each, 1 / rms once: together nothing is left to make up for; R / rms and the parts of d once each
        ks = [kd("reader", _acc_args(*ins), ttnn.ReaderConfigDescriptor()), kd("writer", _acc_args(up, x), ttnn.WriterConfigDescriptor()),
              kd("compute", [bits(2.0), bits(1 / self.H), bits(self.eps), bits(1 + 2 * CUT)], ccfg)]
        ks[0].common_runtime_args = [t.buffer_address() for t in ins]
        ks[1].common_runtime_args = self.at + [up.buffer_address(), x.buffer_address()] + self.adders
        sem = [ttnn.SemaphoreDescriptor(id=i, core_ranges=g, initial_value=0) for i in range(5)]
        ttnn.generic_op([self.R, self.cc, self.k, up, *ins, x], ttnn.ProgramDescriptor(kernels=ks, semaphores=sem, cbs=cbs))
        return x
