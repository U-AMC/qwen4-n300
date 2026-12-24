"""The routed experts of a pass of 5..32 rows as one program on 64 cores, in place of RoutedExperts.experts (moe_n300.py), which makes the control row and holds
the weights. Kernels and the split of the work: kernels/moew/common.hpp. On two chips each runs the experts it holds; the caller adds the two outputs."""
from __future__ import annotations

import os

import torch
import ttnn

from .khc import _acc_args
from .mesh import worker_grid

KDIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "kernels", "moew")
PAGE = {ttnn.float32: 4096, ttnn.bfloat16: 2048, ttnn.bfloat8_b: 1088, ttnn.bfloat4_b: 576, ttnn.uint32: 4096}


class MoeWide:
    dbg = ()                    # extra defines, for timing only: STAMPS

    def __init__(self, dev, hbuf, fidelity=ttnn.MathFidelity.HiFi3):
        """hbuf: bf16 tiles in L1, spread over the cores, 16 for every expert a chip can meet in a pass (RoutedExperts.hbuf)"""
        g = worker_grid(dev)
        assert g.x == 8 and g.y >= 8, (g.x, g.y)
        self.dev, self.hbuf, self.fid = dev, hbuf, fidelity
        self.grid = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(7, 7))])
        at = lambda x, y: [v for w in [dev.worker_core_from_logical_core(ttnn.CoreCoord(x, y))] for v in (w.x, w.y)]
        self.at = at(0, 0) + at(7, 7) + at(7, 7)
        mc = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.HEIGHT_SHARDED, ttnn.BufferType.L1, ttnn.ShardSpec(self.grid, [32, 32], ttnn.ShardOrientation.ROW_MAJOR))
        self.cnt = ttnn.from_torch(torch.zeros(1, 1, 64 * 32, 32), dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=mc,
                                   mesh_mapper=ttnn.ReplicateTensorToMesh(dev))

    def __call__(self, x, ctl, gu, dn, gs, ds, y):
        """x bf16 TILE [1,1,32,2048], ctl: the control row -> y fp32 TILE, same shape: this chip's part of the output"""
        g, b16, b8, b4, f32 = self.grid, ttnn.bfloat16, ttnn.bfloat8_b, ttnn.bfloat4_b, ttnn.float32
        cb = lambda i, n, dt: ttnn.CBDescriptor(total_size=n * PAGE[dt], core_ranges=g, format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=i, data_format=dt, page_size=PAGE[dt])])
        cbs = [cb(*a) for a in ((0, 64, b16), (1, 64, b4), (2, 64, b4), (3, 2, f32), (4, 1, ttnn.uint32), (5, 64, b4), (6, 16, b8), (7, 2, b16), (8, 3 * 64, b16),
                                (9, 32, b8), (10, 32, b8), (11, 1, f32), (12, 1, f32))]
        ccfg = ttnn.ComputeConfigDescriptor(math_fidelity=self.fid, fp32_dest_acc_en=True)
        modes = [ttnn.UnpackToDestMode.Default] * 64
        modes[3] = ttnn.UnpackToDestMode.UnpackToDestFp32
        ccfg.unpack_to_dest_mode = ttnn._ttnn.program_descriptor.VectorUnpackToDestMode(modes)
        df = [("PER_CHIP", str(256 // self.dev.get_num_devices()))] + list(self.dbg)
        kd = lambda f, ct, cfg: ttnn.KernelDescriptor(kernel_source=f"{KDIR}/{f}.cpp", core_ranges=g, compile_time_args=ct, runtime_args=[], config=cfg, defines=df)
        r, w = (x, ctl, gu, dn, gs, ds), (gu, gs, self.hbuf, y)
        ks = [kd("reader", _acc_args(*r), ttnn.ReaderConfigDescriptor()), kd("writer", _acc_args(*w), ttnn.WriterConfigDescriptor()), kd("compute", [], ccfg)]
        ks[0].common_runtime_args = self.at + [t.buffer_address() for t in r]
        ks[1].common_runtime_args = self.at + [t.buffer_address() for t in (*w, self.cnt)]
        sem = [ttnn.SemaphoreDescriptor(id=i, core_ranges=g, initial_value=0) for i in range(4)]
        ttnn.generic_op([x, ctl, gu, dn, gs, ds, self.hbuf, self.cnt, y], ttnn.ProgramDescriptor(kernels=ks, semaphores=sem, cbs=cbs))
        return y
