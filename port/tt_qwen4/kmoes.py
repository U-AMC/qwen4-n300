"""The routed experts of a pass of at most 4 rows as one program on 64 cores. khc.HcStep(router=...) comes right before: it leaves x and the choice of
experts on every core, so nothing is read by all cores from the same place. Kernels and the split of the work: kernels/moes/common.hpp.
On two chips each runs the experts it holds; the caller adds the two outputs."""
from __future__ import annotations

import os

import torch
import ttnn

from .khc import _acc_args
from .kouts import packed
from .mesh import worker_grid

KDIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "kernels", "moes")


class MoeStep:
    dbg = ()                    # extra defines, for timing only: SKIP_MATH, SKIP_READ, STAMPS

    def __init__(self, dev, T: int, inp, fidelity=ttnn.MathFidelity.HiFi3):
        """inp: HcStep.moe, the buffer with x and the control words"""
        g = worker_grid(dev)
        assert 1 <= T <= 4 and g.x == 8 and g.y >= 8, (T, g.x, g.y)
        self.dev, self.T, self.inp, self.fid, self.most = dev, T, inp, fidelity, 8 * T + 1
        self.grid = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(7, 7))])
        at = lambda x, y: [v for w in [dev.worker_core_from_logical_core(ttnn.CoreCoord(x, y))] for v in (w.x, w.y)]
        self.at = at(0, 0) + at(7, 7) + at(7, 7)
        mc = lambda n: ttnn.MemoryConfig(ttnn.TensorMemoryLayout.HEIGHT_SHARDED, ttnn.BufferType.L1, ttnn.ShardSpec(self.grid, [n * 32, 32], ttnn.ShardOrientation.ROW_MAJOR))
        put = lambda t, m: ttnn.from_torch(t, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=m, mesh_mapper=ttnn.ReplicateTensorToMesh(dev))
        n = self.most                                          # h: 16 tiles of 4 rows in bf16 (4 KB) an expert, on every core; zero in the unused rows
        self.hs = put(torch.zeros(1, 1, 64 * n * 32, 32), mc(n))
        self.y, self.yp = put(torch.zeros(1, 1, 32, 2048), ttnn.L1_MEMORY_CONFIG), packed(dev, T)

    def __call__(self, gu, dn, gs, ds, pack=False):
        """gate|up [1, experts, 2048, 1024] and down [1, experts, 512, 2048] BFP4, the same two of the shared expert BFP8 -> y [1,1,32,2048] fp32 in L1:
        this chip's part; its rows >= T mean nothing. pack: only the rows in use (kernels/packed.hpp)"""
        g, y, T = self.grid, self.yp if pack else self.y, self.T
        page = {ttnn.float32: 4096, ttnn.bfloat16: 2048, ttnn.bfloat8_b: 1088, ttnn.bfloat4_b: 576}
        df = [("PR", str(T)), ("PER_CHIP", str(256 // self.dev.get_num_devices()))] + ([("PACKED", "1")] if pack else []) + list(self.dbg)
        cb = lambda i, n, dt: ttnn.CBDescriptor(total_size=n * page[dt], core_ranges=g, format_descriptors=[
            ttnn.CBFormatDescriptor(buffer_index=i, data_format=dt, page_size=page[dt])])
        def rows4(i, t, size):                                 # a buffer that is on the cores already, as tiles of 4 rows
            c = ttnn.cb_descriptor_from_sharded_tensor(i, t, 0, size)
            c.format_descriptors = [ttnn.CBFormatDescriptor(buffer_index=i, data_format=ttnn.bfloat16, page_size=256, tile=ttnn.TileDescriptor(4, 32))]
            return c
        b4, b8 = ttnn.bfloat4_b, ttnn.bfloat8_b
        cbs = [rows4(0, self.inp, 64 * 256), rows4(6, self.hs, self.most * 16 * 256), cb(1, 32, b4), cb(2, 32, b4), cb(9, 32, b8), cb(10, 32, b8),
               cb(4, 16 * min(self.most, 9), b4), cb(5, 16, b8), cb(3, 2, ttnn.float32), cb(7, 2, ttnn.bfloat16), cb(8, 1, ttnn.float32), cb(11, 1, ttnn.float32)]
        ccfg = ttnn.ComputeConfigDescriptor(math_fidelity=self.fid, fp32_dest_acc_en=True)
        modes = [ttnn.UnpackToDestMode.Default] * 64
        modes[3] = ttnn.UnpackToDestMode.UnpackToDestFp32
        ccfg.unpack_to_dest_mode = ttnn._ttnn.program_descriptor.VectorUnpackToDestMode(modes)
        kd = lambda f, ct, cfg: ttnn.KernelDescriptor(kernel_source=f"{KDIR}/{f}.cpp", core_ranges=g, compile_time_args=ct, runtime_args=[], config=cfg, defines=df)
        ks = [kd("reader", _acc_args(gu, dn, gs, ds), ttnn.ReaderConfigDescriptor()), kd("writer", _acc_args(gu, gs, y), ttnn.WriterConfigDescriptor()),
              kd("compute", [], ccfg)]
        ctl = self.inp.buffer_address() + 64 * 256
        ks[0].common_runtime_args = [ctl] + [t.buffer_address() for t in (gu, dn, gs, ds)]
        ks[1].common_runtime_args = [ctl] + self.at + [t.buffer_address() for t in (gu, gs, y)]
        ks[2].common_runtime_args = [ctl]
        sem = [ttnn.SemaphoreDescriptor(id=i, core_ranges=g, initial_value=0) for i in range(2)]
        ttnn.generic_op([self.inp, self.hs, gu, dn, gs, ds, y], ttnn.ProgramDescriptor(kernels=ks, semaphores=sem, cbs=cbs))
        return y
