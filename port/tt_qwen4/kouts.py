"""The output projection of an attention or recurrent layer for a pass of at most 4 rows, one program on 64 cores (kernels/outs/common.hpp). The result
is packed: only the rows in use (kernels/packed.hpp), to be gathered from both chips (mesh.cross_chip_gather) and added up by khc.HcStep."""
from __future__ import annotations

import os

import torch
import ttnn

from .khc import _acc_args
from .mesh import worker_grid

KDIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "kernels", "outs")
PAGE = {ttnn.float32: 4096, ttnn.bfloat16: 2048, ttnn.bfloat8_b: 1088, ttnn.bfloat4_b: 576}


def packed(dev, T: int, chips: int = 1):
    """a buffer for packed results: [1,chips,32,64 T] fp32 in L1"""
    return ttnn.from_torch(torch.zeros(1, chips, 32, 64 * T), dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=ttnn.L1_MEMORY_CONFIG,
                           mesh_mapper=ttnn.ReplicateTensorToMesh(dev))


class OutStep:
    def __init__(self, dev, T: int, KT: int, fidelity=ttnn.MathFidelity.HiFi4):
        """KT: tiles of the heads on a chip"""
        g = worker_grid(dev)
        assert 1 <= T <= 4 and KT % 64 == 0 and g.x == 8 and g.y >= 8, (T, KT, g.x, g.y)
        self.dev, self.T, self.KT, self.fid = dev, T, KT, fidelity
        self.grid = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(7, 7))])
        at = lambda x, y: [v for w in [dev.worker_core_from_logical_core(ttnn.CoreCoord(x, y))] for v in (w.x, w.y)]
        self.at = at(0, 0) + at(7, 7) + at(7, 7)
        n = KT // 16                                           # the heads as tiles of 4 rows in bf16 (256 B), all on every core; the unused rows stay zero
        self.xs = ttnn.from_torch(torch.zeros(1, 1, 64 * n * 32, 32), dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=dev, mesh_mapper=ttnn.ReplicateTensorToMesh(dev),
            memory_config=ttnn.MemoryConfig(ttnn.TensorMemoryLayout.HEIGHT_SHARDED, ttnn.BufferType.L1, ttnn.ShardSpec(self.grid, [n * 32, 32], ttnn.ShardOrientation.ROW_MAJOR)))
        self.y = packed(dev, T)

    def __call__(self, x, w):
        """x [1,1,32,32 KT] fp32 or bf16, w [1,1,32 KT,2048] -> this chip's part of the output, packed"""
        g, y = self.grid, self.y
        cb = lambda i, n, dt: ttnn.CBDescriptor(total_size=n * PAGE[dt], core_ranges=g, format_descriptors=[
            ttnn.CBFormatDescriptor(buffer_index=i, data_format=dt, page_size=PAGE[dt])])
        xs = ttnn.cb_descriptor_from_sharded_tensor(2, self.xs)
        xs.format_descriptors = [ttnn.CBFormatDescriptor(buffer_index=2, data_format=ttnn.bfloat16, page_size=256, tile=ttnn.TileDescriptor(4, 32))]
        cbs = [cb(0, 1, x.dtype), cb(1, 1, ttnn.bfloat16), xs, cb(3, 32, w.dtype), cb(4, 1, ttnn.float32)]
        ccfg = ttnn.ComputeConfigDescriptor(math_fidelity=self.fid, fp32_dest_acc_en=True)
        modes = [ttnn.UnpackToDestMode.Default] * 64
        if x.dtype == ttnn.float32:
            modes[0] = ttnn.UnpackToDestMode.UnpackToDestFp32
        ccfg.unpack_to_dest_mode = ttnn._ttnn.program_descriptor.VectorUnpackToDestMode(modes)
        kd = lambda f, ct, cfg: ttnn.KernelDescriptor(kernel_source=f"{KDIR}/{f}.cpp", core_ranges=g, compile_time_args=ct, runtime_args=[], config=cfg,
                                                      defines=[("PR", str(self.T)), ("KT", str(self.KT))])
        ks = [kd("reader", _acc_args(x, w), ttnn.ReaderConfigDescriptor()), kd("writer", _acc_args(y), ttnn.WriterConfigDescriptor()), kd("compute", [], ccfg)]
        ks[0].common_runtime_args = [x.buffer_address(), w.buffer_address()]
        ks[1].common_runtime_args = self.at + [y.buffer_address()]
        sem = [ttnn.SemaphoreDescriptor(id=i, core_ranges=g, initial_value=0) for i in range(2)]
        ttnn.generic_op([self.xs, x, w, y], ttnn.ProgramDescriptor(kernels=ks, semaphores=sem, cbs=cbs))
        return y
