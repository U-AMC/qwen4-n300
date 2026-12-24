"""The output table for a pass of at most 4 rows as one program on 64 cores: the logits of this chip's half of the vocabulary and, for each row, its 32 largest. Reading the
weights is what takes the time. Kernels and the split of the work: kernels/head/common.hpp."""
from __future__ import annotations

import os

import numpy as np
import torch
import ttnn

from .khc import _acc_args
from .kouts import PAGE
from .mesh import worker_grid

KDIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "kernels", "head")
BEST = 32


class HeadStep:
    def __init__(self, dev, T: int, inp, cols: int):
        """inp: HcStep.moe, the buffer where the step before leaves x (share=True); cols: tile columns of the table on a chip"""
        g = worker_grid(dev)
        assert 1 <= T <= 4 and g.x == 8 and g.y >= 8 and cols >= 64, (T, g.x, g.y, cols)
        self.dev, self.T, self.inp, self.cols = dev, T, inp, cols
        self.grid = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(7, 7))])
        at = lambda x, y: [v for w in [dev.worker_core_from_logical_core(ttnn.CoreCoord(x, y))] for v in (w.x, w.y)]
        self.at = at(0, 0) + at(7, 7) + at(7, 7)
        put = lambda *s, dt: ttnn.from_torch(torch.zeros(1, 1, *s, dtype=torch.int32 if dt == ttnn.uint32 else torch.float32), dtype=dt, layout=ttnn.ROW_MAJOR_LAYOUT, device=dev,
                                             memory_config=ttnn.DRAM_MEMORY_CONFIG, mesh_mapper=ttnn.ReplicateTensorToMesh(dev))
        self.best, self.logits = put(1, 2 * BEST * T, dt=ttnn.uint32), put(cols, 32 * T, dt=ttnn.float32)

    def __call__(self, w):
        """w [1,1,2048,32 cols] BFP8 -> self.best, self.logits; to be read with best_rows and logit_rows"""
        g, T = self.grid, self.T
        cb = lambda i, n, dt: ttnn.CBDescriptor(total_size=n * PAGE[dt], core_ranges=g, format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=i, data_format=dt, page_size=PAGE[dt])])
        xs = ttnn.cb_descriptor_from_sharded_tensor(0, self.inp, 0, 16384)
        xs.format_descriptors = [ttnn.CBFormatDescriptor(buffer_index=0, data_format=ttnn.bfloat16, page_size=256, tile=ttnn.TileDescriptor(4, 32))]
        lists = 65 * T * BEST * 8
        s = ttnn.CBDescriptor(total_size=lists, core_ranges=g, format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=3, data_format=ttnn.uint32, page_size=lists)])
        ccfg = ttnn.ComputeConfigDescriptor(math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True)
        kd = lambda f, ct, cfg: ttnn.KernelDescriptor(kernel_source=f"{KDIR}/{f}.cpp", core_ranges=g, compile_time_args=ct, runtime_args=[], config=cfg, defines=[("ROWS", str(T))])
        ks = [kd("reader", [self.cols] + _acc_args(w), ttnn.ReaderConfigDescriptor()), kd("writer", [self.cols] + _acc_args(self.best, self.logits), ttnn.WriterConfigDescriptor()),
              kd("compute", [self.cols], ccfg)]
        ks[0].common_runtime_args = [w.buffer_address()]
        ks[1].common_runtime_args = self.at + [t.buffer_address() for t in (self.best, self.logits)]
        sem = [ttnn.SemaphoreDescriptor(id=0, core_ranges=g, initial_value=0)]
        ttnn.generic_op([self.inp, w, self.best, self.logits], ttnn.ProgramDescriptor(kernels=ks, semaphores=sem, cbs=[xs, cb(1, 64, w.dtype), cb(2, 4, ttnn.float32), s]))
        return self.best


def best_rows(best, rows: int, width: int):
    """HeadStep.best -> for each row (values, token ids): the 32 largest of each chip, together, the largest first; equal values: the lower id first. width: tokens a chip"""
    a = ttnn.to_torch(best, mesh_composer=ttnn.ConcatMeshToTensor(best.device(), dim=0)).numpy().reshape(best.device().get_num_devices(), -1, 2, BEST)[:, :rows].astype(np.uint32)         # [chips, rows, keys | columns, 32]
    k = a[:, :, 0].astype(np.int32)
    k = np.where(k < 0, k ^ 0x7fffffff, k).astype(np.int32).view(np.float32).transpose(1, 0, 2).reshape(rows, -1)
    i = (a[:, :, 1].astype(np.int64) + np.arange(len(a))[:, None, None] * width).transpose(1, 0, 2).reshape(rows, -1)
    out = []
    for v, ids in zip(k, i):
        o = np.lexsort((ids, -v))
        out.append((v[o], ids[o]))
    return out


def logit_rows(logits, rows: int):
    """HeadStep.logits -> [rows, vocabulary] fp32"""
    return torch.cat([ttnn.to_torch(t).reshape(t.shape[-2], -1, 32)[:, :rows].permute(1, 0, 2).reshape(rows, -1) for t in ttnn.get_device_tensors(logits)], -1)
