"""Sparse attention for the 5..32 rows of a prompt pass as one program on 64 cores: every row chooses its blocks from the lists of kqsa.QsaScore, attends over
them and applies its output gate. In place of QsaGather + packed_attention + the gate in Qwen4Fast.attn_t; same math. Kernels and the split of the work:
kernels/attn_wide/common.hpp. For 8 query heads and one K/V head a chip."""
from __future__ import annotations

import os
import struct

import torch
import ttnn

from .khc import _acc_args
from .kqsa import gather_rows
from .mesh import worker_grid

KDIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "kernels", "attn_wide")
F32, B16, B8, U32 = ttnn.float32, ttnn.bfloat16, ttnn.bfloat8_b, ttnn.uint32
PAGE = {F32: 4096, B16: 2048, B8: 1088}


class AttnWide:
    dbg = ()                    # extra defines, for timing only: STAMPS
    fid = getattr(ttnn.MathFidelity, os.environ.get("Q4_AWFID", "HiFi3"))

    def __init__(self, dev, T: int, score, K: int):
        """score: the QsaScore that makes the lists; K: blocks kept a row"""
        g = worker_grid(dev)
        assert g.x == 8 and g.y >= 8 and 1 <= T <= 32 and 1 <= K <= 512, (g.x, g.y, T, K)
        self.dev, self.T, self.K, self.lists, self.rows = dev, T, K, (score.P, score.C), gather_rows(4 * K) // 32
        n = T * self.rows
        first = [-(-c * n // 64) for c in range(65)]
        self.items = max(b - a for a, b in zip(first, first[1:]))                                         # most tile rows a core
        self.parts = max((r * self.rows + self.rows - 1) * 64 // n - r * 64 // T + 1 for r in range(T))   # most cores a row
        self.grid = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(7, 7))])
        self.xy = [v for c in range(64) for w in [dev.worker_core_from_logical_core(ttnn.CoreCoord(c % 8, c // 8))] for v in (w.x, w.y)]
        self.y = ttnn.from_torch(torch.zeros(1, 1, 32, 2048), dtype=B16, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=ttnn.L1_MEMORY_CONFIG,
                                 mesh_mapper=ttnn.ReplicateTensorToMesh(dev))                             # rows >= T stay zero

    def __call__(self, q, gate, kc, vc, qcols, lists):
        """q: row-major bf16 [1,1,8 T,256], row 8 r + h; gate: the same in fp32, before the sigmoid; kc, vc: 8-bit caches (kkv.py); qcols: see kqsa.QsaGather;
        lists: what QsaScore returned -> bf16 TILE [1,1,32,2048], the heads side by side"""
        (P, C), g, y = self.lists, self.grid, self.y
        most = P * C
        work = (4096 + most * 2 + 63) // 64 * 64 + P * 32 + most * 8                                      # choose.hpp
        def cb(i, size, page, dt, rows=32):
            f = ttnn.CBFormatDescriptor(buffer_index=i, data_format=dt, page_size=page, **({} if rows == 32 else {"tile": ttnn.TileDescriptor(rows, 32)}))
            return ttnn.CBDescriptor(total_size=size, core_ranges=g, format_descriptors=[f])
        t = lambda i, n, dt: cb(i, n * PAGE[dt], PAGE[dt], dt)
        s = 2 * 1152 + 32 * 1088
        v = 8 * 1088 * max(self.items, -(-work // (8 * 1088)))
        vl = ttnn.CBDescriptor(total_size=v, core_ranges=g, format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=i, data_format=dt, page_size=p) for i, dt, p in ((2, B8, 1088), (11, U32, v))])
        cbs = [cb(0, 16 * 1024, 1024, B16, 16), t(1, 16, B8), vl, t(3, 2, F32), t(4, self.items, F32), t(5, 9, F32), t(6, 1, F32),
               t(7, 9 * self.parts, F32), t(8, 8, F32), t(9, 8, B16), cb(10, s, s, U32)] + ([t(12, 1, F32)] if self.dbg else [])
        ccfg = ttnn.ComputeConfigDescriptor(math_fidelity=self.fid, fp32_dest_acc_en=True)
        modes = [ttnn.UnpackToDestMode.Default] * 64
        for i in (3, 7, 8):
            modes[i] = ttnn.UnpackToDestMode.UnpackToDestFp32
        ccfg.unpack_to_dest_mode = ttnn._ttnn.program_descriptor.VectorUnpackToDestMode(modes)
        df = [(k, str(v)) for k, v in (("TR", self.T), ("ROWS", self.rows), ("PARTS", self.parts), ("TOPK", self.K), ("LISTS", P), ("LEN", C))] + list(self.dbg)
        kd = lambda f, ct, cfg: ttnn.KernelDescriptor(kernel_source=f"{KDIR}/{f}.cpp", core_ranges=g, compile_time_args=ct, runtime_args=[], config=cfg, defines=df)
        r, w = (qcols, lists, kc), (vc, gate, y, q)
        ks = [kd("reader", _acc_args(*r), ttnn.ReaderConfigDescriptor()), kd("writer", _acc_args(*w), ttnn.WriterConfigDescriptor()),
              kd("compute", [struct.unpack("<I", struct.pack("<f", 1 / 16))[0]], ccfg)]
        ks[0].common_runtime_args = [x.buffer_address() for x in r] + [0] + self.xy
        ks[1].common_runtime_args = [x.buffer_address() for x in w] + self.xy
        sem = [ttnn.SemaphoreDescriptor(id=i, core_ranges=g, initial_value=0) for i in range(3)]
        ttnn.generic_op([q, gate, kc, vc, qcols, lists, y], ttnn.ProgramDescriptor(kernels=ks, semaphores=sem, cbs=cbs))
        return y
