"""An attention layer for one token as two programs on 64 cores: AttnIn (input projection, norms, rotary encoding, the caches) and AttnOut (attention over
the chosen keys, output gate, output projection). Between them, for contexts longer than the budget, kqsa.QsaScore scores the blocks. Same math as
Qwen4Fast.attn_t with ttnn operations. Kernels and the split of the work: kernels/attn_in/common.hpp, kernels/attn_out/common.hpp."""
from __future__ import annotations

import os
import struct

import torch
import ttnn

from .khc import CUT, _acc_args
from .kouts import PAGE, packed
from .kqsa import gather_rows
from .mesh import worker_grid

KDIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "kernels")
bits = lambda v: struct.unpack("<I", struct.pack("<f", v))[0]


class AttnStep:
    def __init__(self, dev, inp, D: int = 256, Di: int = 128, eps: float = 1e-6, SD: int = 2080, K: int = 512, buffers: bool = True):
        """inp: HcStep.moe, the buffer where the step before leaves x (share=True); SD: positions of the bf16 caches; K: blocks kept"""
        g = worker_grid(dev)
        assert g.x == 8 and g.y >= 8 and (D, Di) == (256, 128) and SD >= gather_rows(4 * K) and K <= 512, (g.x, g.y, D, Di, SD, K)
        self.dev, self.inp, self.SD, self.K, self.rows = dev, inp, SD, K, gather_rows(4 * K) // 32
        self.grid = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(7, 7))])
        at = lambda c: [v for w in [dev.worker_core_from_logical_core(ttnn.CoreCoord(c % 8, c // 8))] for v in (w.x, w.y)]
        self.corners, self.at0, self.at63, self.all = at(0) + at(63), at(0), at(63), [v for c in range(64) for v in at(c)]
        self.ct = [bits((1 + CUT) / D), bits((1 + CUT) / Di), bits(eps)]
        if not buffers:                                        # kattn2.AttnPair makes its own
            return
        mc = lambda n: ttnn.MemoryConfig(ttnn.TensorMemoryLayout.HEIGHT_SHARDED, ttnn.BufferType.L1, ttnn.ShardSpec(self.grid, [n * 32, 32], ttnn.ShardOrientation.ROW_MAJOR))
        put = lambda t, m: ttnn.from_torch(t, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=m, mesh_mapper=ttnn.ReplicateTensorToMesh(dev))
        # filled by other cores, the rest stays zero (tiles of 4 KB): 0-7 rows to normalize, 8-9 queries, 10 gate, 11-12 and 13-14 the parts, 15-18 y of all heads
        self.z = put(torch.zeros(1, 1, 64 * 19 * 32, 32), mc(19))
        self.one = put(torch.ones(1, 1, 64 * 32, 32), mc(1))
        self.iq = put(torch.zeros(1, 4, 32, Di), ttnn.L1_MEMORY_CONFIG)
        self.y = packed(dev, 1)

    def _cb(self, i, n, dt=ttnn.float32):
        return ttnn.CBDescriptor(total_size=n * PAGE[dt], core_ranges=self.grid, format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=i, data_format=dt, page_size=PAGE[dt])])

    def _on(self, i, t, tile, tiles, rows=32):
        """tiles of a buffer that is on the cores already; rows: 4 or 16: bf16 tiles of so many rows"""
        c = ttnn.cb_descriptor_from_sharded_tensor(i, t, tile * 4096, tiles * 4096)
        if rows < 32:
            c.format_descriptors = [ttnn.CBFormatDescriptor(buffer_index=i, data_format=ttnn.bfloat16, page_size=64 * rows, tile=ttnn.TileDescriptor(rows, 32))]
        return c

    def _run(self, name, cbs, exact, r_ct, r_args, w_ct, w_args, c_ct, nsem, tensors, defines=()):
        ccfg = ttnn.ComputeConfigDescriptor(math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True)
        modes = [ttnn.UnpackToDestMode.Default] * 64
        for i in exact:
            modes[i] = ttnn.UnpackToDestMode.UnpackToDestFp32
        ccfg.unpack_to_dest_mode = ttnn._ttnn.program_descriptor.VectorUnpackToDestMode(modes)
        kd = lambda f, ct, cfg: ttnn.KernelDescriptor(kernel_source=f"{KDIR}/{name}/{f}.cpp", core_ranges=self.grid, compile_time_args=ct, runtime_args=[], config=cfg, defines=list(defines))
        ks = [kd("reader", r_ct, ttnn.ReaderConfigDescriptor()), kd("writer", w_ct, ttnn.WriterConfigDescriptor()), kd("compute", c_ct, ccfg)]
        ks[0].common_runtime_args, ks[1].common_runtime_args = r_args, w_args
        sem = [ttnn.SemaphoreDescriptor(id=i, core_ranges=self.grid, initial_value=0) for i in range(nsem)]
        ttnn.generic_op(tensors, ttnn.ProgramDescriptor(kernels=ks, semaphores=sem, cbs=cbs))

    def begin(self, w, norms, ropes, brope, cur, kd, vd, kc, vc, ring, bk):
        """w [1,1,2048,5248] BFP8: queries | gates by head, key, value, indexer queries, raw indexer key; norms: 1 + weight for q, k, indexer q, indexer key;
        ropes, brope, cur: inputs of the pass; kd, vd / kc, vc: bf16 and 8-bit caches; ring: raw keys of the last 32 positions; bk: block keys.
        Returns the indexer queries for QsaScore; queries and gates stay on the cores for finish()."""
        ad, b16 = (lambda *t: [x.buffer_address() for x in t]), ttnn.bfloat16
        cbs = [self._on(0, self.inp, 0, 4, 4), self._on(3, self.z, 0, 8), self._on(14, self.z, 8, 2, 16), self._on(15, self.z, 10, 1), self._on(8, self.one, 0, 1), self._cb(1, 32, w.dtype)]
        cbs += [self._cb(i, n) for i, n in ((2, 2), (4, 8), (5, 4), (6, 8), (7, 1), (10, 4), (16, 1), (17, 4))] + [self._cb(i, n, b16) for i, n in ((9, 8), (11, 4), (12, 1), (13, 4))]
        r = ad(w, *norms, ropes, brope, cur)
        self._run("attn_in", cbs, (3, 4, 5, 7, 17), _acc_args(w, norms[0], ropes, brope, cur), r, [self.SD] + _acc_args(cur, kd, kc, ring, bk, self.iq),
                  self.corners + self.at0 + self.all + ad(cur, kd, vd, kc, vc, ring, bk, self.iq), self.ct, 1,
                  [self.inp, self.z, self.one, w, *norms, ropes, brope, cur, kd, vd, kc, vc, ring, bk, self.iq])
        return self.iq

    def finish(self, w, k, v, qcols, score=None):
        """w [1,1,2048,2048] BFP8. score: the QsaScore that has just run for this layer: k, v = the 8-bit caches; None: every position is a key, k, v = the
        bf16 caches. qcols: see QsaGather. -> this chip's part of the layer's output, packed."""
        ad, b16, sp = (lambda *t: [x.buffer_address() for x in t]), ttnn.bfloat16, score is not None
        dt, lists = ttnn.bfloat8_b if sp else b16, score.out if sp else qcols
        P, W = (score.P, score.C) if sp else (1, 1)
        size = P * 224 + P * W * 4 * 2 + 4096 + P * W * 2 + 64 + P * (W * 8 + 96) if sp else 64
        l = ttnn.CBDescriptor(total_size=(size + 63) // 64 * 64, core_ranges=ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(7, 7), ttnn.CoreCoord(7, 7))]),
                              format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=15, data_format=ttnn.uint32, page_size=(size + 63) // 64 * 64)])
        cbs = [self._on(0, self.z, 8, 2, 16), self._on(10, self.z, 10, 1), self._on(8, self.z, 11, 2), self._on(9, self.z, 13, 2), self._on(12, self.z, 15, 4, 4), self._on(7, self.one, 0, 1), l]
        cbs += [self._cb(1, 16, dt), self._cb(2, 16, dt), self._cb(3, 64, w.dtype), self._cb(11, 1, b16)] + [self._cb(i, n) for i, n in ((4, 2), (5, 2), (6, 9), (13, 1), (14, 5))]
        self._run("attn_out", cbs, (4, 10), [self.K, P, W] + _acc_args(k, w, qcols, lists), self.corners + self.at63 + ad(k, w, qcols, lists), _acc_args(v, self.y, qcols),
                  self.corners + self.at63 + ad(v, self.y, qcols) + self.all, [bits(1 / 16)], 5, [self.z, self.one, w, k, v, qcols, lists, self.y], [("ROWS", str(self.rows))] + ([("SPARSE", "1")] if sp else []))
        return self.y
