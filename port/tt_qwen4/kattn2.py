"""An attention layer for a token and a draft of the next one: kattn.AttnStep for two rows. Each token chooses its own blocks; the draft's key and value are simply written over by
the next pass if it is taken back. draft=True: for the draft layer itself (its own small bf16 caches, any slot for any row, nothing else). Kernels: kernels/attn2_in, attn2_out."""
from __future__ import annotations

import torch
import ttnn

from .kattn import AttnStep, bits
from .khc import _acc_args
from .kouts import packed


class AttnPair(AttnStep):
    def __init__(self, dev, inp, D: int = 256, Di: int = 128, eps: float = 1e-6, SD: int = 2080, K: int = 512, gdn=None, hc=None):
        """gdn: the model's kgdn2.GdnPair; it never runs at the same time, so its ones and its place for y of all heads are used here too. hc: the model's khc.HcStep: its constants
        have the tiles with ones in one row"""
        super().__init__(dev, inp, D, Di, eps, SD, K, buffers=False)
        mc = lambda n: ttnn.MemoryConfig(ttnn.TensorMemoryLayout.HEIGHT_SHARDED, ttnn.BufferType.L1, ttnn.ShardSpec(self.grid, [n * 32, 32], ttnn.ShardOrientation.ROW_MAJOR))
        put = lambda t, m: ttnn.from_torch(t, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=m, mesh_mapper=ttnn.ReplicateTensorToMesh(dev))
        # filled by other cores, the rest stays zero (tiles of 4 KB): 0-7 rows to normalize, 8-9 queries, 10 gate, 11-14 and 15-18 the parts
        self.z = put(torch.zeros(1, 1, 64 * 19 * 32, 32), mc(19))
        self.ys = (put(torch.zeros(1, 1, 64 * 4 * 32, 32), mc(4)), 0) if gdn is None else (gdn.z, 16)          # y of all heads: 4 tiles
        self.one = put(torch.ones(1, 1, 64 * 32, 32), mc(1)) if gdn is None else gdn.one
        sel = torch.zeros(2, 32, 32)                           # ones in row 0; in row 1
        sel[0, 0], sel[1, 1] = 1, 1
        self.sel = put(sel.reshape(1, 1, 64, 32).repeat(1, 1, 64, 1), mc(2)) if hc is None else hc.k
        self.sel_cb = ttnn.cb_descriptor_from_sharded_tensor(16, self.sel, 0, 8192) if hc is None else ttnn.cb_descriptor_from_sharded_tensor(16, hc.k, 10 * 2048, 2 * 2048)
        self.iq = put(torch.zeros(1, 4, 32, Di), ttnn.L1_MEMORY_CONFIG)
        self.y = packed(dev, 2)

    def begin(self, w, norms, ropes, brope, cur, kd, vd, kc, vc, ring, bk, draft=False):
        """as AttnStep.begin; ropes: a row for each token; cur: their positions. draft: only kd, vd are written, at the slots cur (brope, kc, vc, ring, bk: anything)"""
        ad, b16 = (lambda *t: [x.buffer_address() for x in t]), ttnn.bfloat16
        cbs = [self._on(0, self.inp, 0, 4, 4), self._on(3, self.z, 0, 8), self._on(14, self.z, 8, 2, 16), self._on(15, self.z, 10, 1), self._on(8, self.one, 0, 1), self._cb(1, 32, w.dtype)]
        cbs += [self._cb(i, n) for i, n in ((2, 2), (4, 8), (5, 4), (6, 8), (7, 1), (10, 4), (16, 1), (17, 4))] + [self._cb(i, n, b16) for i, n in ((9, 8), (11, 4), (12, 1), (13, 4))]
        self._run("attn2_in", cbs, (3, 4, 5, 7, 17), _acc_args(w, norms[0], ropes, brope, cur), ad(w, *norms, ropes, brope, cur), [self.SD] + _acc_args(cur, kd, kc, ring, bk, self.iq),
                  self.corners + self.at0 + self.all + ad(cur, kd, vd, kc, vc, ring, bk, self.iq), self.ct, 1,
                  [self.inp, self.z, self.one, w, *norms, ropes, brope, cur, kd, vd, kc, vc, ring, bk, self.iq], [("DRAFT", "1")] if draft else [])
        return self.iq

    def finish(self, w, k, v, qcols, score=None):
        """as AttnStep.finish, row r of qcols for token r -> 2 rows packed"""
        ad, b16, sp = (lambda *t: [x.buffer_address() for x in t]), ttnn.bfloat16, score is not None
        dt, lists = ttnn.bfloat8_b if sp else b16, score.out if sp else qcols
        P, W = (score.P, score.C) if sp else (1, 1)
        size = P * 224 + P * W * 4 * 2 + 4096 + P * W * 2 + 64 + P * (W * 8 + 96) if sp else 64
        l = ttnn.CBDescriptor(total_size=(size + 63) // 64 * 64, core_ranges=ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(6, 7), ttnn.CoreCoord(7, 7))]),
                              format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=15, data_format=ttnn.uint32, page_size=(size + 63) // 64 * 64)])
        cbs = [self._on(0, self.z, 8, 2, 16), self._on(10, self.z, 10, 1), self._on(8, self.z, 11, 4), self._on(9, self.z, 15, 4), self._on(12, *self.ys, 4, 4), self._on(7, self.one, 0, 1),
               self.sel_cb, l]
        cbs += [self._cb(1, 16, dt), self._cb(2, 32 if sp else 16, dt), self._cb(3, 64, w.dtype), self._cb(11, 1, b16)] + [self._cb(i, n) for i, n in ((4, 2), (5, 4), (6, 9), (13, 1), (14, 5))]
        self._run("attn2_out", cbs, (4, 10), [self.K, P, W] + _acc_args(k, w, qcols, lists), self.corners + self.at63 + ad(k, w, qcols, lists), _acc_args(v, self.y, qcols),
                  self.corners + self.at63 + ad(v, self.y, qcols) + self.all, [bits(1 / 16)], 6, [self.z, self.one, self.sel, self.ys[0], w, k, v, qcols, lists, self.y], [("ROWS", str(self.rows))] + ([("SPARSE", "1")] if sp else []))
        return self.y
