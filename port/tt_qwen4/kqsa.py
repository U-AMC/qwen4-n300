"""Sparse attention (QSA) past the budget of 2,048 keys: score a row's blocks of 4 positions, keep the best, pack their keys / values and attend
over those only. Started from SunandBean/tt-qwen4-35b-a3b-p100a tt_qwen4/kqsa.py (Apache-2.0); for the n300: scoring and choosing are one
program whose cores each handle their share of the blocks (score_*.cpp), the cache holds one 8-bit page per block, so a block is one read instead
of 16, and several cores gather one row (reader.cpp, writer.cpp).

Selection rule = the reference's: the top K complete blocks of a row by a stable descending sort (equal scores: lower index first), all of them
when there are at most K, and the unfinished tail block. Kernels: kernels/qsag."""
from __future__ import annotations

import os

import torch
import ttnn

from .mesh import worker_grid

KDIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "kernels", "qsag")
DRAM = ttnn.DRAM_MEMORY_CONFIG


def gather_rows(budget: int) -> int:
    """packed rows per user: budget + one tail block, rounded up to whole tiles"""
    return (budget + 4 + 31) // 32 * 32


def _ct(*ts):
    return [a for t in ts for a in ttnn.TensorAccessorArgs(t).get_compile_time_args()]


def _cb(i, dt, size, page, grid):
    return ttnn.CBDescriptor(total_size=size, core_ranges=grid, format_descriptors=[
        ttnn.CBFormatDescriptor(buffer_index=i, data_format=dt, page_size=page)])


class QsaScore:
    """scores of all complete blocks against the indexer queries -> short lists that hold every row's K best blocks"""

    def __init__(self, dev, T: int, nb: int, K: int, max_cores: int = 64):
        self.T, self.K, self.NC = T, K, nb // 32
        g = worker_grid(dev)
        self.P = min(g.x * g.y, self.NC, max_cores)
        self.W = -(-self.NC // self.P) * 32                                # most blocks a core
        self.C = min(self.W, K)                                            # most entries a list
        self.cores = [ttnn.CoreCoord(i % g.x, i // g.x) for i in range(self.P)]
        self.grid = ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for c in self.cores])
        self.at = [v for c in self.cores for w in [dev.worker_core_from_logical_core(c)] for v in (w.x, w.y)]
        self.out = ttnn.from_torch(torch.zeros(1, 1, T * self.P, 2 * self.C + 8, dtype=torch.int32), dtype=ttnn.uint32,
                                   layout=ttnn.ROW_MAJOR_LAYOUT, device=dev, memory_config=DRAM)

    def __call__(self, iq, bk, qcols):
        """iq: fp32 TILE [1,4,32,128], indexer head h of row r in [0,h,r]; bk: bf16 or fp32 TILE [1,1,nb,128] block keys; qcols: see QsaGather"""
        P, T, W = self.P, self.T, self.W
        r_rt, w_rt = ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
        for p, c in enumerate(self.cores):
            r_rt[c.x][c.y] = [p] + [t.buffer_address() for t in (iq, bk, qcols)]
            w_rt[c.x][c.y] = [p] + self.at[:2] + [qcols.buffer_address(), self.out.buffer_address()] + (self.at if p == 0 else [])
        l1 = T * 128 + 256 + P * 128 + 4096 + (W * 2 + 63) // 64 * 64 + T * W * 4 + 32 + self.C * 8
        l1 = (l1 + 63) // 64 * 64
        g, f32, kb = self.grid, ttnn.float32, 4096 if bk.dtype == ttnn.float32 else 2048
        cbs = [_cb(0, f32, 16 * 4096, 4096, g), _cb(1, bk.dtype, 16 * kb, kb, g), _cb(2, ttnn.uint32, 4096, 4096, g), _cb(5, ttnn.uint32, l1, l1, g),
               _cb(16, f32, 4 * 4096, 4096, g)]
        kd = lambda f, ct, rt, cfg: ttnn.KernelDescriptor(kernel_source=f"{KDIR}/{f}.cpp", core_ranges=g, compile_time_args=ct, runtime_args=rt, config=cfg)
        ks = [kd("score_reader", [P, T, self.NC, kb] + _ct(iq, bk, qcols), r_rt, ttnn.ReaderConfigDescriptor()),
              kd("score_compute", [], ttnn.RuntimeArgs(), ttnn.ComputeConfigDescriptor(math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True)),
              kd("score_select", [P, T, self.NC, self.K] + _ct(qcols, self.out), w_rt, ttnn.WriterConfigDescriptor())]
        sem = [ttnn.SemaphoreDescriptor(id=i, core_ranges=g, initial_value=0) for i in range(2)]
        ttnn.generic_op([iq, bk, qcols, self.out], ttnn.ProgramDescriptor(kernels=ks, semaphores=sem, cbs=cbs))
        return self.out


class QsaGather:
    def __init__(self, dev, T: int, n_kv: int, W: int, S: int, K: int, score: QsaScore, parts=None):
        """T rows, n_kv K/V heads of width W, S positions, K blocks kept a row, score: who makes the lists; parts: cores that gather one row's keys"""
        self.dev, self.T, self.NKV, self.WT, self.NBLK, self.K = dev, T, n_kv, W // 32, S // 4, K
        self.lists = (score.P, score.C)
        self.rows, self.SG = (K + 8) // 8, gather_rows(4 * K)
        g = worker_grid(dev)
        per_kv = g.x * g.y // 2                                            # keys and values on separate cores
        self.parts = parts or min(16, max(1, per_kv // (T * n_kv)))
        work = [(r, h, q, self.parts) for r in range(T) for h in range(n_kv) for q in range(self.parts)]
        self.items = [work[i::per_kv] for i in range(min(per_kv, len(work)))]
        self.cores = [ttnn.CoreCoord(i % g.x, i // g.x) for i in range(2 * len(self.items))]
        self.grid = ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for c in self.cores])

    def __call__(self, lists, qcols, kc, vc, kg, vg):
        """lists: from QsaScore; qcols: row-major fp32 [1,1,32,32] (col 0 visible positions, col 2 complete blocks); kc / vc: 8-bit pages (kkv.py)
        [NKV,1,S/4,page_words(W)]; kg / vg: BFP8 TILE [NKV*T,1,SG,W], written in place"""
        K, n, (P, W) = self.K, len(self.items), self.lists
        r_rt, w_rt = ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
        for i, cc in enumerate(self.cores):
            src, dst = (kc, kg) if i < n else (vc, vg)
            its = self.items[i % n]
            flat = [len(its)] + [v for it in its for v in it]
            r_rt[cc.x][cc.y] = [lists.buffer_address(), qcols.buffer_address(), src.buffer_address()] + flat
            w_rt[cc.x][cc.y] = [dst.buffer_address()] + flat
        l1 = 128 + 4096 + (K + 1) * 4 + 64 + P * 224 + P * W * 18 + P * 96 + 128       # a row's lists may hold all of its blocks
        l1, pg = (l1 + 63) // 64 * 64, 8 * 136 * self.WT
        cbs = [_cb(0, ttnn.uint32, l1, l1, self.grid)] + [_cb(1, ttnn.uint32, 4 * pg, pg, self.grid), _cb(2, ttnn.uint32, self.WT * 1088, self.WT * 1088, self.grid)]
        kd = lambda f, ct, rt, cfg: ttnn.KernelDescriptor(kernel_source=f"{KDIR}/{f}.cpp", core_ranges=self.grid, compile_time_args=ct,
                                                          runtime_args=rt, config=cfg)
        ks = [kd("reader", [self.WT, self.NBLK, K, P, W] + _ct(lists, qcols, kc), r_rt, ttnn.ReaderConfigDescriptor()),
              kd("writer", [self.WT, self.rows, self.SG // 32, self.NKV] + _ct(kg), w_rt, ttnn.WriterConfigDescriptor())]
        return ttnn.generic_op([lists, qcols, kc, vc, kg, vg], ttnn.ProgramDescriptor(kernels=ks, semaphores=[], cbs=cbs))


def key_mask(n, iota, NKV: int, T: int):
    """what is added to the scores: 0 for the n[r] keys of row r, -1e9 behind them. n: fp32 TILE [1,1,32,1]; iota: fp32 TILE [1,1,1,SG]
    (0..SG-1) -> fp32 TILE [NKV*T,1,1,SG]. The same for every layer of a pass."""
    SG = iota.shape[-1]
    ncol = n if NKV == 1 else ttnn.repeat_interleave(n, NKV, dim=2)
    m = ttnn.multiply(ttnn.subtract(ttnn.lt(iota, ncol), 1.0), 1e9)
    m = ttnn.slice(ttnn.to_layout(m, ttnn.ROW_MAJOR_LAYOUT), [0, 0, 0, 0], [1, 1, NKV * T, SG])
    return ttnn.to_layout(ttnn.reshape(m, [NKV * T, 1, 1, SG]), ttnn.TILE_LAYOUT)


def packed_attention(qr, kg, vg, mask, ck, scale: float):
    """attention over the packed keys (fp32 scores, HiFi4 softmax). qr: RM bf16 [1,1,NQ*T,D] rows (r, head); kg / vg: bf16 TILE [NU,1,SG,D];
    mask: key_mask(). Returns RM [1,1,NQ*T,D]."""
    NU, SG, D = kg.shape[0], kg.shape[2], kg.shape[3]
    rep = qr.shape[2] // NU
    q = ttnn.to_layout(ttnn.reshape(qr, [NU, 1, rep, D]), ttnn.TILE_LAYOUT)                 # user u = NKV*r + h
    s = ttnn.matmul(q, kg, transpose_b=True, dtype=ttnn.float32, compute_kernel_config=ck)   # [NU,1,rep,SG]
    s = ttnn.add(ttnn.multiply(s, scale), mask, dtype=ttnn.float32)
    o = ttnn.matmul(ttnn.softmax(s, dim=-1, compute_kernel_config=ck), vg, dtype=ttnn.float32, compute_kernel_config=ck)
    o = ttnn.slice(ttnn.to_layout(o, ttnn.ROW_MAJOR_LAYOUT), [0, 0, 0, 0], [NU, 1, rep, D])
    return ttnn.reshape(o, [1, 1, qr.shape[2], D])


def select_reference(sc: torch.Tensor, qcols: torch.Tensor, K: int) -> list:
    """the reference rule on block scores sc [32, nb]: the chosen blocks of every row, in index order, tail block included"""
    out = []
    for r in range(sc.shape[0]):
        vis, cb = int(qcols[r, 0]), int(qcols[r, 2])
        b = list(range(cb)) if cb <= K else sorted(sc[r, :cb].sort(descending=True, stable=True).indices[:K].tolist())
        out.append(b + ([cb] if vis > 4 * cb else []))
    return out
