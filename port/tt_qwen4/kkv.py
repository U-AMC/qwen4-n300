"""KV-cache row writer as one data-movement program. Replaces, per attention layer and pass, the per-row loop
slice -> reshape -> pad -> to_layout -> to_memory_config -> paged_update_cache (2T times for K/V, T times for the
indexer keys). One core per (cache, head, 32-column tile) read-modify-writes the cache tiles that hold the new rows.
Kernel: kernels/kvw/writer.cpp, from tt-qwen3.6-35b-a3b-p100a tt_qwen36/kkv.py (same author). For the n300: the long-context cache, 8 bits a value
(kernels/kvw/rows.cpp).
"""
from __future__ import annotations

import os

import torch
import ttnn

from .mesh import worker_grid

KDIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "kernels", "kvw")


def page_words(W: int) -> int:
    """32-bit words of a page of the 8-bit cache: 4 positions x W values and one exponent per 16 values"""
    return W + W // 16


def to_pages(x: torch.Tensor) -> torch.Tensor:
    """what kernels/kvw/rows.cpp stores for bf16 rows x [..., 4 n, W] -> int32 [..., n, page_words(W)] (host reference for the tests)"""
    W, G = x.shape[-1], x.shape[-1] // 16
    v = x.to(torch.bfloat16).to(torch.float64).reshape(-1, 4, G, 16)
    v = torch.where(v.abs() < 2.0 ** -126, 0.0, v)
    e = torch.floor(torch.log2(v.abs().amax(-1, keepdim=True).clamp_min(2.0 ** -127)))
    m = torch.round(v * 2.0 ** (6 - e))                                     # ties to even
    up = (m.abs().amax(-1, keepdim=True) > 127).to(e.dtype)
    e = e + up
    m = torch.round(v * 2.0 ** (6 - e)).to(torch.int64)
    by = torch.where(m < 0, 128 - m, m).to(torch.uint8).permute(0, 2, 1, 3).reshape(-1, 64 * G)       # [n, group, row, 16]
    ex = (e + 127).to(torch.uint8).reshape(-1, 4 * G)                                                      # [n, row, group]
    return torch.cat([by, ex], 1).contiguous().view(torch.int32).reshape(*x.shape[:-2], x.shape[-2] // 4, page_words(W))


def from_pages(p: torch.Tensor, W: int) -> torch.Tensor:
    """the values of to_pages(): int32 [..., n, page_words(W)] -> float32 [..., 4 n, W]"""
    G = W // 16
    b = p.contiguous().reshape(-1, page_words(W)).view(torch.uint8).to(torch.int64)
    by, ex = b[:, :64 * G].reshape(-1, G, 4, 16).permute(0, 2, 1, 3), b[:, 64 * G:].reshape(-1, 4, G, 1)
    v = torch.where(by > 127, 128 - by, by).to(torch.float64) * 2.0 ** (ex - 127 - 6)
    return v.reshape(*p.shape[:-2], p.shape[-2] * 4, W).float()


class KvWrite:
    def __init__(self, dev, T: int, B: int, W: int, S: int, ncaches: int = 2, stride: int = 2, off: int = 0, fp32: bool = False,
                 blocks: int = 0):
        """row r goes to position cur[off + r * stride]; fp32: an fp32 cache and source instead of bf16.
        Positions < 0 or past the S rows of the cache are skipped. blocks: pages a head of the block caches (kernels/kvw/rows.cpp)"""
        self.stride, self.off, self.fp32, self.blocks = stride, off, fp32, blocks
        self.dev, self.T, self.B, self.WT, self.ST, self.nc = dev, T, B, W // 32, S // 32, ncaches
        g = worker_grid(dev)
        self.work = [(q, b, c) for q in range(ncaches) for b in range(B) for c in range(self.WT)]
        self.cores = [ttnn.CoreCoord(i % g.x, i // g.x) for i in range(len(self.work))]
        self.grid = ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for c in self.cores])

    def __call__(self, caches: list, srcs: list, cur, blocks: list = ()):
        """caches: [K cache, V cache] (or one), bf16 TILE [B,1,S,W]; srcs: matching row-major bf16 [1,T,B,W];
        cur: int32 row-major [2T] (row r at position cur[off + r * stride]);
        blocks: 8-bit caches of the same rows with one page per 4 positions, uint32 row-major [B,1,blocks,page_words(W)] (kernels/kvw/rows.cpp)."""
        c0, s0 = caches[0], srcs[0]
        c1, s1 = (caches[1], srcs[1]) if self.nc > 1 else (c0, s0)
        ins = [c0, s0, c1, s1, cur]
        ct = [self.T, self.B, self.WT, self.ST, self.stride, self.off]
        for t in ins:
            ct += ttnn.TensorAccessorArgs(t).get_compile_time_args()
        pbytes = 4 * cur.shape[-1]
        dt, eb = (ttnn.float32, 4) if self.fp32 else (ttnn.bfloat16, 2)
        rt = ttnn.RuntimeArgs()
        for (q, b, c), cc in zip(self.work, self.cores):
            rt[cc.x][cc.y] = [q, b, c, c0.buffer_address(), s0.buffer_address(), c1.buffer_address(),
                              s1.buffer_address(), cur.buffer_address(), pbytes]
        rowb = self.WT * 32 * eb
        cbs = [ttnn.CBDescriptor(total_size=1024 * eb, core_ranges=self.grid, format_descriptors=[
                   ttnn.CBFormatDescriptor(buffer_index=0, data_format=dt, page_size=1024 * eb)]),
               ttnn.CBDescriptor(total_size=rowb, core_ranges=self.grid, format_descriptors=[
                   ttnn.CBFormatDescriptor(buffer_index=1, data_format=dt, page_size=rowb)]),
               ttnn.CBDescriptor(total_size=max(64, pbytes), core_ranges=self.grid, format_descriptors=[
                   ttnn.CBFormatDescriptor(buffer_index=2, data_format=ttnn.int32, page_size=max(64, pbytes))])]
        k = ttnn.KernelDescriptor(kernel_source=f"{KDIR}/writer.cpp", core_ranges=self.grid, compile_time_args=ct,
                                  runtime_args=rt, config=ttnn.ReaderConfigDescriptor(),
                                  defines=[("FP32_CACHE", "1")] if self.fp32 else [])
        ks = [k]
        if blocks:
            work = [(q, b, r) for r in range(self.T) for q in range(len(blocks)) for b in range(self.B)]
            gr = worker_grid(self.dev)
            cores = [ttnn.CoreCoord(i % gr.x, i // gr.x) for i in range(min(len(work), gr.x * gr.y))]
            g, rt = ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for c in cores]), ttnn.RuntimeArgs()
            for i, cc in enumerate(cores):
                its = work[i::len(cores)]
                rt[cc.x][cc.y] = [cur.buffer_address(), pbytes, len(its)] + [v for q, b, r in its for v in (b, r, srcs[q].buffer_address(), blocks[q].buffer_address())]
            ct = [self.B, self.WT * 2, self.blocks, self.stride, self.off]
            for t in (s0, blocks[0], cur):
                ct += ttnn.TensorAccessorArgs(t).get_compile_time_args()
            size = 256 + rowb + self.WT * 32 + 64
            cbs.append(ttnn.CBDescriptor(total_size=size, core_ranges=g, format_descriptors=[
                ttnn.CBFormatDescriptor(buffer_index=3, data_format=ttnn.uint32, page_size=size)]))
            ks.append(ttnn.KernelDescriptor(kernel_source=f"{KDIR}/rows.cpp", core_ranges=g, compile_time_args=ct, runtime_args=rt,
                                            config=ttnn.WriterConfigDescriptor()))
        return ttnn.generic_op(list(blocks) + ins, ttnn.ProgramDescriptor(kernels=ks, semaphores=[], cbs=cbs))
