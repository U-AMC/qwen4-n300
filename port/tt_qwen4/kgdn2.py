"""A recurrent (Gated DeltaNet) layer for a token and a draft of the next one, as one program on 64 cores: kgdns.GdnStep for two rows, with both outcomes kept. Kernels and
the split of the work: kernels/gdn2/common.hpp. A pass writes the state after one token to slot 0 (S; rows 0..2 of hist) and the state after both to slot 1 (S2; rows 8..10 of hist)
and reads the slot that sel names: 0 or 1 = tokens kept of the pass before, less one. Before anything else reads the state, settle it (PairState.settle in fast.py)."""
from __future__ import annotations

import os

import torch
import ttnn

from .khc import _acc_args
from .kgdns import GdnStep
from .kouts import PAGE, packed

KDIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "kernels", "gdn2")


class GdnPair(GdnStep):
    def __init__(self, dev, inp, eps: float = 1e-6, eps_l2: float = 1e-6):
        super().__init__(dev, inp, eps, eps_l2)
        self.y = packed(dev, 2)

    @staticmethod
    def new_sel(dev):
        return ttnn.from_torch(torch.zeros(1, 1, 1, 8, dtype=torch.int32), dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG,
                               mesh_mapper=ttnn.ReplicateTensorToMesh(dev))

    def __call__(self, w_in, w_out, hist, taps, S, S2, nw, const, sel):
        """as GdnStep, with S2 the second slot of the state and sel [1,1,1,8] uint32 -> this chip's part of the output, 2 rows packed"""
        g, y, f32, b16 = self.grid, self.y, ttnn.float32, ttnn.bfloat16
        cb = lambda i, n, dt=f32, more=(): ttnn.CBDescriptor(total_size=n * PAGE[dt], core_ranges=g, format_descriptors=[
            ttnn.CBFormatDescriptor(buffer_index=k, data_format=dt, page_size=PAGE[dt]) for k in (i, *more)])
        def on(i, t, off, size, rows4=False):                  # a buffer that is on the cores already
            c = ttnn.cb_descriptor_from_sharded_tensor(i, t, off, size)
            if rows4:
                c.format_descriptors = [ttnn.CBFormatDescriptor(buffer_index=i, data_format=b16, page_size=256, tile=ttnn.TileDescriptor(4, 32))]
            return c
        cbs = [on(0, self.inp, 0, 16384, True), on(26, self.z, 65536, 16384, True), on(14, self.one, 0, 4096)] + [on(7 + i, self.z, 16384 * i, 16384) for i in range(4)]
        cbs += [cb(1, 32, w_in.dtype), cb(2, 64, w_out.dtype), cb(11, 16, more=(28,)), cb(25, 4, b16)]
        cbs += [cb(i, n) for i, n in ((3, 6), (4, 8), (5, 2), (6, 2), (12, 4), (13, 4), (15, 4), (16, 1), (17, 4), (18, 4), (19, 4), (20, 1), (21, 2), (22, 3), (23, 4), (24, 8), (27, 1), (29, 1), (30, 1))]
        ccfg = ttnn.ComputeConfigDescriptor(math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True)
        modes = [ttnn.UnpackToDestMode.Default] * 64
        for i in (3, 4, 7, 9, 10, 13, 16, 23, 28, 30):
            modes[i] = ttnn.UnpackToDestMode.UnpackToDestFp32
        ccfg.unpack_to_dest_mode = ttnn._ttnn.program_descriptor.VectorUnpackToDestMode(modes)
        kd = lambda f, ct, cfg: ttnn.KernelDescriptor(kernel_source=f"{KDIR}/{f}.cpp", core_ranges=g, compile_time_args=ct, runtime_args=[], config=cfg,
                                                      defines=[("INP_FLOAT32", "1")])
        ks = [kd("reader", _acc_args(w_in, w_out, hist, taps[0], S, nw, sel), ttnn.ReaderConfigDescriptor()),
              kd("writer", _acc_args(hist, S, y, const) + [self.loss], ttnn.WriterConfigDescriptor()), kd("compute", self.ct, ccfg)]
        ks[0].common_runtime_args = [t.buffer_address() for t in (w_in, w_out, hist, *taps, S, S2, nw, sel)]
        ks[1].common_runtime_args = self.at + [t.buffer_address() for t in (hist, S, S2, y, const)]
        sem = [ttnn.SemaphoreDescriptor(id=i, core_ranges=g, initial_value=0) for i in range(6)]
        ttnn.generic_op([self.inp, self.z, self.one, w_in, w_out, hist, *taps, S, S2, nw, const, sel, y], ttnn.ProgramDescriptor(kernels=ks, semaphores=sem, cbs=cbs))
        return y
