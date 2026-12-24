"""The end of the n-gram layer for a token and a draft of the next one: the convolution over earlier rows and the sums, one program on 64 cores (kernels/ple2/common.hpp).
The history needs no commit: see there."""
from __future__ import annotations

import os

import ttnn

from .khc import _acc_args

KDIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "kernels", "ple2")


class PleConv:
    def __init__(self, dev):
        self.grid = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(7, 7))])

    def __call__(self, R, gv, nrm, hist, weights, sel, out):
        """R, gv, nrm, hist, out [1,4,32,2048] fp32 (R, gv: zero in rows 2..31), weights: 4 x [1,4,1,2048], sel: kgdn2.GdnPair.new_sel, word 1. out may be R"""
        g, f32 = self.grid, ttnn.float32
        cb = lambda i, n: ttnn.CBDescriptor(total_size=n * 4096, core_ranges=g, format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=i, data_format=f32, page_size=4096)])
        ccfg = ttnn.ComputeConfigDescriptor(math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True)
        modes = [ttnn.UnpackToDestMode.Default] * 64
        for i in range(4):
            modes[i] = ttnn.UnpackToDestMode.UnpackToDestFp32
        ccfg.unpack_to_dest_mode = ttnn._ttnn.program_descriptor.VectorUnpackToDestMode(modes)
        kd = lambda f, ct, cfg: ttnn.KernelDescriptor(kernel_source=f"{KDIR}/{f}.cpp", core_ranges=g, compile_time_args=ct, runtime_args=[], config=cfg)
        ks = [kd("reader", _acc_args(hist, nrm, gv, R, sel, weights[0]), ttnn.ReaderConfigDescriptor()), kd("writer", _acc_args(out), ttnn.WriterConfigDescriptor()), kd("compute", [], ccfg)]
        ks[0].common_runtime_args = [t.buffer_address() for t in (hist, nrm, gv, R, sel, *weights)]
        ks[1].common_runtime_args = [out.buffer_address()]
        ttnn.generic_op([R, gv, nrm, hist, *weights, sel, out], ttnn.ProgramDescriptor(kernels=ks, semaphores=[], cbs=[cb(0, 8), cb(1, 8), cb(2, 2), cb(3, 2), cb(4, 2), cb(5, 3)]))
        return out
