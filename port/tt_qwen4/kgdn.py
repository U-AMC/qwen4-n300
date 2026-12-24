"""Gated DeltaNet on the n300. Copied from SunandBean/tt-qwen4-35b-a3b-p100a tt_qwen4/kgdn.py (Apache-2.0); changes: the conv
spreads its 256 channel tiles over the cores there are (56, not 64), the core fits Wormhole's 32 circular buffers, constants are replicated to both chips.

Fused GDN programs (ttnn.generic_op), from tt-qwen3.6-35b-a3b-p100a tt_qwen36/kgdn.py + tt_qwen36/q36/kgdn.py (same
author), at the Qwen4 = Qwen3.6 GDN shapes: 32 value heads (one per core), q/k head = h / 2, conv over 8192 channels,
ab = [alpha 32 | beta 32]; the only change is Qwen4's sigmoid output gate (kernels/gdn_core/compute.cpp).
  GdnConv36   E = hist3 + SH3 @ qkv, conv = silu(sum_k (UP_k @ E) * w_k)        (kernels/gdn_conv)
  GdnCore36   conv -> q/k L2 norms, decay, chunk solve, output, rms norm * w * sigmoid(z) = y, plus kn / U / gamma
              for the commit                                                       (kernels/gdn_core)
  GdnCommit36 S_n = exp(gamma_r) S0 + K^T (D[r,:]^T * U), r = n - 1                (kernels/gdn_commit)
"""
from __future__ import annotations

import math
import os
import struct

import torch
import ttnn

from .mesh import worker_grid

FID = getattr(ttnn.MathFidelity, os.environ.get("Q4_FID", "HiFi4"))

KDIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "kernels", "gdn_core")
NH = 32                     # GDN value heads (one per core)


def f2u(x: float) -> int:
    return struct.unpack("<I", struct.pack("<f", float(x)))[0]


class GdnCore:
    # CB index -> tiles (fp32 4 KB each unless the tensor says otherwise)
    CBS = {0: 4, 1: 4, 2: 4, 3: 1, 4: 1, 5: 16, 6: 4, 7: 4, 8: 4, 9: 4, 10: 1, 11: 4, 12: 4, 13: 1, 14: 1, 15: 1,
           16: 4, 17: 4, 18: 4, 19: 1, 20: 1, 21: 4, 22: 4, 23: 4, 24: 4, 25: 4, 26: 1, 27: 4, 28: 4, 29: 4}

    def __init__(self, dev, T: int, eps: float = 1e-6, eps_l2: float = 1e-6):
        self.dev, self.T = dev, T
        self.stage = 0                                   # ABG debug stage (see compute.cpp)
        g = worker_grid(dev)
        self.cores = [ttnn.CoreCoord(h % g.x, h // g.x) for h in range(NH)]
        self.grid = ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for c in self.cores])
        self.ct_args = [T, f2u(eps_l2), f2u(1 / math.sqrt(128)), f2u(1.0), f2u(1 / 128), f2u(eps)]
        c = torch.zeros(1, 1, 32, 128)
        c[0, 0, :, 0:32] = torch.tril(torch.ones(32, 32))
        c[0, 0, :, 32:64] = torch.tril(torch.ones(32, 32), -1)
        c[0, 0, :, 64:96] = 1.0
        c[0, 0, :, 96:128] = torch.eye(32)
        self.consts = ttnn.from_torch(c, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=dev,
                                      memory_config=ttnn.DRAM_MEMORY_CONFIG,
                                      mesh_mapper=ttnn.ReplicateTensorToMesh(dev))

    def _cbs(self, fmt: dict):
        out = []
        for idx, n in self.CBS.items():
            dt = fmt.get(idx, ttnn.float32)
            page = 4096 if dt == ttnn.float32 else 2048
            out.append(ttnn.CBDescriptor(total_size=page * n, core_ranges=self.grid,
                                         format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=idx, data_format=dt,
                                                                                     page_size=page)]))
        return out

    def __call__(self, conv, gcol, bcol, S0, z, nw, y, kn, U, ab=None, dt=None, a=None, gout=None):
        """ABG mode (ab given): alpha/beta/gamma are computed in the kernel from the ab projection [1,1,32,128] fp32 and
        the per-head dt/a values (lists of 48 floats); gamma column tiles go to gout [1,48,32,32] for the commit."""
        abg = ab is not None
        dummy = self.consts
        ins = [conv, gcol if not abg else dummy, bcol if not abg else dummy, S0, self.consts, z, nw,
               ab if abg else dummy]
        outs = [y, kn, U, gout if abg else kn]
        fmt = {0: conv.dtype, 1: conv.dtype, 2: conv.dtype, 5: S0.dtype, 7: z.dtype, 8: nw.dtype,
               16: y.dtype, 17: kn.dtype, 18: U.dtype}
        if not abg:
            fmt.update({3: gcol.dtype, 4: bcol.dtype})
        r_ct, w_ct = [], []
        for t in ins:
            r_ct += ttnn.TensorAccessorArgs(t).get_compile_time_args()
        r_ct.append(int(abg))
        for t in outs:
            w_ct += ttnn.TensorAccessorArgs(t).get_compile_time_args()
        w_ct.append(int(abg))
        r_rt, w_rt, c_rt = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
        for h, c in enumerate(self.cores):
            r_rt[c.x][c.y] = [h] + [t.buffer_address() for t in ins]
            w_rt[c.x][c.y] = [h] + [t.buffer_address() for t in outs]
            c_rt[c.x][c.y] = [h // 32, (48 + h) // 32, f2u(dt[h]), f2u(a[h])] if abg else [0, 0, 0, 0]
        cbs = self._cbs(fmt)
        if abg:
            extra = {30: (ttnn.bfloat16, 1), 31: (ttnn.float32, 4), 32: (ttnn.float32, 2), 33: (ttnn.float32, 1),
                     35: (ttnn.float32, 2), 36: (ttnn.float32, 1), 37: (ttnn.float32, 1)}
            for idx, (dtp, n) in extra.items():
                page = 4096 if dtp == ttnn.float32 else 2048
                cbs.append(ttnn.CBDescriptor(total_size=page * n, core_ranges=self.grid, format_descriptors=[
                    ttnn.CBFormatDescriptor(buffer_index=idx, data_format=dtp, page_size=page)]))
        ccfg = ttnn.ComputeConfigDescriptor(math_fidelity=FID, fp32_dest_acc_en=True)
        if abg:
            modes = [ttnn.UnpackToDestMode.Default] * 64
            for i in (31, 35, 36, 37):
                modes[i] = ttnn.UnpackToDestMode.UnpackToDestFp32
            ccfg.unpack_to_dest_mode = ttnn._ttnn.program_descriptor.VectorUnpackToDestMode(modes)
        kernels = [
            ttnn.KernelDescriptor(kernel_source=f"{KDIR}/reader.cpp", core_ranges=self.grid,
                                  compile_time_args=r_ct, runtime_args=r_rt, config=ttnn.ReaderConfigDescriptor()),
            ttnn.KernelDescriptor(kernel_source=f"{KDIR}/writer.cpp", core_ranges=self.grid,
                                  compile_time_args=w_ct, runtime_args=w_rt, config=ttnn.WriterConfigDescriptor()),
            ttnn.KernelDescriptor(kernel_source=f"{KDIR}/compute.cpp", core_ranges=self.grid,
                                  compile_time_args=self.ct_args + [int(abg), self.stage], runtime_args=c_rt, config=ccfg,
                                  defines=[("INP_FLOAT32", "1")]),     # fp32 softplus polynomial (ttnn sets it too)
        ]
        prog = ttnn.ProgramDescriptor(kernels=kernels, semaphores=[], cbs=cbs)
        return ttnn.generic_op(ins + outs, prog)

class GdnCommit:
    """the commit of the GDN state for an accepted prefix of n rows, one head per core (48 cores), exact fp32
    state update on the SFPU. Kernels: tt_qwen4/kernels/gdn_commit/*.cpp.
        c = GdnCommit(dev); c.write_sel(n)   (host, once per commit, shared by all layers)
        c(S, kn, U, gcol)                    (S updated in place)"""
    KD = os.path.join(os.path.dirname(os.path.abspath(__file__)), "kernels", "gdn_commit")
    CBS = {0: 16, 1: 4, 2: 4, 3: 1, 4: 1, 5: 1, 6: 1, 7: 1, 8: 1, 9: 1, 10: 1, 11: 1, 12: 4, 13: 4, 14: 2, 16: 2}
    EXACT = (0, 4, 6, 9, 11, 14)   # CBs read with copy_tile into fp32 dest; NOT matmul operands (they read as 0)

    def __init__(self, dev, debug: int = 0):
        self.dev = dev
        self.debug = debug
        g = worker_grid(dev)
        self.cores = [ttnn.CoreCoord(h % g.x, h // g.x) for h in range(NH)]
        self.grid = ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for c in self.cores])
        self.sel = ttnn.from_torch(torch.zeros(1, 1, 32, 64), dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=dev,
                                   memory_config=ttnn.DRAM_MEMORY_CONFIG,
                                      mesh_mapper=ttnn.ReplicateTensorToMesh(dev))

    @staticmethod
    def sel_host(n: int) -> torch.Tensor:
        t = torch.zeros(1, 1, 32, 64)
        t[0, 0, :, n - 1] = 1.0                 # SELROW: every row picks row r = n-1
        t[0, 0, :n, 32] = 1.0                   # mask column (column 0 of the second tile)
        return t

    def write_sel(self, n: int):
        ttnn.copy_host_to_device_tensor(ttnn.from_torch(self.sel_host(n), dtype=ttnn.float32,
                                                        layout=ttnn.TILE_LAYOUT), self.sel)

    def __call__(self, S, kn, U, gcol):
        ins = [S, kn, U, gcol, self.sel]
        r_ct = []
        for t in ins:
            r_ct += ttnn.TensorAccessorArgs(t).get_compile_time_args()
        w_ct = ttnn.TensorAccessorArgs(S).get_compile_time_args()
        r_rt, w_rt = ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
        for h, c in enumerate(self.cores):
            r_rt[c.x][c.y] = [h] + [t.buffer_address() for t in ins]
            w_rt[c.x][c.y] = [h, S.buffer_address()]
        # CB 7 (hi) is bf16: packing gamma into it rounds to bf16, which a TF32 matmul then reads exactly (an FPU
        # datacopy of fp32 is NOT truncated to TF32, so it cannot make the hi part)
        fmt = lambda i: (ttnn.bfloat16, 2048) if i == 7 else (ttnn.float32, 4096)
        cbs = [ttnn.CBDescriptor(total_size=fmt(i)[1] * n, core_ranges=self.grid,
                                 format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=i, data_format=fmt(i)[0],
                                                                             page_size=fmt(i)[1])])
               for i, n in self.CBS.items()]
        ccfg = ttnn.ComputeConfigDescriptor(math_fidelity=FID, fp32_dest_acc_en=True)
        modes = [ttnn.UnpackToDestMode.Default] * 64
        for i in self.EXACT:
            modes[i] = ttnn.UnpackToDestMode.UnpackToDestFp32
        ccfg.unpack_to_dest_mode = ttnn._ttnn.program_descriptor.VectorUnpackToDestMode(modes)
        ks = [ttnn.KernelDescriptor(kernel_source=f"{self.KD}/reader.cpp", core_ranges=self.grid,
                                    compile_time_args=r_ct, runtime_args=r_rt, config=ttnn.ReaderConfigDescriptor()),
              ttnn.KernelDescriptor(kernel_source=f"{self.KD}/writer.cpp", core_ranges=self.grid,
                                    compile_time_args=w_ct, runtime_args=w_rt, config=ttnn.WriterConfigDescriptor()),
              ttnn.KernelDescriptor(kernel_source=f"{self.KD}/compute.cpp", core_ranges=self.grid,
                                    compile_time_args=[self.debug], runtime_args=[], config=ccfg)]
        return ttnn.generic_op(ins, ttnn.ProgramDescriptor(kernels=ks, semaphores=[], cbs=cbs))


class GdnConv:
    """GDN causal conv over the qkv projection, one program (channel tiles spread over the cores):
    E = hist3 + SH3 @ qkv, conv = silu(sum_k (UP_k @ E) * w_k). Kernels: tt_qwen4/kernels/gdn_conv/*.cpp.
        k = GdnConv(dev); k(qkv, hist3, [w0, w1, w2, w3], conv_out, E_out)"""
    KD = os.path.join(os.path.dirname(os.path.abspath(__file__)), "kernels", "gdn_conv")

    def __init__(self, dev, ncores: int = 80):
        self.dev = dev
        g = worker_grid(dev)
        nt = 320
        per = -(-nt // ncores)
        self.work = [(j0, min(per, nt - j0)) for j0 in range(0, nt, per)]
        self.cores = [ttnn.CoreCoord(i % g.x, i // g.x) for i in range(len(self.work))]
        self.grid = ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for c in self.cores])
        c = torch.zeros(1, 1, 32, 160)
        for r in range(29):
            c[0, 0, r + 3, r] = 1.0                          # SH3: E row r+3 <- qkv row r
        for k in range(4):
            for r in range(32 - k):
                c[0, 0, r, 32 * (k + 1) + r + k] = 1.0       # UP_k: row r <- E row r+k
        self.consts = ttnn.from_torch(c, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=dev,
                                      memory_config=ttnn.DRAM_MEMORY_CONFIG,
                                      mesh_mapper=ttnn.ReplicateTensorToMesh(dev))

    def __call__(self, qkv, hist, ws, conv, E):
        ins = [qkv, hist, self.consts] + list(ws)
        r_ct, w_ct = [], []
        for t in ins:
            r_ct += ttnn.TensorAccessorArgs(t).get_compile_time_args()
        for t in (conv, E):
            w_ct += ttnn.TensorAccessorArgs(t).get_compile_time_args()
        r_rt, w_rt, c_rt = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
        for (j0, n), cc in zip(self.work, self.cores):
            r_rt[cc.x][cc.y] = [j0, n] + [t.buffer_address() for t in ins]
            w_rt[cc.x][cc.y] = [j0, n, conv.buffer_address(), E.buffer_address()]
            c_rt[cc.x][cc.y] = [n]
        sizes = {0: 2, 1: 2, 2: 5, 3: 8, 4: 1, 5: 1, 6: 4, 7: 1, 16: 2, 17: 2}
        cbs = [ttnn.CBDescriptor(total_size=4096 * n, core_ranges=self.grid, format_descriptors=[
            ttnn.CBFormatDescriptor(buffer_index=i, data_format=ttnn.float32, page_size=4096)]) for i, n in sizes.items()]
        ccfg = ttnn.ComputeConfigDescriptor(math_fidelity=FID, fp32_dest_acc_en=True)
        modes = [ttnn.UnpackToDestMode.Default] * 64
        for i in (1, 4, 6):
            modes[i] = ttnn.UnpackToDestMode.UnpackToDestFp32
        ccfg.unpack_to_dest_mode = ttnn._ttnn.program_descriptor.VectorUnpackToDestMode(modes)
        ks = [ttnn.KernelDescriptor(kernel_source=f"{self.KD}/reader.cpp", core_ranges=self.grid,
                                    compile_time_args=r_ct, runtime_args=r_rt, config=ttnn.ReaderConfigDescriptor()),
              ttnn.KernelDescriptor(kernel_source=f"{self.KD}/writer.cpp", core_ranges=self.grid,
                                    compile_time_args=w_ct, runtime_args=w_rt, config=ttnn.WriterConfigDescriptor()),
              ttnn.KernelDescriptor(kernel_source=f"{self.KD}/compute.cpp", core_ranges=self.grid,
                                    compile_time_args=[], runtime_args=c_rt, config=ccfg)]
        return ttnn.generic_op(ins + [conv, E], ttnn.ProgramDescriptor(kernels=ks, semaphores=[], cbs=cbs))




def pcc(a, b):
    a, b = a.double().flatten(), b.double().flatten()
    return float(torch.corrcoef(torch.stack([a, b]))[0, 1])




KDIR36 = KDIR


class GdnCore36(GdnCore):
    CBS = {k: v for k, v in GdnCore.CBS.items() if k not in (25, 29)}     # 32 buffers on Wormhole: see gdn_core/compute.cpp

    def __init__(self, dev, T: int, eps: float = 1e-6, eps_l2: float = 1e-6, nh: int = NH):
        """nh: value heads on this chip (32 / chips), one a core"""
        super().__init__(dev, T, eps, eps_l2)
        g = worker_grid(dev)
        self.nh = nh
        self.cores = [ttnn.CoreCoord(h % g.x, h // g.x) for h in range(nh)]
        self.grid = ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for c in self.cores])

    def __call__(self, conv, S0, z, nw, y, kn, U, ab, dt, a, gout, z_off: int = 0, ab_off: int = 0):
        """ABG mode only: conv [1,1,32,8192], S0 [1,32,128,128], z [1,1,32,4096], nw [1,1,1|32,128], ab [1,1,32,64]
        (fp32 TILE; the sizes for 32 heads); dt / a: per chip, one float a head; outputs y [1,1,32,4096], kn / U [1,32,32,128], gout [1,32,32,32]."""
        dummy = self.consts
        ins = [conv, dummy, dummy, S0, self.consts, z, nw, ab]
        outs = [y, kn, U, gout]
        fmt = {0: conv.dtype, 1: conv.dtype, 2: conv.dtype, 5: S0.dtype, 7: z.dtype, 8: nw.dtype,
               16: y.dtype, 17: kn.dtype, 18: U.dtype}
        r_ct, w_ct = [], []
        for t in ins:
            r_ct += ttnn.TensorAccessorArgs(t).get_compile_time_args()
        r_ct += [1, self.nh // 2 * 4]
        for t in outs:
            w_ct += ttnn.TensorAccessorArgs(t).get_compile_time_args()
        w_ct.append(1)
        r_rt, w_rt, c_rt = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), [ttnn.RuntimeArgs() for _ in dt]
        for h, c in enumerate(self.cores):
            r_rt[c.x][c.y] = [h] + [t.buffer_address() for t in ins] + [z_off, ab_off]
            w_rt[c.x][c.y] = [h] + [t.buffer_address() for t in outs]
            for i in range(len(dt)):
                c_rt[i][c.x][c.y] = [0, 1, f2u(dt[i][h]), f2u(a[i][h])]
        cbs = self._cbs(fmt)
        extra = {30: (ttnn.bfloat16, 1), 31: (ttnn.float32, 2), 25: (ttnn.float32, 2), 29: (ttnn.float32, 2)}
        for idx, (dtp, n) in extra.items():
            page = 4096 if dtp == ttnn.float32 else 2048
            cbs.append(ttnn.CBDescriptor(total_size=page * n, core_ranges=self.grid, format_descriptors=[
                ttnn.CBFormatDescriptor(buffer_index=idx, data_format=dtp, page_size=page)]))
        ccfg = ttnn.ComputeConfigDescriptor(math_fidelity=FID, fp32_dest_acc_en=True)
        modes = [ttnn.UnpackToDestMode.Default] * 64
        for i in (31, 25, 29):
            modes[i] = ttnn.UnpackToDestMode.UnpackToDestFp32
        ccfg.unpack_to_dest_mode = ttnn._ttnn.program_descriptor.VectorUnpackToDestMode(modes)
        def program(i):                                    # the decay constants are the only thing that differs between the chips
            ks = [
                ttnn.KernelDescriptor(kernel_source=f"{KDIR36}/reader.cpp", core_ranges=self.grid,
                                      compile_time_args=r_ct, runtime_args=r_rt, config=ttnn.ReaderConfigDescriptor()),
                ttnn.KernelDescriptor(kernel_source=f"{KDIR36}/writer.cpp", core_ranges=self.grid,
                                      compile_time_args=w_ct, runtime_args=w_rt, config=ttnn.WriterConfigDescriptor()),
                ttnn.KernelDescriptor(kernel_source=f"{KDIR36}/compute.cpp", core_ranges=self.grid,
                                      compile_time_args=self.ct_args + [1, self.stage], runtime_args=c_rt[i], config=ccfg,
                                      defines=[("INP_FLOAT32", "1")]),
            ]
            return ttnn.ProgramDescriptor(kernels=ks, semaphores=[], cbs=cbs)
        if len(dt) == 1:
            return ttnn.generic_op(ins + outs, program(0))
        at = lambda i: ttnn.MeshCoordinateRange(ttnn.MeshCoordinate(0, i), ttnn.MeshCoordinate(0, i))
        return ttnn.generic_op(ins + outs, ttnn.MeshProgramDescriptor({at(i): program(i) for i in range(len(dt))}))


class GdnCommit36(GdnCommit):
    def __init__(self, dev, debug: int = 0, nh: int = NH):
        super().__init__(dev, debug)
        g = worker_grid(dev)
        self.cores = [ttnn.CoreCoord(h % g.x, h // g.x) for h in range(nh)]
        self.grid = ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for c in self.cores])


class GdnConv36(GdnConv):
    def __init__(self, dev, ncores: int = 64, nt: int = 256):
        """nt: channel tiles on this chip (256 = all 8192 channels)"""
        g = worker_grid(dev)
        ncores = min(ncores, g.x * g.y)
        super().__init__(dev, ncores)
        per = -(-nt // ncores)
        self.work = [(j0, min(per, nt - j0)) for j0 in range(0, nt, per)]
        self.cores = [ttnn.CoreCoord(i % g.x, i // g.x) for i in range(len(self.work))]
        self.grid = ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for c in self.cores])


class GdnHist:
    """after a commit of n tokens: rows n..n+2 of the conv rows E -> rows 0..2 of hist3 (kernels/gdn_hist.cpp). Moves bits, no math."""

    def __init__(self, dev, nt: int, ncores: int = 64):
        g = worker_grid(dev)
        per = -(-nt // min(ncores, g.x * g.y))
        self.work = [(j0, min(per, nt - j0)) for j0 in range(0, nt, per)]
        self.cores = [ttnn.CoreCoord(i % g.x, i // g.x) for i in range(len(self.work))]
        self.grid, self.per = ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for c in self.cores]), per

    def __call__(self, E, hist, sel):
        """E, hist: fp32 TILE [1,1,32,W]; sel: fp32 row-major [1,1,32,32], row 0 = one-hot at column n"""
        ins, ct, rt = [E, hist, sel], [], ttnn.RuntimeArgs()
        for t in ins:
            ct += ttnn.TensorAccessorArgs(t).get_compile_time_args()
        for (j0, n), c in zip(self.work, self.cores):
            rt[c.x][c.y] = [j0, n] + [t.buffer_address() for t in ins]
        size = 2 * self.per * 4096
        cb = ttnn.CBDescriptor(total_size=size, core_ranges=self.grid, format_descriptors=[
            ttnn.CBFormatDescriptor(buffer_index=0, data_format=ttnn.float32, page_size=size)])
        k = ttnn.KernelDescriptor(kernel_source=os.path.join(os.path.dirname(KDIR), "gdn_hist.cpp"), core_ranges=self.grid,
                                  compile_time_args=ct, runtime_args=rt, config=ttnn.ReaderConfigDescriptor())
        return ttnn.generic_op([E, sel, hist], ttnn.ProgramDescriptor(kernels=[k], semaphores=[], cbs=[cb]))


def reference(conv, gam, beta, S0, z, nw, T, eps=1e-6, eps_l2=1e-6):
    """float64, Qwen4 = Qwen3.6 shapes, sigmoid output gate: conv [32,8192], gam/beta [32,32], S0 [32,128,128], z [32,4096], nw [128]"""
    import math
    d = torch.float64
    hd = conv.to(d).reshape(32, 64, 128).permute(1, 0, 2)
    q = hd[:16].repeat_interleave(2, 0)
    k = hd[16:32].repeat_interleave(2, 0)
    v = hd[32:64]
    q = q / torch.sqrt((q * q).sum(-1, keepdim=True) + eps_l2) / math.sqrt(128)
    k = k / torch.sqrt((k * k).sum(-1, keepdim=True) + eps_l2)
    g = gam.to(d).T[:, :, None]
    b = beta.to(d).T[:, :, None]
    tril = torch.tril(torch.ones(32, 32, dtype=d))
    D = torch.exp((g - g.transpose(1, 2)) * tril) * tril
    A = (k @ k.transpose(1, 2)) * D * torch.tril(torch.ones(32, 32, dtype=d), -1) * b
    eG = torch.exp(g)
    S = S0.to(d)
    VB = (v - (k @ S) * eG) * b
    U = VB.clone()
    for _ in range(T - 1):
        U = VB - A @ U
    O = (q @ S) * eG + ((q @ k.transpose(1, 2)) * D) @ U
    O = O / torch.sqrt((O * O).mean(-1, keepdim=True) + eps) * nw.to(d)
    zz = z.to(d).reshape(32, 32, 128).permute(1, 0, 2)
    y = (O * torch.nn.functional.sigmoid(zz)).permute(1, 0, 2).reshape(32, 4096)
    return y, k, U
