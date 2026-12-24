"""Routed experts of Qwen4-35B-A3B on the n300: 256 experts split 128 a chip, only the routed ones are read and computed.

Ported from SunandBean/tt-qwen4-35b-a3b-p100a tt_qwen4/kmoe.py (Apache-2.0, one Blackhole chip) to a 1x2 Wormhole mesh:
the router keeps each chip's own picks (kernels/route_n300.cpp), the core lists follow the worker grid, and program B spreads
the 64 output tiles over whatever cores there are. forward() returns each chip's partial; the caller adds the two.

Weights, per chip and unpadded: gu [1, 128, 2048, 1024] (gate | up) and dn [1, 128, 512, 2048] in BFP4, and the shared expert
as local slot 128 in BFP8: gs [1, 1, 2048, 1024], ds [1, 1, 512, 2048]. Router input: fp32 logits [1, 1, 32, 288], column 256 = shared-expert gate.
"""
import os
import torch
import ttnn

from .mesh import worker_grid

KDIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "kernels")
H, F, NE, CTL_WORDS = 2048, 512, 256, 1024
PAGE = {ttnn.bfloat16: 2048, ttnn.float32: 4096, ttnn.bfloat4_b: 576, ttnn.bfloat8_b: 1088, ttnn.uint32: 4096}


def _cb(idx, dt, n, grid, page=None):
    page = page or PAGE[dt]
    return ttnn.CBDescriptor(total_size=page * n, core_ranges=grid, format_descriptors=[
        ttnn.CBFormatDescriptor(buffer_index=idx, data_format=dt, page_size=page)])


def _grid(cores):
    return ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for c in cores])


def _ct(*tensors):
    out = []
    for t in tensors:
        out += ttnn.TensorAccessorArgs(t).get_compile_time_args()
    return out


class RoutedExperts:
    def __init__(self, dev, max_active=9, fidelity=ttnn.MathFidelity.HiFi3, chunk=8, kc=4, max_cores=None):
        """max_active: most distinct experts a chip can meet in one pass (9 = top 8 + shared for one row).
        fidelity: HiFi3 on purpose. BFP4 x bf16 truncates: on Wormhole LoFi shrinks the output by 6 %, HiFi2 by 2 %, HiFi3 by
        0.3 % (same as HiFi4). PCC does not see it, so check the gain as well."""
        self.dev, self.fid, self.chunk, self.kc = dev, fidelity, chunk, kc
        self.nchips = dev.get_num_devices()
        self.per_chip = NE // self.nchips
        g = worker_grid(dev)
        n = min(g.x * g.y, max_cores or 64, 64)
        allc = [ttnn.CoreCoord(i % g.x, i // g.x) for i in range(g.x * g.y)]
        self.cores_a = allc[:n]
        self.nq = next(q for q in (1, 2, 4) if (H // 32) // q <= n)          # output tiles a core in program B
        self.cores_b = allc[:(H // 32) // self.nq]
        self.core_r = allc[-1]
        self.info = ttnn.from_torch(torch.tensor([[c] + [0] * 7 for c in range(self.nchips)], dtype=torch.int32).reshape(
            self.nchips, 1, 1, 8), dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, device=dev,
            memory_config=ttnn.DRAM_MEMORY_CONFIG, mesh_mapper=ttnn.ShardTensorToMesh(dev, dim=0))
        self.hbuf = self._zeros((1, max_active, 32, F), ttnn.bfloat16, ttnn.L1_MEMORY_CONFIG)
        self.max_active = max_active
        self.ctl = self._zeros((1, 1, 1, CTL_WORDS), ttnn.uint32, ttnn.DRAM_MEMORY_CONFIG, ttnn.ROW_MAJOR_LAYOUT)

    def _zeros(self, shape, dt, mc, layout=ttnn.TILE_LAYOUT):
        t = torch.zeros(shape, dtype=torch.int32 if dt == ttnn.uint32 else torch.float32)
        return ttnn.from_torch(t, dtype=dt, layout=layout, device=self.dev, memory_config=mc,
                               mesh_mapper=ttnn.ReplicateTensorToMesh(self.dev))

    def load(self, gate, up, down, shared):
        """gate, up [256, 512, 2048], down [256, 2048, 512] (HF Linear layout), shared = the same three for the shared expert."""
        gu, dn = [], []
        for c in range(self.nchips):
            s = slice(c * self.per_chip, (c + 1) * self.per_chip)
            g, u, d = (w[s] for w in (gate, up, down))
            gu.append(torch.cat([g, u], 1).transpose(1, 2)); dn.append(d.transpose(1, 2))
        def put(ts):
            return ttnn.from_torch(torch.stack(ts), dtype=ttnn.bfloat4_b, layout=ttnn.TILE_LAYOUT, device=self.dev,
                                   memory_config=ttnn.DRAM_MEMORY_CONFIG, mesh_mapper=ttnn.ShardTensorToMesh(self.dev, dim=0))
        g, u, d = shared
        put8 = lambda t: ttnn.from_torch(t.T[None, None].contiguous(), dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT, device=self.dev,
                                         memory_config=ttnn.DRAM_MEMORY_CONFIG, mesh_mapper=ttnn.ReplicateTensorToMesh(self.dev))
        return put(gu), put(dn), put8(torch.cat([g, u], 0)), put8(d)

    def _run(self, ins, outs, kernels, cbs):
        return ttnn.generic_op(ins + outs, ttnn.ProgramDescriptor(kernels=kernels, semaphores=[], cbs=cbs))

    def route(self, logits, T=1):
        g, c = _grid([self.core_r]), self.core_r
        rt = ttnn.RuntimeArgs()
        rt[c.x][c.y] = [logits.buffer_address(), self.ctl.buffer_address(), self.info.buffer_address()]
        k = ttnn.KernelDescriptor(kernel_source=f"{KDIR}/route_n300.cpp", core_ranges=g,
                                  compile_time_args=[T, 1, self.per_chip] + _ct(logits, self.ctl, self.info),
                                  runtime_args=rt, config=ttnn.ReaderConfigDescriptor())
        self._run([logits, self.info], [self.ctl], [k], [_cb(0, ttnn.float32, NE // 32 + 1, g), _cb(1, ttnn.uint32, 1, g)])
        return self.ctl

    def route_rows(self, logits, T, nvalid):
        """the same control row as route(), one core per row (12 us of work each) and a short merge; rows >= nvalid[0] get no experts"""
        g = worker_grid(self.dev)
        if not hasattr(self, "picks"):
            self.picks = self._zeros((1, 1, 32, 32), ttnn.uint32, ttnn.DRAM_MEMORY_CONFIG, ttnn.ROW_MAJOR_LAYOUT)
        cores, rt = [ttnn.CoreCoord(r % g.x, r // g.x) for r in range(T)], ttnn.RuntimeArgs()
        for r, c in enumerate(cores):
            rt[c.x][c.y] = [r, logits.buffer_address(), self.picks.buffer_address(), nvalid.buffer_address()]
        grid = _grid(cores)
        k = ttnn.KernelDescriptor(kernel_source=f"{KDIR}/route_rows.cpp", core_ranges=grid, compile_time_args=[1] + _ct(logits, self.picks, nvalid),
                                  runtime_args=rt, config=ttnn.ReaderConfigDescriptor())
        self._run([logits, nvalid], [self.picks], [k], [_cb(0, ttnn.float32, 1, grid), _cb(1, ttnn.uint32, 1, grid)])
        c, grid, rt = self.core_r, _grid([self.core_r]), ttnn.RuntimeArgs()
        rt[c.x][c.y] = [t.buffer_address() for t in (self.picks, self.ctl, self.info)]
        k = ttnn.KernelDescriptor(kernel_source=f"{KDIR}/route_merge.cpp", core_ranges=grid,
                                  compile_time_args=[T, self.per_chip] + _ct(self.picks, self.ctl, self.info),
                                  runtime_args=rt, config=ttnn.ReaderConfigDescriptor())
        self._run([self.picks, self.info], [self.ctl], [k], [_cb(0, ttnn.uint32, 3, grid)])
        return self.ctl

    def experts(self, x, gu, dn, gs, ds, y):
        """x bf16 TILE [1, 1, 32, 2048] (rows >= T zero) -> y fp32 TILE, same shape: this chip's part of the MoE output"""
        D, ctl, h = f"{KDIR}/moe", self.ctl, self.hbuf
        comp = ttnn.ComputeConfigDescriptor(math_fidelity=self.fid, fp32_dest_acc_en=True)
        s8 = ("SHARED8", str(self.per_chip))
        defs = [("A_CHUNK", str(self.chunk)), ("DUALNOC", "1"), s8]
        r, w, c_ = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
        n = len(self.cores_a)
        for i, c in enumerate(self.cores_a):
            r[c.x][c.y] = [i, n, x.buffer_address(), gu.buffer_address(), ctl.buffer_address(), gs.buffer_address()]
            w[c.x][c.y] = [i, n, h.buffer_address(), gu.buffer_address(), gs.buffer_address()]
            c_[c.x][c.y] = [i, n]
        g = _grid(self.cores_a)
        cbs = [_cb(0, ttnn.bfloat16, H // 32, g), _cb(1, gu.dtype, 2 * self.chunk, g), _cb(2, gu.dtype, 2 * self.chunk, g),
               _cb(3, ttnn.float32, 2, g), _cb(4, ttnn.uint32, 1, g)] + [_cb(i, ttnn.float32, 1, g) for i in (5, 6, 7, 8)] + \
              [_cb(9, gs.dtype, 2 * self.chunk, g), _cb(10, gs.dtype, 2 * self.chunk, g), _cb(16, ttnn.bfloat16, 2, g)]
        def kd(src, ct, rt, cfg, d): return ttnn.KernelDescriptor(kernel_source=f"{D}/{src}.cpp", core_ranges=g,
                                                                  compile_time_args=ct, runtime_args=rt, config=cfg, defines=d)
        self._run([x, gu, ctl, gs], [h], [kd("a_reader", _ct(x, gu, ctl, gs), r, ttnn.ReaderConfigDescriptor(), defs),
                                      kd("a_writer", _ct(h, gu, gs), w, ttnn.WriterConfigDescriptor(), defs),
                                      kd("a_compute", [], c_, comp, defs)], cbs)
        nq, g = self.nq, _grid(self.cores_b)
        defs = [("B_KC", str(self.kc)), s8]
        r, w = ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
        for i, c in enumerate(self.cores_b):
            r[c.x][c.y] = [i * nq, h.buffer_address(), dn.buffer_address(), ctl.buffer_address(), ds.buffer_address()]
            w[c.x][c.y] = [i * nq, y.buffer_address()]
        cbs = [_cb(0, ttnn.bfloat16, 2 * self.kc, g), _cb(1, dn.dtype, 2 * self.kc * nq, g), _cb(4, ttnn.uint32, 1, g),
               _cb(5, ds.dtype, 2 * self.kc * nq, g), _cb(16, y.dtype, nq, g)]
        self._run([h, dn, ctl, ds], [y], [kd("b_reader", [nq] + _ct(h, dn, ctl, ds), r, ttnn.ReaderConfigDescriptor(), defs),
                                      kd("b_writer", [nq] + _ct(y), w, ttnn.WriterConfigDescriptor(), defs),
                                      kd("b_compute", [nq], ttnn.RuntimeArgs(), comp, defs)], cbs)
        return y
