"""n300 helpers: two Wormhole chips as a 1x2 mesh. Split over the chips: experts (128 a chip), attention and recurrent heads with their caches
and states, the output table (by vocabulary). On both chips: hyper-connections, router, n-gram block, block keys of the sparse attention."""
from __future__ import annotations

import os

import torch
import ttnn


def worker_grid(dev):
    """the worker grid: 8 x 7 on the card (ROW dispatch); Q4_ROWS=7 gives the same grid on the 8 x 8 simulator"""
    g = dev.compute_with_storage_grid_size()
    return ttnn.CoreCoord(min(g.x, 8), min(g.y, int(os.environ.get("Q4_ROWS", g.y))))


def to_host(t) -> torch.Tensor:
    """a replicated (or host) tensor -> torch, from the first chip"""
    return ttnn.to_torch(ttnn.get_device_tensors(t)[0])


def per_chip_host(t, n: int) -> list:
    """the first n chips' own tensors -> torch"""
    return [ttnn.to_torch(q) for q in ttnn.get_device_tensors(t)[:n]]


def _xsum():
    return os.environ.get("Q4_XSUM", "host" if os.environ.get("TT_METAL_SIMULATOR") else "fabric")


def open_n300(chips: int = 2, **kw):
    if chips > 1 and _xsum() == "fabric":
        ttnn.set_fabric_config(ttnn.FabricConfig.FABRIC_1D)
    return ttnn.open_mesh_device(ttnn.MeshShape(1, chips), **kw)


def per_chip(dev, hosts: list):
    """one host tensor per chip (already in its device format, so nothing is requantized) -> one mesh tensor"""
    if len(hosts) == 1:
        return ttnn.to_device(hosts[0], dev, memory_config=ttnn.DRAM_MEMORY_CONFIG)
    return ttnn.to_device(ttnn.from_host_shards(hosts, dev.shape), dev, memory_config=ttnn.DRAM_MEMORY_CONFIG)


def pick(rows, ix):
    """the value of rows [1,1,T,V] (fp32 row-major) at column ix[r] of every row -> fp32 row-major [1,1,1,32], T values"""
    dev, (T, V) = rows.device(), (rows.shape[-2], rows.shape[-1])
    out = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, 1, 32]), ttnn.float32, ttnn.ROW_MAJOR_LAYOUT, dev, ttnn.DRAM_MEMORY_CONFIG)
    core = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(0, 0))])
    ct, rt = [T, V, ix.shape[-1]], ttnn.RuntimeArgs()
    for t in (rows, ix, out):
        ct += ttnn.TensorAccessorArgs(t).get_compile_time_args()
    rt[0][0] = [t.buffer_address() for t in (rows, ix, out)]
    cb = ttnn.CBDescriptor(total_size=4096, core_ranges=core, format_descriptors=[
        ttnn.CBFormatDescriptor(buffer_index=0, data_format=ttnn.uint32, page_size=4096)])
    k = ttnn.KernelDescriptor(kernel_source=os.path.join(os.path.dirname(os.path.abspath(__file__)), "kernels", "pick.cpp"), core_ranges=core,
                              compile_time_args=ct, runtime_args=rt, config=ttnn.ReaderConfigDescriptor())
    ttnn.generic_op([rows, ix, out], ttnn.ProgramDescriptor(kernels=[k], semaphores=[], cbs=[cb]))
    return out


def cross_chip_gather(part, out):
    """the chips' parts [1,1,a,b], one after the other -> [1,chips,a,b] in L1 on every chip; out: a buffer for that, used where there is no link"""
    if len(ttnn.get_device_tensors(part)) == 1:
        return part
    if _xsum() == "fabric":
        return ttnn.all_gather(part, dim=1, cluster_axis=1, topology=ttnn.Topology.Linear, num_links=1, memory_config=ttnn.L1_MEMORY_CONFIG)
    s = torch.cat([ttnn.to_torch(t) for t in ttnn.get_device_tensors(part)], 1)
    ttnn.copy_host_to_device_tensor(ttnn.from_torch(s, dtype=part.dtype, layout=part.layout), out)
    return out


def cross_chip_sum(part, out):
    """out <- sum of the chips' fp32 partials. fabric (default on the card): over the chip-to-chip link, exact
    float32 add; host (default on the simulator, where the link does not work): through the host"""
    ts = ttnn.get_device_tensors(part)
    if len(ts) == 1:
        return ttnn.copy(part, out)
    if _xsum() == "fabric":            # not all_reduce: it adds at lower precision (error 5e-3); ttnn 0.84.0 ignores num_links and topology
        a = ttnn.all_gather(part, dim=1, cluster_axis=1, topology=ttnn.Topology.Linear, num_links=1)
        n = part.shape[-1]
        return ttnn.add(ttnn.slice(a, [0, 0, 0, 0], [1, 1, 32, n]), ttnn.slice(a, [0, 1, 0, 0], [1, 2, 32, n]), output_tensor=out)
    s = sum(ttnn.to_torch(t) for t in ts)
    ttnn.copy_host_to_device_tensor(ttnn.from_torch(s, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT), out)
    return out
