"""Model state <-> host memory (n300 server). Recurrent part: GDN state and conv history of 30 layers, the n-gram conv history and the last 32
raw indexer keys. Positional part: attention K/V (twice below 2,080 tokens) and block keys, whose rows < b stay valid for any text that starts with the same b tokens.
Each chip holds its own heads; every tensor is saved from both chips. Copies are raw tiles, so a restored state is bit-identical. No device memory is allocated."""
from __future__ import annotations

import copy

import ttnn


def rec_tensors(m) -> list:
    return [t for L in m.gdn_layers for t in (m.Sg[L], m.hist3[L])] + [m.hist9] + [m.ikr[L] for L in m.attn_layers]


def kv_tensors(m) -> list:
    return [t for L in m.attn_layers for t in (m.kc[L], m.vc[L], m.bk[L], m.kd[L], m.vd[L])]


def save(tensors) -> list:
    return [ttnn.from_device(t) for t in tensors]


def load(saved, tensors):
    for h, t in zip(saved, tensors):
        ttnn.copy_host_to_device_tensor(h, t)


def ple(m):
    return copy.deepcopy(m.ple_state)
