"""Real weights from what the server already holds (~/llm-serve): dense weights from Lottolabs' hf/ folder (official values), the
n-gram table in int8, and the BFP4 GPTQ experts in the first server's layout (q4/cache/experts_ec32: 32 experts a file, both chips).
The experts are rearranged on the card by moving whole tiles, so no value changes and nothing is written to disk."""
from __future__ import annotations

import json
import mmap
import os

import numpy as np
import torch
import ttnn

from ref.weights import MTP_LAYER, Weights

from .weights import _SH, _Base, _tile

LLM = os.path.expanduser(os.environ.get("LLM_SERVE", "~/llm-serve"))
DRAM = ttnn.DRAM_MEMORY_CONFIG


class ServerSource(_Base):
    def __init__(self, hf=f"{LLM}/ext/lottolabs/hf", table=f"{LLM}/ext/lottolabs/ple_int8", experts=f"{LLM}/q4/cache/experts_ec32",
                 drafts=f"{LLM}/q4/cache/experts_mtp"):
        self.W, self.experts, self.drafts = Weights(hf), experts, drafts
        self.cfg = self.W.cfg
        self.n_experts = self.cfg["num_experts"]
        meta = json.load(open(f"{table}/ple_int8_meta.json"))
        self.q = np.memmap(f"{table}/ple_int8.bin", dtype=np.int8, mode="r", shape=(meta["total_rows"], meta["head_dim"]))
        self.s = np.fromfile(f"{table}/ple_scales.bin", dtype=np.float16)                      # 0.3 GB
        assert self.s.shape == (meta["total_rows"],)
        self.q._mmap.madvise(mmap.MADV_RANDOM)                                                  # else each row brings 128 KB with it

    def has(self, name):
        return self.W.has(name)

    def t(self, name):
        return self.W.t(name)

    def rows(self, name, ids):
        return self.W.rows(name, ids)

    def dense_tile(self, name):
        w = self.t(name)
        return _tile(w.T.reshape(1, 1, w.shape[1], w.shape[0]), "bfp8")

    def want(self, ids):
        """ask the disk for these table rows, all at once, and do not wait"""
        for p in set((np.asarray(ids, dtype=np.int64).ravel() * self.q.shape[1] // mmap.PAGESIZE).tolist()):
            self.q._mmap.madvise(mmap.MADV_WILLNEED, p * mmap.PAGESIZE, mmap.PAGESIZE)

    def ngram_rows(self, ids, layer=1):
        i = np.asarray(ids, dtype=np.int64).ravel()
        self.want(i)
        return torch.from_numpy(np.take(self.q, i, 0).astype(np.float32) * np.take(self.s, i).astype(np.float32)[:, None])       # np.take lets other threads run

    def shared_tile(self, L, kind):
        g, u, d = (self.t(f"layers.{L}.mlp.shared_expert.{n}_proj.weight") for n in ("gate", "up", "down"))
        return _tile((torch.cat([g, u], 0) if kind == "gate_up" else d).T[None, None], "bfp8")

    def card_experts(self, dev, L, kind):
        """[1, 128, 2048, 1024] (gate | up) or [1, 128, 512, 2048]: each chip's own 128 experts"""
        if L == MTP_LAYER:
            return ttnn.to_device(ttnn.load_tensor(self.draft_experts(kind)), dev, memory_config=DRAM)
        put = lambda j, k: ttnn.to_device(ttnn.load_tensor(f"{self.experts}/L{L:02d}_c{j}_{k}.tensorbin"), dev, memory_config=DRAM)
        parts = []
        for j in range(4):
            if kind == "down":
                parts.append(ttnn.reshape(put(j, "d"), [1, 32, 512, 2048]))
                continue
            g, u = put(j, "g"), put(j, "u")
            cut = lambda t, i: ttnn.slice(t, [0, 0, 0, i * 512], [1, 1, 2048, (i + 1) * 512])
            es = [ttnn.concat([cut(g, i), cut(u, i)], dim=3, memory_config=DRAM) for i in range(32)]
            parts.append(ttnn.concat(es, dim=1, memory_config=DRAM))
            for t in es + [g, u]:
                ttnn.deallocate(t)
        out = ttnn.concat(parts, dim=1, memory_config=DRAM)
        for t in parts:
            ttnn.deallocate(t)
        return out

    def draft_experts(self, kind):
        """the draft layer's experts: the official values rounded to BFP4 (drafts lose nothing by it, tests/mtp_accept.py); made once -> file"""
        f = f"{self.drafts}/L{MTP_LAYER}_{kind}.tensorbin"
        if not os.path.exists(f):
            os.makedirs(self.drafts, exist_ok=True)
            w = self.t(f"layers.{MTP_LAYER}.mlp.experts.{'gate_up' if kind == 'gate_up' else 'down'}_proj").transpose(1, 2)
            hs = [ttnn.from_torch(h.contiguous()[None], dtype=ttnn.bfloat4_b, layout=ttnn.TILE_LAYOUT) for h in w.chunk(2)]
            tmp = f"{f}.{os.getpid()}.tensorbin"
            ttnn.dump_tensor(tmp, ttnn.from_host_shards(hs, ttnn.MeshShape(1, 2)))
            os.rename(tmp, f)
        return f
