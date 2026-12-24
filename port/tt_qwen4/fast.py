"""Qwen4-35B-A3B on the two chips of an n300 (or on one chip), traced: a T-row pass over persistent state, then commit(n).

Design from tt-qwen3.6-35b-a3b-p100a tt_qwen36/q36/model.py (same author): a pass reads T consecutive tokens at
positions pos..pos+T-1 through all 40 layers and the LM head without moving the recurrent state; commit(n) keeps the
first n rows (GDN state + conv history, PLE conv history, position). Pass and commit are each one trace. Qwen4 parts on
top of it (formulas: ref/model.py):
  - hyper-connections: the residual is one fp32 [1,4,32,2048] tensor (4 branches x 32 rows), read/write as in
    tt_qwen4/model.py; rows >= T are zeroed after every write.
  - PLE (layer 1) on the card: the host only looks up the n-gram table rows of the T tokens (known before the pass)
    and writes them with the embedding rows into one input buffer; key / value projections, gate, the dilated causal
    conv (taps t-9, t-6, t-3, t over a 9-row history) run on the card.
  - attention: chip c holds K/V head c and the query heads that use it. K/V rows go to a cache with one page per block of 4 positions
    (kkv.py) and, for the first 2,080 positions, also to a tiled copy for the dense path. While every row's complete 4-token blocks fit the
    2,048-token budget (pos + T <= 2,051) QSA is dense: paged SDPA. Past that kqsa.py scores the block keys on all cores, keeps the best 512
    blocks (stable order, as the reference), packs their K/V and attends over those. Two traces, one for each case.
  - layers split by head: every chip multiplies its share of the output matrix, one cross-chip sum per layer (mesh.py) joins them. On both
    chips in full: hyper-connections, router, n-gram block, indexer and block keys.
  - GDN: the chunk form of the gated delta rule over the T rows (ops path of q36/model.py, see its docstring), with
    Qwen4's sigmoid output gate.
Host per pass: one write of embedding + n-gram rows, one of the RoPE rows, one of the positions; one argmax read.
"""
from __future__ import annotations

from collections import deque
import math
import os
import time

import numpy as np
import torch
import ttnn

from .mesh import cross_chip_gather, cross_chip_sum, per_chip, per_chip_host, pick, to_host, worker_grid

from ref.model import PLEState
from ref.weights import MTP_LAYER

from .khead import best_rows, logit_rows
from .kkv import KvWrite, page_words
from .kqsa import QsaGather, QsaScore, gather_rows, key_mask, packed_attention
from .model import DRAM, RM, TILE, Qwen4Card

NB = 32          # KV page size


class Residual:
    """the 4-branch residual during a pass: read(w) gives a layer its input, write(y) adds its output. With khc.HcStep (few rows) or khcx.HcWide a write waits
    for the next read and goes into the same program."""

    def __init__(self, m, R):
        self.m, self.R, self.w, self.cc, self.y, self.hs = m, R, None, None, None, m.hs or m.hx
        if self.hs is not None:
            self.R = ttnn.copy(R, self.hs.R)

    def read(self, w, router=None, share=False):
        """router: the step also picks the experts (Qwen4Fast.moe_t with self.ms); share: it leaves the input on all cores (gdn_t with self.gs)"""
        m = self.m
        self.w = w
        if self.hs is None:
            x, self.cc = m.hc_read(self.R, w)
            return x
        y, self.y = self.y, None
        return self.hs(w["dnw"], w["up"], w["wfull"], y, router=router, share=share)

    def write(self, y):
        if self.hs is None:
            self.R = self.m.hc_write(self.R, self.cc, y, self.w)
        else:
            self.y = y

    def get(self):
        if self.y is not None:
            self.m.hw(self.R, self.y, self.hs.cc, self.R)
            self.y = None
        return self.R if self.hs is None else ttnn.to_memory_config(self.R, DRAM)

    def set(self, R):
        self.R = R if self.hs is None else ttnn.copy(R, self.R)


class Qwen4Fast(Qwen4Card):
    def __init__(self, dev, src, T: int = 1, max_ctx: int = 32768, n_layers: int | None = None, verbose: bool = True,
                 mtp: bool = False):
        self.T = T
        self.mtp_on = mtp                     # the draft layer (the checkpoint's MTP block, layer 40) and its pass (seg_draft)
        assert not mtp or T == 2, "drafts: a pass is a token and the draft of the next one"
        assert 1 <= T <= 23, "T rows per pass: 1..23 (PLE conv: 9 history rows + T rows in one 32-row tile)"
        self.always_qsa = False               # prompt reader (sibling): every pass through the on-card QSA path
        self.force_qsa = False
        self._ahead = deque()                # passes the card has not finished, see commit()
        self.probe = {}                      # tests: keys the last row attended to, per layer
        fz = os.environ.get("Q4_FUSED", "gdn,hcw,fold,bsum,hcr")                  # see _alloc; _hc needs it at load
        self.fz = set() if fz == "0" else set(fz.split(","))
        super().__init__(dev, src, n_layers=n_layers, max_ctx=max_ctx, verbose=verbose)
        self.S = max_ctx
        self._alloc()
        self.traces, self._later, self.ahead = None, False, None     # ahead: ahead.Ahead of a prompt reader
        self.reset()

    # ------------------------------------------------------------------ weights (fused layouts)
    def _expert_parts(self, L, kind):
        """the expert groups of each chip: chip i holds experts i*128 .. i*128+127, then the shared expert (slot 128)"""
        from .layout import GROUP
        n = self.dev.get_num_devices()
        per = self.cfg.n_exp // GROUP // n
        out = []
        for j in range(per):
            hs = [self.src.expert_group(L, kind, i * per + j) for i in range(n)]
            self.bytes += hs[0].volume() * 0.5625
            out.append(per_chip(self.dev, hs))
        return out

    def _each(self, hosts, dtype=ttnn.float32):
        """chip i gets hosts[i]"""
        hs = [ttnn.from_torch(h.contiguous(), dtype=dtype, layout=TILE) for h in hosts]
        self.bytes += hs[0].volume() * {ttnn.float32: 4, ttnn.bfloat8_b: 1.0625}[dtype]
        return per_chip(self.dev, hs)

    def _split(self, cut, *names):
        """BFP8 [1,1,in,sum(out)] of which chip i holds cut(x, i). Cuts fall between the groups of 16 values that share an
        exponent, so nothing is rounded again."""
        x = torch.cat([to_host(self.src.dense_tile(n)).float() for n in names], -1)
        return self._each([cut(x, i) for i in range(self.nc)], ttnn.bfloat8_b)

    def _cut_attn(self, x, i):
        """columns of chip i's heads: q|gate, k, v; the indexer (its scores choose the keys for every head) whole"""
        c, D = self.cfg, self.cfg.head_dim
        qg, kv, o1 = 2 * self.NQ * D, self.NKV * D, 2 * c.n_head * D
        o2 = o1 + c.n_kv * D
        return torch.cat([x[..., i * qg: (i + 1) * qg], x[..., o1 + i * kv: o1 + (i + 1) * kv],
                          x[..., o2 + i * kv: o2 + (i + 1) * kv], x[..., o2 + c.n_kv * D:]], -1)

    def _cut_qkv(self, x, i):
        c, kw, vw = self.cfg, self.NK * self.cfg.lin_dk, self.NV * self.cfg.lin_dv
        K = c.lin_nk * c.lin_dk
        return torch.cat([x[..., i * kw: (i + 1) * kw], x[..., K + i * kw: K + (i + 1) * kw],
                          x[..., 2 * K + i * vw: 2 * K + (i + 1) * vw]], -1)

    def _cut_gdn(self, x, i):
        """columns of chip i's heads: q, k, v, z, then alpha and beta in a tile column of their own"""
        c, nv, vw = self.cfg, self.NV, self.NV * self.cfg.lin_dv
        o = 2 * c.lin_nk * c.lin_dk + c.lin_nv * c.lin_dv                                  # z starts here
        o2 = o + c.lin_nv * c.lin_dv
        ab = [torch.nn.functional.pad(x[..., a + i * nv: a + (i + 1) * nv], (0, 32 - nv)) for a in (o2, o2 + c.lin_nv)]
        return torch.cat([self._cut_qkv(x, i), x[..., o + i * vw: o + (i + 1) * vw]] + ab, -1)

    def _load(self, verbose):
        c, w, src = self.cfg, self.w, self.src
        # heads on each chip: attention by K/V head, the recurrent layers by value head; a layer's output is the sum of both chips
        n = self.nc = self.dev.get_num_devices()
        self.NQ, self.NKV, self.NK, self.NV = c.n_head // n, c.n_kv // n, c.lin_nk // n, c.lin_nv // n
        self.QKV = 2 * self.NK * c.lin_dk + self.NV * c.lin_dv
        t0 = time.time()
        H, HC = self.H, self.HC
        for L in list(range(c.n_layers)) + ([MTP_LAYER] if self.mtp_on else []):
            p = f"layers.{L}."
            w[p + "hca"] = self._hc(p + "attn_hyper_connection.")
            w[p + "hcm"] = self._hc(p + "mlp_hyper_connection.")
            if L == MTP_LAYER or c.is_attention(L):
                a = p + "self_attn."
                # q|gate (8192) | k (512) | v (512) | indexer q (512) + raw key (128)  = 9856 columns
                w[a + "in"] = self._split(self._cut_attn, a + "q_proj.weight", a + "k_proj.weight", a + "v_proj.weight",
                                          a + "indexer.index_qk_proj.weight")
                nr = self.NQ * c.head_dim
                w[a + "o"] = self._split(lambda x, i: x[:, :, i * nr: (i + 1) * nr], a + "o_proj.weight")
                for n, t in (("q_norm", "q_norm"), ("k_norm", "k_norm"), ("iq_norm", "indexer.q_layernorm"),
                             ("ik_norm", "indexer.k_layernorm")):
                    w[a + n] = self._vec1p(a + t + ".weight")
            else:
                g = p + "linear_attn."
                # qkv (8192) | z (4096) | a (32) | b (32) = 12352 columns
                w[g + "in"] = self._split(self._cut_gdn, g + "in_proj_qkv.weight", g + "in_proj_z.weight",
                                          g + "in_proj_a.weight", g + "in_proj_b.weight")
                nr = self.NV * c.lin_dv
                w[g + "out"] = self._split(lambda x, i: x[:, :, i * nr: (i + 1) * nr], g + "out_proj.weight")
                conv = src.t(g + "conv1d.weight")[:, 0, :]
                for k in range(conv.shape[1]):
                    w[g + f"conv{k}"] = self._each([self._cut_qkv(conv[:, k].reshape(1, 1, 1, -1), i) for i in range(self.nc)])
                heads = lambda t: [t.float().flatten()[i * self.NV: (i + 1) * self.NV].tolist() for i in range(self.nc)]
                w[g + "neg_a"], w[g + "dt"] = heads(-src.t(g + "A_log").exp()), heads(src.t(g + "dt_bias"))   # kernel arguments
                w[g + "norm"] = self._up(src.t(g + "norm.weight").reshape(1, 1, 1, -1), count=True)
            if L == c.ple_layer:
                e = p + "ple."
                kp = to_host(src.dense_tile(e + "key_proj.weight")).float()             # [1,1,2048,4H]
                w[e + "key"] = self._up(kp.reshape(kp.shape[-2], HC, H).permute(1, 0, 2)[None], ttnn.bfloat8_b,
                                        count=True)                                            # [1,4,2048,H]
                w[e + "val"] = self._dense(e + "value_proj.weight")                             # [1,1,2048,H]
                for n in ("norm_key", "norm_query", "norm_conv"):
                    w[e + n] = self._up((1.0 + src.t(e + n + ".weight")).reshape(1, HC, 1, H), count=True)
                cw = src.t(e + "conv1d.weight")[:, 0, :]                                         # [4H, 4]
                for k in range(cw.shape[1]):
                    w[e + f"conv{k}"] = self._up(cw[:, k].reshape(1, HC, 1, H), count=True)
            m = p + "mlp."
            r = torch.zeros(H, c.n_exp + 32)
            r[:, : c.n_exp] = src.t(m + "gate.weight").T
            r[:, c.n_exp] = src.t(m + "shared_expert_gate.weight").reshape(-1)
            w[m + "router"] = self._up(r.reshape(1, 1, H, -1), count=True)
            from .layout import GROUP
            for kind in ("gate_up", "down"):
                w[m + kind + "_s8"] = self._dev(src.shared_tile(L, kind), 1.0625)          # the shared expert, BFP8 (moe_n300.py)
                if hasattr(src, "card_experts"):          # server weights: rearranged on the card
                    w[m + kind] = src.card_experts(self.dev, L, kind)
                    self.bytes += 128 * (2048 * 1024 if kind == "gate_up" else 512 * 2048) * 0.5625
                    continue
                parts = self._expert_parts(L, kind)
                w[m + kind] = ttnn.concat(parts, dim=1, memory_config=DRAM)
                for q in parts:
                    ttnn.deallocate(q)
                dcs = [src.expert_group_dc(L, kind, gi) for gi in range(c.n_exp // GROUP + 1)] \
                    if hasattr(src, "expert_group_dc") else [None]
                if dcs[0] is not None:                      # step 7 a15k tensor: q above + scale / offset (Bfp8_b)
                    if kind == "down" and dcs[0].shape[-2] == 16:    # a15k64: 2 experts per tile (kmoe.pack_down_dc)
                        from .kmoe import pack_down_dc
                        dch = pack_down_dc(torch.cat([to_host(d).float() for d in dcs], 1))
                        w[m + kind + "_dc"] = self._up(dch, ttnn.bfloat8_b, count=True)
                    else:
                        parts = [self._dev(d, 1.0625) for d in dcs]
                        w[m + kind + "_dc"] = ttnn.concat(parts, dim=1, memory_config=DRAM)
                        for q in parts:
                            ttnn.deallocate(q)
            if verbose and (L % 8 == 7 or L == c.n_layers - 1):
                print(f"  weights: layer {L} {self.bytes / 2**30:.2f} GiB {time.time() - t0:.0f} s", flush=True)
        w["mixer"] = self._hc("hyper_connection_mixer.", combine=False)
        # the output table split over the chips by vocabulary: reading all 0.54 GB on each chip cost ~20 ms a token
        hd = src.dense_tile("lm_head.weight")
        n = self.dev.get_num_devices()
        if n == 1 or hd.shape[-1] % (32 * n):
            w["lm_head"] = self._dev(hd, 1.0625)
        else:
            k = hd.shape[-1] // n
            w["lm_head"] = per_chip(self.dev, [ttnn.from_torch(q.contiguous(), dtype=ttnn.bfloat8_b, layout=TILE)
                                               for q in ttnn.to_torch(hd).split(k, -1)])
            self.bytes += hd.volume() * 1.0625 / n
        if self.mtp_on:                       # MTP block extras (ref/model.py Reference.mtp)
            w["mtp.fc_e"] = self._dense("mtp.fc_embedding.weight")
            w["mtp.fc_h"] = self._dense("mtp.fc_hidden.weight")
            w["mtp.pre_e"] = self._vec1p("mtp.pre_fc_norm_embedding.weight")
            w["mtp.pre_h"] = self._vec1p("mtp.pre_fc_norm_hidden.weight", (1, HC, 1, H))      # RMS per branch
            w["mtp.mixer"] = self._hc("mtp.hyper_connection_mixer.", combine=False)

    def _hc(self, p: str, combine: bool = True):
        if "hcr" in self.fz:
            return self._hc_fused(p, combine)
        return self._hc_ops(p, combine)

    def _hc_fused(self, p: str, combine: bool):
        """Q4_FUSED token hcr (khc.HcRead, HcStep): the norm weight folded into the down (+ inject) weights, dnw [1,4,H,lr(+32)] BFP8 (reading them
        from DRAM is what HcStep waits for; folded before they are rounded, so they are rounded once); the inject weights in two parts, columns
        lr + j and lr + 16 + j (khc.two_parts); up BFP8 as the ops path; wfull [1,4,32,H] fp32 = the norm weight with rows repeated."""
        from .khc import HcRead, two_parts
        H, HC = self.H, self.HC
        wn = (1.0 + self.src.t(p + "hc_norm.weight")).reshape(HC, H) / HC
        dn = self.src.t(p + "input_mix_weight_down.weight").float().T.reshape(HC, H, -1)
        lr = dn.shape[-1]
        if combine:
            x = torch.zeros(HC, H, lr + 32)
            x[..., :lr] = dn
            x[..., lr: lr + HC] = self.src.t(p + "block_inject_weight.weight").T.reshape(HC, H, HC)
            dn = x
        dnw, wfull = HcRead.weights(dn, wn)
        if combine:
            dnw[..., lr:] = two_parts(dnw[..., lr:])
        up = to_host(self.src.dense_tile(p + "input_mix_weight_up.weight")).float()
        return {"dnw": self._up(dnw, getattr(ttnn, os.environ.get("Q4_DNW", "bfloat8_b")), count=True), "wfull": self._up(wfull, count=True),
                "up": self._up(up.reshape(up.shape[-2], HC, H).permute(1, 0, 2)[None], ttnn.bfloat8_b, count=True)}

    def _hc_ops(self, p: str, combine: bool = True):
        """as Qwen4Card._hc, but the inject weights ride in the down matmul: dninj [1,4,H,lr+32] bf16 (BFP8 down values
        are exact in bf16), columns lr..lr+3 = Rn_b @ inj_b, so the HC write needs no matmul of its own."""
        if not combine or "fold" not in self.fz:
            return super()._hc(p, combine)
        w = super()._hc(p, combine=False)
        H, HC = self.H, self.HC
        dn = to_host(w["down"]).float()                                                 # [1,4,H,lr]
        inj = self.src.t(p + "block_inject_weight.weight").T.reshape(HC, H, HC)              # [4, H, 4] (b, k, j)
        x = torch.zeros(1, HC, H, dn.shape[-1] + 32)
        x[..., : dn.shape[-1]] = dn
        x[0, :, :, dn.shape[-1]: dn.shape[-1] + HC] = inj
        ttnn.deallocate(w["down"])
        self.bytes -= dn.numel() * 1.0625
        w["down"] = self._up(x, ttnn.bfloat16, count=True)
        w["lr"] = dn.shape[-1]
        return w

    def _bsum(self, t):
        """sum over the 4 branches (dim 1) as slices + adds: 43 us vs 121 us for ttnn.sum at [1,4,32,2048]"""
        if "bsum" not in self.fz:
            return ttnn.sum(t, dim=1, keepdim=True)
        W = t.shape[-1]
        s = [ttnn.slice(t, [0, b, 0, 0], [1, b + 1, 32, W]) for b in range(self.HC)]
        return ttnn.add(ttnn.add(s[0], s[1]), ttnn.add(s[2], s[3]))

    def hc_read(self, R, w):
        if "dnw" in w:                                                                      # Q4_FUSED hcr
            x, cc = self.hr[w["dnw"].shape[-1] // 32](R, w["dnw"], w["up"], w["wfull"])
            return x, (None, cc)
        Rn = self._norm(R, w["norm"])                                                       # Rn / HC
        d = self._bsum(self._mm(Rn, w["down"], hc=True))                                    # [1,1,32,lr(+32)]
        lr = w.get("lr", d.shape[-1])
        lo = ttnn.silu(ttnn.slice(d, [0, 0, 0, 0], [1, 1, 32, lr]) if "lr" in w else d)
        g = ttnn.sigmoid(self._mm(ttnn.repeat(lo, ttnn.Shape([1, self.HC, 1, 1])), w["up"], hc=True))
        cc = ttnn.slice(d, [0, 0, 0, lr], [1, 1, 32, lr + 32]) if "lr" in w else None
        return self._bsum(ttnn.multiply(g, Rn)), (Rn, cc)

    # ------------------------------------------------------------------ buffers
    def _alloc(self):
        c, T, z, S = self.cfg, self.T, torch.zeros, self.S
        H, HC = self.H, self.HC
        self.attn_layers = [L for L in range(c.n_layers) if c.is_attention(L)]
        self.gdn_layers = [L for L in range(c.n_layers) if not c.is_attention(L)]
        NV, DK = self.NV, c.lin_dk
        # persistent state
        kv_layers = self.attn_layers
        # K / V of every position in 8 bits, one page per block of 4 (kkv.py), and as bf16 tiles for the dense range only (SD positions)
        self.nb = S // c.compress
        self.SD = min(S, (c.idx_budget + c.compress + 31) // 32 * 32)
        kv = lambda *sh, **k: {L: self._up(z(self.NKV, 1, *sh), ttnn.bfloat16, **k) for L in kv_layers}
        pages = torch.zeros(self.NKV, 1, self.nb, page_words(c.head_dim), dtype=torch.int32)
        self.kc, self.vc = ({L: self._up(pages, ttnn.uint32, RM) for L in kv_layers} for _ in range(2))
        self.kd, self.vd = (kv(self.SD, c.head_dim) for _ in range(2))
        # sparse attention: the key of every block of 4 tokens (written by the passes that touch the block), and the raw indexer keys of the last 32 positions (position p in row p % 32), from which they are made
        self.bk = {L: self._up(z(1, 1, self.nb, c.idx_dim), ttnn.bfloat16) for L in kv_layers}
        self.ikr = {L: self._up(z(1, 1, 32, c.idx_dim), ttnn.bfloat16) for L in kv_layers}
        self.Sg = {L: self._up(z(1, NV, DK, c.lin_dv)) for L in self.gdn_layers}
        self.hist3 = {L: self._up(z(1, 1, 32, self.QKV)) for L in self.gdn_layers}
        self.hist9 = self._up(z(1, HC, 32, H))                       # PLE conv history, rows 0..8
        self._zS, self._zh, self._z9 = self._up(z(1, NV, DK, c.lin_dv)), self._up(z(1, 1, 32, self.QKV)), \
            self._up(z(1, HC, 32, H))
        # constants
        sh = lambda k: torch.diag(torch.ones(32 - k), -k)                                   # row r <- row r - k
        up = lambda k: torch.diag(torch.ones(32 - k), k)                                    # row r <- row r + k
        self.c_sh9 = self._up(sh(9).expand(1, HC, 32, 32).contiguous())
        self.c_up9 = [self._up(up(3 * k).expand(1, HC, 32, 32).contiguous()) for k in range(4)]
        self.sdpa_cfg = ttnn.SDPAProgramConfig(compute_with_storage_grid_size=worker_grid(self.dev), exp_approx_mode=False,
                                               q_chunk_size=0, k_chunk_size=128)
        if self.mtp_on:                       # the draft layer sees the last SD cells of the answers, in any order; nothing of the prompts
            self.kd[MTP_LAYER], self.vd[MTP_LAYER] = (self._up(z(self.NKV, 1, self.SD, c.head_dim), ttnn.bfloat16) for _ in range(2))
        # commit inputs
        self._sel = {"n": None}                                      # what csel / csel9 / the commit kernel hold now
        self._slot = {"n": 0, "settle": None}                        # n: the rows kept of the last pass over a token and a draft, whose state is not settled (kgdn2.py, kple.py); shared
        self._where, self._early = None, None                        # that model: what its position inputs were made for; the rows of its next token
        self.csel = self._up(z(1, 1, 32, 32), layout=RM)
        self.csel9 = self._up(z(1, HC, 32, 32), layout=RM)
        self.keep = {}
        # C2 fused programs, Q4_FUSED = comma list (default gdn,hcw; 0 = the ttnn op path everywhere):
        # gdn = tt_qwen4/kgdn.py (conv, core, commit), hcw = tt_qwen4/khc.py (HC write); C2b: fold = inject weights
        # in the HC down matmul (bf16 [4,H,lr+32]), bsum = branch sums as slices + adds instead of ttnn.sum
        # track E: hcr = the fused HC read (tt_qwen4/khc.py HcRead: 3 programs; drop the token for the ops path,
        # which then uses fold / bsum)
        assert "gdn" in self.fz, "the recurrent layers need their fused kernels"
        if "hcr" in self.fz:                          # fused HC read: one program set per down width (+/- inject)
            from .khc import HcRead
            lr = self.w["layers.0.hca"]["up"].shape[-2]
            self.hr = {dn: HcRead(self.dev, dn, self.H, lr, eps=c.eps) for dn in (lr // 32, lr // 32 + 1)}
        from .kgdn import GdnCommit36, GdnConv36, GdnHist
        self.kconv, self.kcommit = GdnConv36(self.dev, nt=self.QKV // 32), GdnCommit36(self.dev, nh=NV)
        self.khist = GdnHist(self.dev, self.QKV // 32)
        self.kg_y = self._up(z(1, 1, 32, NV * c.lin_dv))
        self.kg_conv = self._up(z(1, 1, 32, self.QKV))
        self.kg_kn = {L: self._up(z(1, NV, 32, DK)) for L in self.gdn_layers}
        self.kg_U = {L: self._up(z(1, NV, 32, DK)) for L in self.gdn_layers}
        self.kg_g = {L: self._up(z(1, NV, 32, 32)) for L in self.gdn_layers}
        self.kg_E = {L: self._up(z(1, 1, 32, self.QKV)) for L in self.gdn_layers}
        G, Di = c.compress, c.idx_dim
        nb = self.nb
        pool = torch.zeros(1, 1, 32, 32)                             # row b % 8 <- mean of the block's 4 raw keys
        for b in range(8):
            pool[0, 0, b, 4 * b: 4 * b + 4] = 1 / G
        self.pool = self._up(pool)
        self.sparse = False
        self.SG = gather_rows(c.idx_budget)
        self.q_giota = self._up(torch.arange(self.SG, dtype=torch.float32).reshape(1, 1, 1, self.SG))
        self.pc_out = ttnn.MatmulMultiCoreReuseMultiCast1DProgramConfig(   # heads -> hidden: 0.05 ms instead of 0.08
            compute_with_storage_grid_size=worker_grid(self.dev), in0_block_w=16, out_subblock_h=1, out_subblock_w=1,
            per_core_M=1, per_core_N=-(-(H // 32) // (worker_grid(self.dev).x * worker_grid(self.dev).y)), fuse_batch=True,
            fused_activation=None, mcast_in0=True)
        self.y_sum = self._up(z(1, 1, 32, H))
        self._alloc_pass()

    def _alloc_pass(self):
        """buffers and programs that depend on the row count T (a sibling allocates its own)"""
        self.moe_k = self.ctl = None                                 # first of all: the base class's lie where the new buffers should
        c, T, z, S = self.cfg, self.T, torch.zeros, self.S
        H, HC = self.H, self.HC
        rows = torch.zeros(1, HC, 32, H)
        rows[:, :, :T] = 1
        self._row0_4 = self._up(rows)                                # hc_write keeps rows < T
        nblk = self.SD // NB
        pt = torch.stack([torch.arange(nblk, dtype=torch.int32) + (u % self.NKV) * nblk
                          for u in range(self.NKV * T)])
        self.ptab = self._up(pt, ttnn.int32, RM)
        self.kvw = KvWrite(self.dev, T, self.NKV, c.head_dim, self.SD, stride=self.NKV, blocks=self.nb)
        # aux: [0, T) ring rows of this pass's raw indexer keys, [24, 32) where the 8 block keys made from the ring go
        self.ikw = KvWrite(self.dev, T, 1, c.idx_dim, 32, ncaches=1, stride=1)
        self.bkw = KvWrite(self.dev, 8, 1, c.idx_dim, self.nb, ncaches=1, stride=1, off=24)
        self.aux = self._up(torch.zeros(32, dtype=torch.int32), ttnn.int32, RM)
        self.brope = self._up(z(1, 1, 32, 2 * c.idx_dim), layout=RM)        # cos | sin of those 8 blocks
        self._cells = None
        self._nv = T
        # pass inputs (written by the host before every pass)
        self.inp = self._up(z(1, 1, T, 2 * H), layout=RM)                                   # embedding | n-gram rows
        self.ropes = self._up(z(1, 1, T, 2 * (c.head_dim + c.idx_dim)), layout=RM)          # cos | sin | cos_i | sin_i
        self.cur = self._up(torch.zeros(self.NKV * T, dtype=torch.int32), ttnn.int32, RM)
        self.qcols = self._up(z(1, 1, 32, 32), layout=RM)            # QSA rows: visible, tail start, complete blocks
        self.NU = self.NKV * T                                       # one packed K / V scratch a row and head
        g = worker_grid(self.dev)
        self.qg_s = QsaScore(self.dev, T, self.nb, c.idx_budget // c.compress)
        self.aw = None                       # many rows: choice of the blocks, attention and gate as one program (Q4_ATTNW=0: QsaGather + ttnn operations)
        if 4 < T and g.x == 8 and g.y >= 8 and (self.NQ, self.NKV, c.head_dim) == (8, 1, 256) and os.environ.get("Q4_ATTNW", "1") == "1":
            from .kattnw import AttnWide
            self.aw = AttnWide(self.dev, T, self.qg_s, c.idx_budget // c.compress)
        if self.aw is None:
            self.qg_kc, self.qg_vc = (self._up(z(self.NU, 1, self.SG, c.head_dim), ttnn.bfloat8_b) for _ in range(2))
            self.qg_k = QsaGather(self.dev, T, self.NKV, c.head_dim, S, c.idx_budget // c.compress, self.qg_s)
        self.keep = {}
        # the PLE conv rows the commit reads: a fixed buffer, so the commit trace reads what either pass flavour wrote
        # (the fused GDN path keeps its rows in fixed buffers too; the Q4_FUSED=0 GDN ops path supports one flavour)
        self.ple_E = self._up(z(1, HC, 32, H))
        if "hcw" in self.fz:
            from .khc import HcWrite
            self.hw = HcWrite(self.dev, T, H)
        # few rows: write + read as one program, the residual stays in L1 (class Residual)
        self.hs = None
        if os.environ.get("Q4_HCS", "1") == "1" and T <= 4 and g.x == 8 and g.y >= 8 and {"hcr", "hcw"} <= self.fz:
            from .khc import HcStep
            self.hs = HcStep(self.dev, T, H, eps=c.eps)
        self.hx = None                                               # many rows: the same (Q4_HCX=0: HcWrite and HcRead)
        if T > 4 and os.environ.get("Q4_HCX", "1") == "1" and g.x == 8 and g.y >= 8 and {"hcr", "hcw"} <= self.fz:
            from .khcx import HcWide
            self.hx = HcWide(self.dev, T, H, eps=c.eps)
        self.ms = None                                               # the experts as one program, picked by the step before (Q4_MOES=0: kmoe.Moe)
        if self.hs is not None and os.environ.get("Q4_MOES", "1") == "1" and self.router_obs is None:
            from .kmoes import MoeStep
            self.ms = MoeStep(self.dev, T, self.hs.moe)
        if self.ms is None:
            from .kmoe import Moe
            self.moe_k = Moe(self.dev, picks_T=T)
            self.ctl = {L: self.moe_k.new_ctl() for L in range(c.n_layers)}
            self.nvalid = self.moe_k.new_nvalid()
        self.os = None                       # few rows: the output projections as one program, and only the rows in use travel between the chips (Q4_OUTS=0: not)
        self.packs = self.hs is not None and os.environ.get("Q4_OUTS", "1") == "1"
        self.pr = T == 2 and self.packs and (self.NV, self.NQ, self.NKV, self.nc) == (16, 8, 1, 2) and os.environ.get("Q4_PAIR", "1") == "1"
        if self.packs:
            from .kouts import OutStep, packed
            self.yall = packed(self.dev, T, self.nc)
            if not self.pr:                  # its layers have the output projection inside
                self.os = OutStep(self.dev, T, self.NV * c.lin_dv // 32, fidelity=self.ck.math_fidelity)
        self.gs = None                       # one row: a recurrent layer as one program, its commit included (Q4_GDNS=0: not)
        if self.os is not None and T == 1 and self.NV == 16 and os.environ.get("Q4_GDNS", "1") == "1":
            from .kgdns import GdnStep
            p, w = "layers.%d.linear_attn.", self.w
            self.gs = GdnStep(self.dev, self.hs.moe, eps=c.eps)
            self.gconst = {L: GdnStep.constants(self.dev, w[p % L + "dt"], w[p % L + "neg_a"]) for L in self.gdn_layers}
        if self.pr:                          # a token and a draft of the next one: both outcomes of the state are kept, commit(1) or (2) only says which one counts
            from .kgdn2 import GdnPair
            p, w = "layers.%d.linear_attn.", self.w
            self.gs, self.psel = GdnPair(self.dev, self.hs.moe, eps=c.eps), GdnPair.new_sel(self.dev)
            self.gconst = {L: GdnPair.constants(self.dev, w[p % L + "dt"], w[p % L + "neg_a"]) for L in self.gdn_layers}
            self.S2 = {L: self._up(z(1, self.NV, c.lin_dk, c.lin_dv)) for L in self.gdn_layers}
            one = lambda n, k, o: torch.stack([torch.eye(32)[o + j] if j < k else torch.zeros(32) for j in range(32)]).reshape(1, 1, 32, 32).repeat(1, n, 1, 1)
            self.c_keep9 = {n: self._up(one(HC, 9, n)) for n in (1, 2)}                    # after n tokens: where the n-gram conv's history starts
            self.c_slot = {n: self._up(one(1, 1, 8 * n - 8), layout=RM) for n in (1, 2)}   # and that of the recurrent layers
            from .kple import PleConv
            self.pl = PleConv(self.dev)
            self._slot["settle"] = self.settle
        self.hd = None                       # few rows: the output table as one program, which also picks the 32 likeliest tokens of a row (Q4_HEADS=0: not)
        if self.hs is not None and self.w["lm_head"].dtype == ttnn.bfloat8_b and self.w["lm_head"].shape[-1] >= 64 * 32 and os.environ.get("Q4_HEADS", "1") == "1":
            from .khead import HeadStep
            self.hd = HeadStep(self.dev, T, self.hs.moe, self.w["lm_head"].shape[-1] // 32)
        self.uncommitted = False
        self.split = T > 4                       # the head is a segment of its own: only the last pass of a prompt needs it
        self.tail = self._up(z(1, HC, 32, H)) if self.split else None
        self.at = None                       # one row: an attention layer as two programs and the scoring of its blocks (Q4_ATTNS=0: not)
        if self.os is not None and T == 1 and (self.NQ, self.NKV, self.nc) == (8, 1, 2) and os.environ.get("Q4_ATTNS", "1") == "1":
            from .kattn import AttnStep
            self.at = AttnStep(self.dev, self.hs.moe, c.head_dim, c.idx_dim, eps=c.eps, SD=self.SD, K=c.idx_budget // c.compress)
        if self.pr:
            from .kattn2 import AttnPair
            self.at = AttnPair(self.dev, self.hs.moe, c.head_dim, c.idx_dim, eps=c.eps, SD=self.SD, K=c.idx_budget // c.compress, gdn=self.gs, hc=self.hs)
        self.drafts = self.mtp_on and self.pr and self.hd is not None
        if self.drafts:
            self.cells = {"n": 0, "pos": []}                                                # the draft layer's window: cells written so far, and their positions
            self.emb_m, self.ropes_m = self._up(z(1, 1, 2, H), layout=RM), self._up(z(1, 1, 2, 2 * (c.head_dim + c.idx_dim)), layout=RM)
            self.cur_m, self.qcols_m = self._up(torch.zeros(2, dtype=torch.int32), ttnn.int32, RM), self._up(z(1, 1, 32, 32), layout=RM)
            pickr = lambda n: torch.stack([torch.eye(32)[n - 1], torch.eye(32)[0]] + [torch.zeros(32)] * 30)
            self.c_draft = {n: self._up(pickr(n).expand(1, HC, 32, 32).contiguous()) for n in (1, 2)}
        from .kgdn import GdnCore36
        self.kg = GdnCore36(self.dev, T, nh=self.NV)
        self.traces = None

    def sibling(self, T: int) -> "Qwen4Fast":
        """a T-row prompt reader sharing the weights and all state (K/V, GDN, PLE, MTP) with this model; same pass
        flavours as the model (dense paged SDPA up to the QSA budget, then the on-card QSA bucket flavours)."""
        sib = Qwen4Fast.__new__(Qwen4Fast)
        sib.__dict__.update(self.__dict__)
        sib.T = T
        sib.always_qsa = False                # dense paged SDPA in the dense range, QSA buckets past it
        sib.pre, sib.pcache = None, None
        sib._alloc_pass()
        return sib

    def reset(self):
        if not hasattr(self, "Sg"):
            return super().reset()
        for L in self.gdn_layers:
            ttnn.copy(self._zS, self.Sg[L])
            ttnn.copy(self._zh, self.hist3[L])
        ttnn.copy(self._z9, self.hist9)
        self.pos, self.tokens, self.uncommitted = 0, [], False
        self._slot["n"] = 0
        self.ple_state = None
        if self.T == 2:
            self.forget_drafts()

    # ------------------------------------------------------------------ helpers
    def _mmf(self, a, b, **kw):
        return ttnn.matmul(a, b, dtype=ttnn.float32, compute_kernel_config=self.ck, **kw)

    def _mm_sel(self, sel, b):
        """sel (0/1 matrix) @ b with ~16-bit mantissa (two bf16 halves of b)"""
        hi = ttnn.typecast(ttnn.typecast(b, ttnn.bfloat16), ttnn.float32)
        return ttnn.add(self._mmf(sel, hi), self._mmf(sel, ttnn.subtract(b, hi)))

    def _write(self, dst, t: torch.Tensor, dtype=ttnn.float32):
        ttnn.copy_host_to_device_tensor(ttnn.from_torch(t.contiguous(), dtype=dtype, layout=RM), dst)

    def _out(self, y, w, plain=False):
        """[1,1,32,this chip's heads] @ its rows of the output projection, summed over the chips; with self.os the packed parts of the chips,
        which khc.HcStep adds up"""
        if self.os is not None and not plain:
            return cross_chip_gather(self.os(y, w), self.yall)
        y = ttnn.matmul(ttnn.typecast(y, ttnn.bfloat16), w, dtype=ttnn.float32, compute_kernel_config=self.ck,
                        program_config=self.pc_out if self.nc > 1 else None)
        return y if self.nc == 1 else cross_chip_sum(y, self.y_sum)

    # ------------------------------------------------------------------ layer pieces
    def gdn_t(self, L, x):
        c, w, QKV = self.cfg, self.w, self.QKV
        p = f"layers.{L}.linear_attn."
        if self.gs is not None:                                      # x is on the cores already; the state moves on here, not in seg_commit
            taps = [w[p + f"conv{t}"] for t in range(4)]
            if self.pr:
                y = self.gs(w[p + "in"], w[p + "out"], self.hist3[L], taps, self.Sg[L], self.S2[L], w[p + "norm"], self.gconst[L], self.psel)
            else:
                y = self.gs(w[p + "in"], w[p + "out"], self.hist3[L], taps, self.Sg[L], w[p + "norm"], self.gconst[L])
            return cross_chip_gather(y, self.yall)
        pin = self._mm(x, w[p + "in"])                                                     # [1,1,32,QKV + z + 64]
        E = self.kg_E[L]
        self.kconv(pin, self.hist3[L], [w[p + f"conv{t}"] for t in range(4)], self.kg_conv, E)
        self.kg(self.kg_conv, self.Sg[L], pin, w[p + "norm"], self.kg_y, self.kg_kn[L], self.kg_U[L], pin,
                w[p + "dt"], w[p + "neg_a"], self.kg_g[L], z_off=QKV // 32, ab_off=(QKV + self.NV * c.lin_dv) // 32)
        self.keep[L] = (E, self.kg_kn[L], self.kg_U[L], self.kg_g[L])
        return self._out(self.kg_y, w[p + "out"])

    def _block_keys(self, L, ikr, brope):
        """the raw indexer keys of this pass into the ring, and the keys of the blocks it touches (mean of 4, norm, RoPE at
        the block's first position) into bk. A block is only used once it is complete, and by then all 4 rows were there."""
        self.ikw([self.ikr[L]], [ttnn.typecast(ikr, ttnn.bfloat16)], self.aux)
        k = self._mmf(self.pool, ttnn.typecast(self.ikr[L], ttnn.float32))
        k = self._rope(self._norm(k, self.w[f"layers.{L}.self_attn.ik_norm"]), brope[0], brope[1], self.rope_P128)
        self.bkw([self.bk[L]], [ttnn.to_layout(ttnn.typecast(k, ttnn.bfloat16), RM)], self.aux)

    def attn_t(self, L, x, rope, cur=None, sparse=None):
        c, w, T = self.cfg, self.w, self.T
        plain, cur = cur is not None, self.cur if cur is None else cur
        sparse = self.sparse if sparse is None else sparse
        p = f"layers.{L}.self_attn."
        if self.at is not None and not plain:                        # x is on the cores already
            iq = self.at.begin(w[p + "in"], [w[p + n] for n in ("q_norm", "k_norm", "iq_norm", "ik_norm")], self.ropes, self.brope, cur,
                               self.kd[L], self.vd[L], self.kc[L], self.vc[L], self.ikr[L], self.bk[L])
            if sparse:
                self.qg_s(iq, self.bk[L], self.qcols)
                self.probe[L] = self._nkeys[T - 1]
            y = self.at.finish(w[p + "o"], *((self.kc[L], self.vc[L]) if sparse else (self.kd[L], self.vd[L])), self.qcols, self.qg_s if sparse else None)
            return cross_chip_gather(y, self.yall)
        NQ, NKV, D, Di, NI = self.NQ, self.NKV, c.head_dim, c.idx_dim, c.idx_heads
        cos, sin, cosq, sinq, cosi, sini, brope, mask = rope
        prm = ttnn.to_layout(self._mm(x, w[p + "in"]), RM)                                  # [1,1,32,9856]
        rm = ttnn.reshape(ttnn.slice(prm, [0, 0, 0, 0], [1, 1, T, 2 * NQ * D]), [1, 1, NQ * T, 2 * D])
        q = ttnn.to_layout(ttnn.slice(rm, [0, 0, 0, 0], [1, 1, NQ * T, D]), TILE)          # rows (r, head)
        gate = ttnn.to_layout(ttnn.slice(rm, [0, 0, 0, D], [1, 1, NQ * T, 2 * D]), TILE)
        q = self._rope(self._norm(q, w[p + "q_norm"]), cosq, sinq, self.rope_P)
        o1 = 2 * NQ * D
        kv = ttnn.reshape(ttnn.slice(prm, [0, 0, 0, o1], [1, 1, T, o1 + 2 * NKV * D]), [1, T, 2 * NKV, D])
        k = ttnn.to_layout(ttnn.slice(kv, [0, 0, 0, 0], [1, T, NKV, D]), TILE)
        v = ttnn.typecast(ttnn.slice(kv, [0, 0, NKV, 0], [1, T, 2 * NKV, D]), ttnn.bfloat16)
        k = self._rope(self._norm(k, w[p + "k_norm"]), cos, sin, self.rope_P)
        k = ttnn.slice(ttnn.to_layout(ttnn.typecast(k, ttnn.bfloat16), RM), [0, 0, 0, 0], [1, T, NKV, D])
        self.kvw([self.kd[L], self.vd[L]], [k, v], cur, blocks=[self.kc[L], self.vc[L]])
        o2 = o1 + 2 * NKV * D
        ikr = ttnn.reshape(ttnn.slice(prm, [0, 0, 0, o2 + NI * Di], [1, 1, T, o2 + (NI + 1) * Di]), [1, T, 1, Di])
        self._block_keys(L, ikr, brope)
        qr = ttnn.slice(ttnn.to_layout(ttnn.typecast(q, ttnn.bfloat16), RM), [0, 0, 0, 0], [1, 1, NQ * T, D])
        if sparse:
            iq = ttnn.reshape(ttnn.slice(prm, [0, 0, 0, o2], [1, 1, T, o2 + NI * Di]), [1, T, NI, Di])
            iq = ttnn.reshape(iq, [1, NI, 1, Di]) if T == 1 else ttnn.permute(iq, (0, 2, 1, 3))         # [1,NI,T,Di]
            iq = self._rope(self._norm(self._pad32(iq), w[p + "iq_norm"]), cosi, sini, self.rope_P128)
            if self.aw is not None:
                self.probe[L] = self._nkeys[T - 1]
                y = self.aw(qr, ttnn.slice(rm, [0, 0, 0, D], [1, 1, NQ * T, 2 * D]), self.kc[L], self.vc[L], self.qcols, self.qg_s(iq, self.bk[L], self.qcols))
                return self._out(y, w[p + "o"], plain)
            o = self._attn_qsa(L, qr, iq, mask)
        else:
            qh = ttnn.to_layout(ttnn.reshape(qr, [1, NKV * T, NQ // NKV, D]), TILE)          # user = 2r + kv head
            nblk = self.SD // NB
            kp = ttnn.reshape(self.kd[L], [NKV * nblk, 1, NB, D])
            vp = ttnn.reshape(self.vd[L], [NKV * nblk, 1, NB, D])
            o = ttnn.transformer.paged_scaled_dot_product_attention_decode(
                qh, kp, vp, self.ptab, cur_pos_tensor=cur, scale=1.0 / math.sqrt(D),
                program_config=self.sdpa_cfg, memory_config=DRAM)                           # [1,2T,8,256]
            o = ttnn.reshape(ttnn.slice(ttnn.to_layout(o, RM), [0, 0, 0, 0], [1, NKV * T, NQ // NKV, D]),
                             [1, 1, NQ * T, D])
        o = ttnn.multiply(ttnn.to_layout(o, TILE), ttnn.sigmoid(gate))
        o = ttnn.slice(ttnn.to_layout(o, RM), [0, 0, 0, 0], [1, 1, NQ * T, D])
        return self._out(self._pad32(ttnn.reshape(o, [1, 1, T, NQ * D])), w[p + "o"], plain)

    def _attn_qsa(self, L, qr, iq, mask):
        """attention over the blocks each row chooses (QSA): score every complete block with the indexer queries (sum over their
        heads of ReLU(q . block key)), pack the keys / values of the best blocks and the unfinished one, attend over those.
        qr: RM bf16 [1,1,NQ*T,D] rows (r, head); iq: TILE fp32 [1,NI,32,Di] roped. Returns RM [1,1,NQ*T,D]."""
        lists = self.qg_s(iq, self.bk[L], self.qcols)
        self.qg_k(lists, self.qcols, self.kc[L], self.vc[L], self.qg_kc, self.qg_vc)
        self.probe[L] = self._nkeys[self.T - 1]
        return packed_attention(qr, self.qg_kc, self.qg_vc, mask, self.ck, 1.0 / math.sqrt(self.cfg.head_dim))

    def ple_t(self, R, ng):
        """R [1,4,32,H] fp32; ng [1,1,32,H] n-gram rows (fp32 TILE). Returns R + PLE(R)."""
        c, w, HC, H = self.cfg, self.w, self.HC, self.H
        e = f"layers.{c.ple_layer}.ple."
        ng4 = ttnn.repeat(ng, ttnn.Shape([1, HC, 1, 1]))
        key = self._norm(self._mm(ng4, w[e + "key"]), w[e + "norm_key"])                    # [1,4,32,H]
        val = self._mm(ng, w[e + "val"])                                                    # [1,1,32,H]
        qry = self._norm(R, w[e + "norm_query"])
        gate = ttnn.multiply(ttnn.sum(ttnn.multiply(key, qry), dim=-1, keepdim=True), 1.0 / math.sqrt(H))
        gate = ttnn.multiply(ttnn.sqrt(ttnn.maximum(ttnn.abs(gate), 1e-6)), ttnn.sign(gate))   # [1,4,32,1]
        gv = ttnn.multiply(ttnn.repeat(val, ttnn.Shape([1, HC, 1, 1])), ttnn.sigmoid(gate))
        nrm = self._norm(gv, w[e + "norm_conv"])
        if self.pr:
            return self.pl(R, gv, nrm, self.hist9, [w[e + f"conv{k}"] for k in range(4)], self.psel, R)
        E = ttnn.add(self.hist9, self._mm_sel(self.c_sh9, nrm))                              # rows 0..8: history
        conv = None
        for k in range(4):
            cv = ttnn.multiply(self._mm_sel(self.c_up9[k], E), w[e + f"conv{k}"])
            conv = cv if conv is None else ttnn.add(conv, cv)
        ttnn.copy(E, self.ple_E)
        self.keep["ple"] = self.ple_E
        return ttnn.add(R, ttnn.add(gv, ttnn.silu(conv)))

    def hc_write(self, R, Rn_cc, y, w):
        Rn, cc = Rn_cc                                                                      # cc [1,1,32,32], cols 0..3
        if cc is None:                                                                      # inject not folded
            cc = self._bsum(self._mm(Rn, w["inj"], hc=True))
        if "hcw" not in self.fz:
            coef = ttnn.multiply(ttnn.sigmoid(cc), 2.0)
            coef = ttnn.slice(ttnn.permute(coef, (0, 3, 2, 1)), [0, 0, 0, 0], [1, self.HC, 32, 1])
            out = ttnn.add(R, ttnn.multiply(ttnn.repeat(y, ttnn.Shape([1, self.HC, 1, 1])), coef))
            return ttnn.where(self._row0_4, out, self._zero_4)
        out = ttnn.allocate_tensor_on_device(ttnn.Shape([1, self.HC, 32, self.H]), ttnn.float32, TILE, self.dev, DRAM)
        self.hw(R, y, cc, out)
        return out

    def moe_t(self, L, x, nvalid=None, plain=True):
        """plain: an ordinary tensor, not the packed parts of the chips"""
        m = f"layers.{L}.mlp."
        if self.ms is not None and nvalid is None:                   # x and the choice are on the cores already
            plain = plain or not self.packs
            y = self.ms(*(self.w[m + k] for k in ("gate_up", "down", "gate_up_s8", "down_s8")), pack=not plain)
            return cross_chip_sum(y, self.y_moe) if plain else cross_chip_gather(y, self.yall)
        lg = ttnn.matmul(x, self.w[m + "router"], dtype=ttnn.float32, compute_kernel_config=self.ck)
        if self.router_obs is not None:
            self.router_obs(L, self._row(lg, self.cfg.n_exp))
        self.moe_k.route_rows(lg, self.ctl[L], self.nvalid if nvalid is None else nvalid)
        self.moe_k.experts(ttnn.typecast(x, ttnn.bfloat16), self.w[m + "gate_up"], self.w[m + "down"], self.ctl[L],
                           self.y_moe, gs=self.w[m + "gate_up_s8"], ds=self.w[m + "down_s8"])
        return self.y_moe

    # ------------------------------------------------------------------ segments (device ops only)
    def seg_pass(self, observe=None, at=None):
        """observe(L, streams) after every layer, or only after those in at: such a layer leaves its output as plain tiles (other rounding than packed)"""
        c, w, T, H, HC = self.cfg, self.w, self.T, self.H, self.HC
        D, Di, NQ, NI = c.head_dim, c.idx_dim, self.NQ, c.idx_heads
        inp = self._pad32(self.inp)                                                         # [1,1,32,2H]
        emb = ttnn.slice(inp, [0, 0, 0, 0], [1, 1, 32, H])
        ng = ttnn.slice(inp, [0, 0, 0, H], [1, 1, 32, 2 * H])
        res = Residual(self, ttnn.repeat(emb, ttnn.Shape([1, HC, 1, 1])))
        rope = self._rope_set(self.ropes) if self.at is None else None
        for L in range(c.n_layers):
            if L == c.ple_layer:
                res.set(self.ple_t(res.get(), ng))
            p = f"layers.{L}."
            x = res.read(w[p + "hca"], share=(self.at if c.is_attention(L) else self.gs) is not None)
            res.write(self.attn_t(L, x, rope) if c.is_attention(L) else self.gdn_t(L, x))
            see = observe is not None and (at is None or L in at)
            plain = see or L + 1 == c.ple_layer       # res.get() comes next
            res.write(self.moe_t(L, res.read(w[p + "hcm"], w[p + "mlp.router"] if self.ms is not None else None), plain=plain))
            if see:
                observe(L, res.get())
        if self.split:
            ttnn.copy(res.get(), self.tail)
            return {}
        return self._head(res)

    def seg_head(self):
        return self._head(Residual(self, self.tail))

    def _head(self, res):
        w, T = self.w, self.T
        if self.hd is not None:
            res.read(w["mixer"], share=True)
            return {"best": self.hd(w["lm_head"]), "logits": self.hd.logits}
        lg = self._mm(res.read(w["mixer"]), w["lm_head"])
        rm = ttnn.slice(ttnn.to_layout(lg, RM), [0, 0, 0, 0], [1, 1, T, lg.shape[-1]])
        am = ttnn.argmax(rm, dim=-1)
        return {"logits": rm, "argmax": am, "max": pick(rm, am)}

    def _rope_set(self, ro):
        """RM [1,1,T,2(D+Di)] cos | sin | cos_i | sin_i -> the attention's rope tensors"""
        c, T = self.cfg, self.T
        D, Di, NQ, NI = c.head_dim, c.idx_dim, self.NQ, c.idx_heads
        part = lambda a, b: ttnn.slice(ro, [0, 0, 0, a], [1, 1, T, b])
        cos_rm, sin_rm = part(0, D), part(D, 2 * D)
        cosi_rm, sini_rm = part(2 * D, 2 * D + Di), part(2 * D + Di, 2 * D + 2 * Di)
        cos, sin = ttnn.reshape(ttnn.to_layout(cos_rm, TILE), [1, T, 1, D]), \
            ttnn.reshape(ttnn.to_layout(sin_rm, TILE), [1, T, 1, D])
        cosq = ttnn.to_layout(ttnn.repeat_interleave(cos_rm, NQ, dim=2), TILE)
        sinq = ttnn.to_layout(ttnn.repeat_interleave(sin_rm, NQ, dim=2), TILE)
        cosi, sini = self._pad32(cosi_rm), self._pad32(sini_rm)
        br = ttnn.to_layout(self.brope, TILE)
        mask = None
        if self.sparse and self.aw is None:
            mask = key_mask(ttnn.slice(ttnn.to_layout(self.qcols, TILE), [0, 0, 0, 3], [1, 1, 32, 4]), self.q_giota, self.NKV, T)
        return (cos, sin, cosq, sinq, cosi, sini, [ttnn.slice(br, [0, 0, 0, a], [1, 1, 32, a + Di]) for a in (0, Di)], mask)

    def seg_draft(self, n):
        """a draft of the token after the next one, from the main pass that has just run (its residual is still in self.hs.R), when n of its rows stay (ref/model.py Reference.mtp).
        A cell = (residual at a position, the token after it). Row 0: the newest cell, it makes the draft; row 1: the oldest cell of this pass, which only has to get into the window."""
        w, p, L = self.w, f"layers.{MTP_LAYER}.", MTP_LAYER
        x = self._mm(self._norm(self._mmf(self.c_draft[n], ttnn.to_memory_config(self.hs.R, DRAM)), w["mtp.pre_h"]), w["mtp.fc_h"])           # [1,4,32,H]
        e = self._mm(self._norm(self._pad32(self.emb_m), w["mtp.pre_e"]), w["mtp.fc_e"])                                                         # [1,1,32,H]
        res = Residual(self, ttnn.where(self._row0_4, ttnn.add(x, ttnn.repeat(e, ttnn.Shape([1, self.HC, 1, 1]))), self._zero_4))
        res.read(w[p + "hca"], share=True)
        a, o = p + "self_attn.", self.attn_layers[0]                                          # layer o's sparse caches: arguments that this mode does not touch
        self.at.begin(w[a + "in"], [w[a + k] for k in ("q_norm", "k_norm", "iq_norm", "ik_norm")], self.ropes_m, self.brope, self.cur_m, self.kd[L], self.vd[L],
                      self.kc[o], self.vc[o], self.ikr[o], self.bk[o], draft=True)
        res.write(cross_chip_gather(self.at.finish(w[a + "o"], self.kd[L], self.vd[L], self.qcols_m), self.yall))
        res.read(w[p + "hcm"], w[p + "mlp.router"])
        res.write(self.moe_t(L, None, plain=False))
        res.read(w["mtp.mixer"], share=True)
        return self.hd(w["lm_head"])                                                          # row 0 is the draft

    def seg_commit(self):
        for L in self.gdn_layers if self.gs is None else ():
            E, k, U, gam = self.keep[L]                        # gam = the gamma column tiles of the fused core
            self.kcommit(self.Sg[L], k, U, gam)
            self.khist(E, self.hist3[L], self.csel)
        ttnn.copy(self._mm_sel(ttnn.to_layout(self.csel9, TILE), self.keep["ple"]), self.hist9)
        return {}

    def seg_settle(self, n):
        """the recurrent state after n of the 2 rows to where everything else expects it"""
        for L in self.gdn_layers:
            if n == 2:
                ttnn.copy(self.S2[L], self.Sg[L])
            self.khist(self.hist3[L], self.hist3[L], self.c_slot[n])
        ttnn.copy(self._mm_sel(self.c_keep9[n], self.hist9), self.hist9)
        return {}

    # ------------------------------------------------------------------ host side
    def settle(self):
        """before anything but a T = 2 pass reads the recurrent state (a prompt reader, a copy to the host)"""
        n = self._slot["n"]
        if n:
            self._run(f"settle{n}", lambda: self.seg_settle(n))
            self._slot["n"] = 0

    def _rope_rows(self, pos0):
        c, T, R = self.cfg, self.T, self.cfg.rope_dim
        cos, sin = self._cos_sin(np.arange(pos0, pos0 + T))
        out = np.zeros((1, 1, T, 2 * (c.head_dim + c.idx_dim)), np.float32)
        at = 0
        for Dd in (c.head_dim, c.idx_dim):
            out[0, 0, :, at + R: at + Dd] = 1
            out[0, 0, :, at: at + R], out[0, 0, :, at + Dd: at + Dd + R] = cos, sin
            at += 2 * Dd
        return torch.from_numpy(out)

    def _cos_sin(self, pos):
        """[n] positions -> cos, sin [n, rope_dim]. numpy: for so few numbers torch would wake all its threads, 0.4 ms a call"""
        if not hasattr(self, "_inv"):
            c = self.cfg
            self._inv = (1.0 / (c.rope_theta ** (torch.arange(0, c.rope_dim, 2, dtype=torch.float32) / c.rope_dim))).numpy()
        a = (np.asarray(pos, np.float32)[:, None] * self._inv).astype(np.float64)
        return (np.concatenate([f(a)] * 2, -1).astype(np.float32) for f in (np.cos, np.sin))

    def _rows(self, tokens, prev):
        """[T, 2H]: embedding rows, n-gram rows; prev: the tokens before (runs in the threads of ahead.Ahead too)"""
        return torch.cat([self.src.rows("embed_tokens.weight", tokens), self.host.ngram_embed(self.host.ngram_ids(tokens, prev))], -1)

    def _inputs(self, tokens):
        c, T = self.cfg, self.T
        if not self.pr and self._slot["n"]:
            self._slot["settle"]()
        x = None if self.ahead is None else self.ahead.take(self.pos, tokens)
        if x is None:
            prev, early = self._before(), self._early
            if early is not None and early[:3] == (self.pos, tokens[0], prev):                # the same place in the same text
                x = torch.cat([early[3], self._rows(tokens[1:], (prev + tokens[:1])[-(c.ngram - 1):])])
            else:
                x = self._rows(tokens, prev)
        self._write(self.inp, x.reshape(1, 1, T, -1))
        if self._where != (self.pos, self._slot["n"]) or not self.pr:
            self._inputs_pos()

    def _before(self) -> list:
        """the tokens before self.pos that n-grams of the next ones reach"""
        c = self.cfg
        return [c.eos] * (c.ngram - 1) if self.ple_state is None else list(self.ple_state.tokens)

    def _inputs_pos(self):
        """the inputs that depend on the position only"""
        c, T, n = self.cfg, self.T, self._slot["n"]
        if self.pr:
            self._where = (self.pos, n)
            self._write(self.psel, torch.tensor([[[[max(n - 1, 0), n] + [0] * 6]]], dtype=torch.int32), ttnn.uint32)
        self._write(self.ropes, self._rope_rows(self.pos))
        lim = self.S - 1
        self._write(self.cur, torch.tensor([min(self.pos + u // self.NKV, lim) for u in range(self.NKV * T)],
                                           dtype=torch.int32), ttnn.int32)
        G, Di = c.compress, c.idx_dim
        cells = [-1] * 8                                                                      # -1: not touched, not written
        for b in range(self.pos // G, (self.pos + T - 1) // G + 1):
            cells[b % 8] = b
        if self.at is None:
            self._write(self.aux, torch.tensor([(self.pos + r) % 32 for r in range(T)] + [0] * (24 - T) + cells,
                                           dtype=torch.int32), ttnn.int32)
        if cells != self._cells:
            cs = np.zeros((1, 1, 32, 2 * Di), np.float32)
            cs[..., c.rope_dim: Di] = 1
            cs[0, 0, :, : c.rope_dim], cs[0, 0, :, Di: Di + c.rope_dim] = self._cos_sin([max(b, 0) * G for b in cells] + [0] * 24)
            self._write(self.brope, torch.from_numpy(cs))
            self._cells = cells
        qc = torch.zeros(1, 1, 32, 32)
        vis = torch.tensor([min(self.pos + r + 1, self.S) if r < T else 1 for r in range(32)], dtype=torch.float32)
        qc[0, 0, :, 0], qc[0, 0, :, 2] = vis, vis // G                                        # visible positions, complete blocks
        qc[0, 0, :, 3] = G * (vis // G).clamp(max=c.idx_budget // G) + vis % G                # keys the row attends to
        self._nkeys = [int(x) for x in qc[0, 0, :, 3]]
        self._write(self.qcols, qc)

    def _head_parts(self):
        return self.dev.get_num_devices() if self.w["lm_head"].shape[-1] < self.cfg.vocab else 1

    def _run(self, name, fn):
        if self.traces is None or name not in self.traces:
            return fn()
        tid, out = self.traces[name]
        ttnn.execute_trace(self.dev, tid, cq_id=0, blocking=False)
        return out

    def verify(self, tokens: list, logits: bool = False, n_valid: int | None = None, observe=None, at=None, head: bool = True):
        """T tokens at pos.. (no state change until commit). Returns per-row argmax; logits=True: (argmax, fp32 logits [T, V]); logits="top": (argmax, for each row its at least 32
        likeliest tokens (values, ids), the largest first); head=False: nothing, and it does not wait for the card."""
        T, c = self.T, self.cfg
        tokens = list(tokens)
        assert len(tokens) == T
        if self.pos + T > self.S:
            raise RuntimeError(f"context {self.pos + T} > max_ctx {self.S}")
        if self.gs is not None:              # such a pass moves the recurrent state on: it has to be committed before the next one
            assert not self.uncommitted, "the pass before was not committed"
            self.uncommitted = True
        nv = T if n_valid is None else n_valid
        if self.moe_k is not None and nv != self._nv:
            self._write(self.nvalid, torch.full((1, 1, 1, 8), int(nv), dtype=torch.int32), ttnn.uint32)
            self._nv = nv
        self._inputs(tokens)
        self.sparse = self.always_qsa or self.force_qsa or \
            (self.pos + T) // c.compress > c.idx_budget // c.compress
        if observe is not None:
            f = self.seg_pass(observe=lambda L, R: observe(L, to_host(R).float()[0, :, :T].permute(1, 0, 2)
                                                           .reshape(T, -1)), at=at)
        else:
            f = self._run("pass_q" if self.sparse else "pass", self.seg_pass)
        self._v_tokens = tokens
        if not head:
            self._later = True
            return None
        if self.split:
            f = self._run("head", self.seg_head)
        if self.hd is not None:
            if logits is True:
                lg = logit_rows(f["logits"], T)[:, : c.vocab]
                return lg.argmax(-1).tolist(), lg
            top = best_rows(f["best"], T, self.w["lm_head"].shape[-1])
            am = [int(i[0]) for _, i in top]
            return (am, top) if logits else am
        if logits:                         # every chip holds its share of the vocabulary
            lg = torch.cat(per_chip_host(f["logits"], self._head_parts()), -1).float().reshape(T, -1)[:, : c.vocab]
            am = lg.argmax(-1).tolist()
        else:
            lg = None
            ix = torch.stack([t.reshape(-1)[:T].long() for t in per_chip_host(f["argmax"], self._head_parts())])
            mx = torch.stack([t.float().reshape(-1)[:T] for t in per_chip_host(f["max"], self._head_parts())])
            c_ = mx.argmax(0)              # equal maxima: the lower token id, as torch.argmax over the whole row
            am = (ix[c_, torch.arange(T)] + c_ * f["logits"].shape[-1]).tolist()
        if logits == "top":
            lg = [tuple(x.numpy() for x in l.topk(32)) for l in lg[: n_valid or T]]
        return (am, lg) if logits else am

    def commit(self, n: int):
        T, c = self.T, self.cfg
        assert 1 <= n <= T
        if self.pr:
            self._slot["n"] = n                                 # the state of both outcomes is on the card: the next pass is told which one counts
        elif self._sel["n"] != n:                                # shared with the siblings; answers always commit 1
            cs = torch.zeros(1, 1, 32, 32)
            for j in range(3):
                cs[0, 0, j, n + j] = 1
            c9 = torch.zeros(1, self.HC, 32, 32)
            for j in range(9):
                c9[0, :, j, n + j] = 1
            self._write(self.csel, cs)
            self._write(self.csel9, c9)
            self.kcommit.write_sel(n)
            self._sel["n"] = n
        if not self.pr:
            self._run("commit", self.seg_commit)
        self.uncommitted = False
        if self._later:                                        # the host may be two passes ahead, not more: a request that ends early must not wait long
            self._later = False
            self._ahead.append(ttnn.record_event(self.dev, 0))
            if len(self._ahead) > 2:
                ttnn.event_synchronize(self._ahead.popleft())
        prev = [c.eos] * (c.ngram - 1) if self.ple_state is None else self.ple_state.tokens
        self.ple_state = PLEState(tokens=(list(prev) + self._v_tokens[:n])[-(c.ngram - 1):], conv=None)
        self.pos += n
        self.tokens.extend(self._v_tokens[:n])

    def draft(self, nexts: list) -> int:
        """after commit(n) of a pass: nexts = the tokens that follow its n rows -> a guess for the one after the last of them"""
        n, c, pos, cells = len(nexts), self.cfg, self.pos - len(nexts), self.cells
        self.cut_drafts(pos)
        k = cells["n"]
        rows = [n - 1, 0]
        self._write(self.emb_m, self.src.rows("embed_tokens.weight", [nexts[r] for r in rows]).reshape(1, 1, 2, -1))
        self._write(self.ropes_m, self._rope_rows(pos)[:, :, [n - 1, 0]])
        self._write(self.cur_m, torch.tensor([(k + r) % self.SD for r in rows], dtype=torch.int32), ttnn.int32)
        qc = torch.zeros(1, 1, 32, 32)
        qc[..., 0] = min(k + n, self.SD)
        self._write(self.qcols_m, qc)
        cells["n"], cells["pos"] = k + n, (cells["pos"] + [pos + r for r in range(n)])[-self.SD:]
        out = self._run(f"draft{n}", lambda: self.seg_draft(n))
        if self.pos + 2 <= self.S:                                                            # while the card works: what is known of the next pass
            self._inputs_pos()
            prev = self._before()
            self._early = (self.pos, nexts[-1], prev, self._rows(nexts[-1:], prev))
        return int(best_rows(out, 1, self.w["lm_head"].shape[-1])[0][1][0])

    def cut_drafts(self, pos):
        """the text was cut back, or goes on differently after its first pos + 1 tokens: the cells from position pos on do not count any more"""
        if not self.drafts or not self.cells["pos"] or self.cells["pos"][-1] < pos:
            return
        keep = [p for p in self.cells["pos"] if p < pos]
        full = self.cells["n"] > self.SD                                                      # the window is a ring: older cells are gone
        self.cells.update(n=0 if full else len(keep), pos=[] if full else keep)

    def forget_drafts(self):
        """another text comes: nothing in the draft layer's window belongs to it"""
        if self.drafts:
            self.cells.update(n=0, pos=[])

    def step(self, token: int, observe=None, inject=None, logits: bool = True):
        """one token (T must be 1): the step-3 Qwen4Card interface (inject unsupported)."""
        assert self.T == 1 and inject is None
        out = self.verify([token], logits=logits, observe=observe)
        self.commit(1)
        return out[1][0] if logits else out[0]

    # ------------------------------------------------------------------ capture
    def warm(self):
        """one eager pass of every flavour + commit + MTP pass: compiles every program and makes every lazy device
        allocation (must run for this model AND its siblings before any trace capture)"""
        T, force = self.T, self.force_qsa
        self.reset()
        if not self.always_qsa:
            self.force_qsa = False
            self.verify([198] * T)
            self.commit(T)
        self.force_qsa = True
        self.verify([198] * T)
        self.commit(T)
        if self.pr:
            self.settle()
            self.verify([198] * T)
            self.commit(1)
            self.settle()
        self.force_qsa = force
        if self.drafts:
            for n in (1, 2):
                self.verify([198] * T)
                self.commit(n)
                self.draft([198] * n)
        self.reset()

    def capture(self, warm: bool = True):
        """capture the pass (dense and / or on-card QSA flavour), the commit and the MTP pass; state reset after."""
        assert self.traces is None
        if warm:
            self.warm()
        segs = []
        if not self.always_qsa:
            segs.append(("pass", False, self.seg_pass))
        segs.append(("pass_q", True, self.seg_pass))
        if self.split:
            segs.append(("head", False, self.seg_head))
        if self.pr:
            segs += [(f"settle{n}", False, lambda n=n: self.seg_settle(n)) for n in (1, 2)]
        else:
            segs.append(("commit", False, self.seg_commit))
        if self.drafts:
            segs += [(f"draft{n}", False, lambda n=n: self.seg_draft(n)) for n in (1, 2)]
        tr = {}
        for name, sp, fn in segs:
            self.sparse = sp
            tid = ttnn.begin_trace_capture(self.dev, cq_id=0)
            out = fn()
            ttnn.end_trace_capture(self.dev, tid, cq_id=0)
            tr[name] = (tid, out)
        self.sparse = False
        self.traces = tr
        self.reset()
