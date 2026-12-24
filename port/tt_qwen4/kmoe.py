"""The Moe interface fast.py expects, on the n300: routed experts split over the chips (moe_n300.py) plus the cross-chip sum.
Replaces the p100a repository's kmoe.py (one chip, 257 resident experts, picks routing, a15k weights)."""
from __future__ import annotations

import os

import torch
import ttnn

from .mesh import cross_chip_sum, worker_grid
from .moe_n300 import RoutedExperts


class Moe:
    def __init__(self, dev, picks_T: int = 1, **kw):
        """kw: chunk, kc = weight tiles read at a time (RoutedExperts)"""
        self.dev, self.T = dev, max(1, picks_T)
        self.r = RoutedExperts(dev, max_active=min(8 * self.T + 1, 256 // dev.get_num_devices() + 1), **kw)
        self.w, g = None, worker_grid(dev)      # more than 4 rows: the experts as one program (Q4_MOEW=0: the two of moe_n300.py)
        if self.T > 4 and g.x == 8 and g.y >= 8 and not kw and os.environ.get("Q4_MOEW", "1") == "1":
            from .kmoew import MoeWide
            self.w = MoeWide(dev, self.r.hbuf)
        self.part = self.r._zeros((1, 1, 32, 2048), ttnn.float32, ttnn.DRAM_MEMORY_CONFIG)

    def new_ctl(self):
        return None                        # one control row, rewritten by every route()

    def new_nvalid(self):
        """the count of real rows, written by the host: the padding rows after them get no experts (passes of more than 4 rows)"""
        return ttnn.from_torch(torch.full((1, 1, 1, 8), self.T, dtype=torch.int32), dtype=ttnn.uint32,
                               layout=ttnn.ROW_MAJOR_LAYOUT, device=self.dev, memory_config=ttnn.DRAM_MEMORY_CONFIG)

    def route_rows(self, logits, ctl, nvalid):
        return self.r.route(logits, self.T) if self.T <= 4 else self.r.route_rows(logits, self.T, nvalid)

    def experts(self, x, gu, dn, ctl, y, gs=None, ds=None):
        p = self.r.experts(x, gu, dn, gs, ds, self.part) if self.w is None else self.w(x, self.r.ctl, gu, dn, gs, ds, self.part)
        return cross_chip_sum(p, y)
