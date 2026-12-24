"""Embedding and n-gram rows of a prompt, made by a few threads ahead of the card: 16 table rows a token come from random places of a file on disk.
Rows are only handed out for the very tokens they were made for; anything else goes the usual way (Qwen4Fast._rows)."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

import torch


class Ahead:
    THREADS, DEPTH = 8, 32       # blocks in the making or waiting; a block = the tokens of a pass, 0.4 MB

    def __init__(self, make, block: int, context: int):
        """make(tokens, the context tokens before them) -> [tokens, width]"""
        self.make, self.block, self.context, self.pool = make, block, context, ThreadPoolExecutor(self.THREADS, "rows")
        self.ids, self.pos0, self.jobs = [], 0, {}

    def start(self, ids, pos: int, first):
        """the tokens ids[pos:] will be read next; first: what stands before position 0"""
        self.stop()
        self.ids, self.pos0, self.first = list(ids), pos, list(first)
        self._fill(0)

    def stop(self):
        for j in self.jobs.values():
            j.cancel()
        self.ids, self.jobs = [], {}

    def _fill(self, b):
        for k in range(b, b + self.DEPTH):
            a = self.pos0 + k * self.block
            if a >= len(self.ids):
                break
            if k not in self.jobs:
                prev = (self.first + self.ids[max(0, a - self.context): a])[-self.context:]
                self.jobs[k] = self.pool.submit(self.make, self.ids[a: a + self.block], prev)

    def take(self, pos: int, tokens):
        """-> the rows of these tokens at pos, None if they are not the ones announced"""
        n = len(tokens)
        if pos < self.pos0 or not self.ids or self.ids[pos: pos + n] != list(tokens):
            return None
        a, b = (pos - self.pos0) // self.block, (pos + n - 1 - self.pos0) // self.block
        self._fill(a)
        for k in [k for k in self.jobs if k < a]:
            del self.jobs[k]
        x = torch.cat([self.jobs[k].result() for k in range(a, b + 1)])
        i = pos - self.pos0 - a * self.block
        return x[i: i + n]
