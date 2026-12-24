"""Which conversation is on the card, and from where a new prompt can continue (n300 server; no ttnn here).

The card holds one conversation: attention rows for its tokens, and a recurrent state that is valid only at its end. A new prompt continues
from the longest point that is known to match it: the end of the live conversation, or a saved recurrent state ("snap") of any conversation.
Snaps are taken at the end of the system turns, before the last prompt pass, and every SNAP_EVERY tokens of a long prompt. A conversation
that would be overwritten is parked in host memory (attention rows + recurrent state) and comes back in 0.3 s; parking one takes about 1.4 s.

card: pos, tokens (committed), ctx, P, reset(), seek(tokens), announce(ids), read(chunk, want), save_rec(), load_rec(h), save_kv(), load_kv(h)."""
from __future__ import annotations

import time

IM_START, IM_END, SYSTEM = 248045, 248046, 8678
SNAP_EVERY, SNAPS, PARKED = 2048, 6, 5        # host memory (both chips' copies) with 240K context: about 95 MB a snap, 2.3 GB a parked conversation: 14 GB at most
PARK_MIN, SWITCH_MIN, TAIL = 256, 64, 4       # tokens; TAIL: the end of a prompt ("<think></think>") that a follow-up may render differently


def common(a, b) -> int:
    n = min(len(a), len(b))
    if a[:n] == b[:n]:
        return n
    lo, hi = 0, n                             # a[:lo] == b[:lo], a[:hi] != b[:hi]
    while hi - lo > 1:
        k = (lo + hi) // 2
        lo, hi = (k, hi) if a[lo:k] == b[lo:k] else (lo, k)
    return lo


def system_end(ids) -> int:
    """position after the leading system turns, else 0"""
    p = 0
    while p + 1 < len(ids) and ids[p] == IM_START and ids[p + 1] == SYSTEM:
        try:
            p = ids.index(IM_END, p) + 2
        except ValueError:
            return 0
    return min(p, len(ids))


class Conv:
    def __init__(self, tokens=(), snaps=None, prompt_n=0):
        self.tokens, self.snaps, self.prompt_n, self.kv, self.used = list(tokens), dict(snaps or {}), prompt_n, None, time.monotonic()

    def point(self, ids):
        """-> (tokens in common, best saved position a prompt can continue from; at least one token is always read)"""
        c = common(self.tokens, ids)
        return c, max((b for b in self.snaps if b <= min(c, len(ids) - 1)), default=0)

    def add(self, b, rec):
        self.snaps[b] = rec
        while len(self.snaps) > SNAPS:        # thin out: never the first (system prompt) or the last two
            k = sorted(self.snaps)
            i = min(range(1, len(k) - 2), key=lambda i: k[i + 1] - k[i - 1])
            del self.snaps[k[i]]


class Conversations:
    def __init__(self, card):
        self.card, self.live, self.parked = card, Conv(), []
        self.stats = {"continued": 0, "rewound": 0, "switched": 0, "new": 0, "parked": 0}
        card.reset()

    def forget(self):
        """after an error on the card: its state is unknown"""
        self.live = Conv()
        self.card.reset()

    def _park(self, conv):
        conv.tokens = list(self.card.tokens)
        if len(conv.tokens) < PARK_MIN:
            return
        conv.add(len(conv.tokens), self.card.save_rec())
        conv.kv, conv.used = self.card.save_kv(), time.monotonic()
        self.parked.append(conv)
        self.stats["parked"] += 1
        while len(self.parked) > PARKED:
            self.parked.remove(min(self.parked, key=lambda c: c.used))

    def begin(self, ids) -> int:
        """put the card at the longest usable prefix of ids; -> its length"""
        card, live, n = self.card, self.live, len(ids)
        live.tokens = list(card.tokens)
        lc, lb = live.point(ids)
        at_end = 0 < len(live.tokens) == lc <= n - 1
        if at_end:
            lb = lc
        best, bc, bb = live, lc, lb
        for c in self.parked:
            cc, cb = c.point(ids)
            if cb > bb and cb >= lb + SWITCH_MIN:
                best, bc, bb = c, cc, cb
        snaps = dict(best.snaps)                                     # parking may thin out the list
        same = lambda conv, c: c == len(conv.tokens) or c >= conv.prompt_n - TAIL      # ids carries this conversation on
        if best is live and at_end:
            self.stats["continued"] += 1
        else:
            best.used = time.monotonic()                             # before parking, which may drop the oldest
            if live.tokens and not (best is live and same(live, lc)):
                self._park(live)                                     # another text: keep this one
            if best is not live:
                card.load_kv(best.kv)
                if same(best, bc):
                    self.parked.remove(best)
            if bb:
                card.load_rec(snaps[bb])
                card.seek(ids[:bb])
            else:
                card.reset()
            self.stats["switched" if best is not live else "rewound" if bb else "new"] += 1
        self.live = Conv(ids[:bb], {b: r for b, r in snaps.items() if b <= bb}, n)
        return bb

    def read(self, ids, want, cancelled=lambda: False):
        """read ids from card.pos on; -> what card.read gives for the last token, None if cancelled"""
        card, n, live = self.card, len(ids), self.live
        sysend = system_end(ids)
        out = None
        card.announce(ids)
        while card.pos < n:
            if cancelled():
                card.announce([])
                return None
            i = card.pos
            step = card.P if n - i > 1 and i + card.P <= card.ctx else 1
            j = min(n, i + step)
            if i < sysend < j:
                j = sysend
            last = j == n
            if i and i not in live.snaps and (last or i == sysend or i - max(live.snaps, default=0) >= SNAP_EVERY):
                live.add(i, card.save_rec())
            out = card.read(ids[i:j], want if last else None)
        card.announce([])
        return out
