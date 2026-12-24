"""Conversation logic against a fake card whose answers depend on every attention row and on the recurrent state: any stale reuse changes
the answer. Compares with a card that reads every prompt from the start. No hardware. usage: convs_test.py [SEED ROUNDS]"""
import sys, os, random, importlib.util
P0 = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "port", "tt_qwen4", "convs.py"); s = importlib.util.spec_from_file_location("convs", P0); cv = importlib.util.module_from_spec(s); s.loader.exec_module(cv)
class Fake:
    def __init__(self, ctx=4000, P=23): self.ctx, self.P, self.kv, self.passes, self.read_n = ctx, P, [None] * ctx, 0, 0; self.reset()
    def reset(self): self.pos, self.tokens, self.rec = 0, [], 0
    def seek(self, t): self.pos, self.tokens = len(t), list(t)
    def read(self, chunk, want):
        assert 1 <= len(chunk) <= self.P and (len(chunk) == 1 or self.pos + self.P <= self.ctx) and self.pos + len(chunk) <= self.ctx
        for t in chunk: self.kv[self.pos] = t; self.rec = hash((self.rec, t)); self.pos += 1; self.tokens.append(t)
        self.passes += 1; self.read_n += len(chunk); return None if want is None else hash((self.rec, tuple(self.kv[:self.pos]))) % 50000
    def announce(self, ids): assert not ids or ids[:self.pos] == self.tokens
    def save_rec(self): return self.rec
    def load_rec(self, h): self.rec = h
    def save_kv(self): return list(self.kv)
    def load_kv(self, h): self.kv = list(h)
def cold(ids):
    r = 0
    for t in ids: r = hash((r, t))
    return hash((r, tuple(ids))) % 50000
seed, rounds = (int(sys.argv[1]), int(sys.argv[2])) if len(sys.argv) > 2 else (0, 1500); R = random.Random(seed); cv.SNAP_EVERY = [2048, 60, 150, 400][seed % 4]; tk = lambda n: [R.randrange(50000) for _ in range(n)]
def system(n): return [cv.IM_START, cv.SYSTEM] + tk(n) + [cv.IM_END, 198]
def run(C, ids, n):
    assert C.begin(ids) == C.card.pos <= len(ids) - 1; x = C.read(ids, True); out = []
    for _ in range(n):
        assert x == cold(ids + out), "stale state"; out.append(x)
        if C.card.pos + 1 > C.card.ctx: break
        x = C.card.read([x], True)
    return out
bad = 0; c = Fake(); C = cv.Conversations(c); systems = [system(5), system(300), []]; talks = []; total = 0
for r in range(rounds):
    k = R.random()
    if not talks or k < .12: talks.append([R.choice(systems) + tk(R.choice([1, 3, 22, 23, 24, 200, 900]))]); t = talks[-1]
    else: t = R.choice(talks[-7:])
    ids = list(t[-1])
    if len(ids) > 3900: talks.remove(t); continue
    if k > .93 and len(ids) > 10: ids = ids[:R.randrange(5, len(ids))] + tk(R.randrange(1, 30))          # an edited earlier message
    if .90 < k <= .93: C.begin(ids); C.read(ids, True, cancelled=lambda: c.passes % 3 == 0)              # a client that went away
    out = run(C, ids, R.randrange(1, 40)); total += len(ids)
    mode = R.random(); nxt = tk(R.randrange(1, 60))
    t.append(ids + out + nxt if mode < .5 else ids[:-1] + [7] + out[len(out) // 2:] + nxt if mode < .9 else ids)   # plain, reasoning dropped, asked again
    assert len(C.parked) <= cv.PARKED and all(len(x.snaps) <= cv.SNAPS for x in C.parked + [C.live])
print(f"PASS seed {seed}: {rounds} requests, every token as from a cold start; prompt tokens {total}, tokens put through the card {c.read_n}; {C.stats}")
c = Fake(); C = cv.Conversations(c); a = tk(3000); b = tk(3000); run(C, a, 5); run(C, b, 5); n0 = c.read_n; run(C, a + [cold(a)] + tk(10), 1); assert c.read_n - n0 < 40, c.read_n - n0; print("PASS a 3,000-token conversation comes back after another one with", c.read_n - n0, "tokens read")
class Bad(cv.Conversations):                                                                              # control: forget to restore the rows
    def begin(self, ids): f = self.card.load_kv; self.card.load_kv = lambda h: None; r = super().begin(ids); self.card.load_kv = f; return r
C = Bad(Fake()); run(C, a, 5); run(C, b, 5)
try: run(C, a + tk(10), 1); print("FAIL the control was not noticed"); sys.exit(1)
except AssertionError as e: print("PASS control: missing rows are noticed:", e)
