"""ahead.Ahead against making the rows pass by pass, with the reference's n-gram numbers: same rows for any way of cutting the prompt; other tokens or places are refused."""
import sys, os, random, json, numpy as np, torch
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "port"))
from tt_qwen4.ahead import Ahead
from ref.model import Config, Reference
class Src: pass
cfg = Config.from_dict(json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "../ref/config/config.json")))["text_config"]); R = Reference.__new__(Reference); R.cfg = cfg; C = cfg.ngram - 1
def make(t, prev): i = R.ngram_ids(t, prev); assert len(prev) == C and i.shape == (len(t), 16); return torch.cat([torch.tensor(t)[:, None].double(), torch.from_numpy(i).double()], -1)
rng = random.Random(5); a = Ahead(make, 23, C); n_ok = refused = 0
for case in range(300):
    n = rng.randint(1, 1500); ids = [rng.choice((rng.randrange(1000), cfg.eos if rng.random() < .2 else 7)) for _ in range(n)]; pos = rng.randrange(n); first = [cfg.eos] * C; a.start(ids, pos, first)
    while pos < n:
        k = min(n - pos, 23 if rng.random() < .9 else rng.randint(1, 23)); want = make(ids[pos: pos + k], (first + ids[:pos])[-C:]); got = a.take(pos, ids[pos: pos + k]); assert got is not None and torch.equal(got, want), (case, pos, k); n_ok += 1
        if rng.random() < .05: t = ids[pos: pos + k]; t[rng.randrange(k)] += 1; assert a.take(pos, t) is None and a.take(n, [1]) is None; refused += 1
        pos += k
        if rng.random() < .003: break
a.stop(); assert a.take(0, [1]) is None
print(f"PASS {n_ok} passes with the same rows, {refused} with other tokens refused", flush=True); os._exit(0)
