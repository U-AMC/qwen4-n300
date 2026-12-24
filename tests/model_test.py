"""Real layer pattern (GDN, GDN + n-gram, GDN, attention) with random weights at the real shapes, against the float32 reference.
usage: model_test.py ours|orig ROWS TOKENS LAYERS BUDGET MODES     MODES: chained (passes of ROWS, keep all) , partial (keep 1, 2, .. rows)
       model_test.py ref 0 TOKENS LAYERS BUDGET -                  only computes and caches the reference
orig = the unchanged p100a port on a simulated Blackhole: the baseline for the errors. Weights: gen_rand.py, reference: cache/ref_*.pt"""
import sys, os, json, time, faulthandler, numpy as np, torch, ttnn
faulthandler.dump_traceback_later(45, repeat=True)      # where a slow run is
Q = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")); t0 = time.time()
which, T, ntok, nl, budget, modes = sys.argv[1], *map(int, sys.argv[2:6]), sys.argv[6].split(",")
sys.path.insert(0, os.path.join(Q, "ref/p100a" if which == "orig" else "port"))
def log(*a): print(f"[{time.time() - t0:5.1f}s]", *a, flush=True)
torch.set_num_threads(16)
from tt_qwen4.weights import RandomSource
class Src(RandomSource):
    def expert_group(self, L, k, g):
        f = f"{Q}/cache/rand/L{L}_{k}_{g}.tensorbin"
        return ttnn.load_tensor(f) if os.path.exists(f) else super().expert_group(L, k, g)
    def _file(self, f, make, load, save):
        if not os.path.exists(f): tmp = f"{f}.{os.getpid()}.tensorbin"; save(tmp, make()); os.rename(tmp, f); log("cached", os.path.basename(f))
        return load(f)
    def dense_tile(self, n):
        if n != "lm_head.weight": return super().dense_tile(n)
        return self._file(f"{Q}/cache/rand/lm_head.tensorbin", lambda: super(Src, self).dense_tile(n), ttnn.load_tensor, ttnn.dump_tensor)
    def t(self, n):
        if n not in ("lm_head.weight", "embed_tokens.weight") or n in self._cache: return super().t(n)
        self._cache[n] = self._file(f"{Q}/cache/rand/{n}.pt", lambda: super(Src, self).t(n), lambda f: torch.load(f, mmap=True), lambda f, v: torch.save(v.contiguous().clone(), f)); return self._cache[n]
    def expert_group_dc(self, L, k, g): return None
cfg = json.load(open(f"{Q}/ref/config/config.json"))["text_config"]
if budget: cfg = dict(cfg, indexer_budget=budget)
src = Src(cfg, nl); rng = np.random.default_rng(3); toks = rng.integers(0, cfg["vocab_size"], ntok).tolist(); toks[ntok // 3] = cfg["eos_token_id"]
rf = f"{Q}/cache/ref_{nl}_{ntok}_{budget}.pt"
if which != 'cache' and not os.path.exists(rf):
    from ref.model import Reference
    r = Reference(src, threads=8); r.cfg.n_layers = nl; lg, _, _ = r.forward(toks, keep_inputs=True, logits="all")
    torch.save(dict(lg=lg, inp=r.trace["input"], sel=r.trace["selected"], routing=r.trace["routing"]), rf + f".{os.getpid()}"); os.rename(rf + f".{os.getpid()}", rf); log("reference done")
if which == "cache": src.t("lm_head.weight" if T else "embed_tokens.weight"); os._exit(0)
if which == "ref": os._exit(0)
ref = torch.load(rf)
from tt_qwen4.fast import Qwen4Fast
if which == "orig": dev = ttnn.open_device(device_id=0, l1_small_size=32768)
else:
    from tt_qwen4.mesh import open_n300
    dev = open_n300(int(os.environ.get("CHIPS", 2)))
g = dev.compute_with_storage_grid_size(); log(dev.arch(), "chips", 1 if which == "orig" else dev.get_num_devices(), "grid", g.x, g.y)
m = Qwen4Fast(dev, src, T=T, max_ctx=4096, n_layers=nl, verbose=False); m.qsa_probe = True; log(f"loaded, {m.bytes / 2**30:.2f} GiB a chip")
def stat(a, b):
    a, b = a.double(), b.double(); rel = float((a - b).norm() / b.norm()); return rel, float((a * b).sum() / (b * b).sum()), float(torch.corrcoef(torch.stack([a.flatten(), b.flatten()]))[0, 1])
bad = 0
for mode in modes:
    m.reset(); got, lgs, sel, pos, i = {L: [] for L in range(nl)}, [], {}, 0, 0
    while pos < ntok:
        ch = toks[pos: pos + T]; nv = len(ch); n = nv if mode != "partial" else min(nv, 1 + i % T); rows = {}
        am, lg = m.verify(ch + [ch[-1]] * (T - nv), logits=True, n_valid=nv, observe=lambda L, R: rows.__setitem__(L, R)); m.commit(n)
        lgs.extend(lg[:n]); [got[L].extend(R[:n]) for L, R in rows.items()]; [sel.setdefault(L, []).append((pos + T - 1, v)) for L, v in m.selected.items()]
        pos += n; i += 1; log(mode, "tokens read", pos)
    for L in range(nl):
        inp, out = ref["inp"][L].double(), ref["inp"][L + 1].double(); G = torch.stack(got[L]); rel, gain, pcc = stat(G, out); ok = pcc > 0.999; bad += not ok
        kind = "attention" if L % 4 == 3 else "GDN + n-gram" if L == 1 else "GDN"
        print(f"{'PASS' if ok else 'FAIL'} {mode} after layer {L} ({kind}): rel err {rel:.2e} gain {gain:.4f} pcc {pcc:.6f} | worst token pcc {min(stat(G[t], out[t])[2] for t in range(ntok)):.6f}")
    lgs = torch.stack(lgs); rel, gain, pcc = stat(lgs, ref["lg"]); ag = int((lgs.argmax(-1) == ref["lg"].argmax(-1)).sum()); ok = pcc > 0.999 and ag == ntok; bad += not ok
    print(f"{'PASS' if ok else 'FAIL'} {mode} logits: rel err {rel:.2e} gain {gain:.4f} pcc {pcc:.6f} | same next token {ag}/{ntok}" + (f" | sparse attention keys kept (row, card) {[(p, v) for p, v in sel[3]][-3:]} reference {ref['sel'][3][-3:]}" if sel else ""), flush=True)
print("RESULT", "all passed" if not bad else f"{bad} failed", flush=True); os._exit(bad)
