"""One real layer (attention or GDN, hyper-connections, router, experts, n-gram block) end to end on the simulator, fed the reference's
exact input token by token; its own state (recurrent state, K/V, indexer keys) builds up as in serving. Random weights, real shapes.
usage: layer_test.py ours|orig LAYER ROWS chained|partial [TOKENS]    LAYER 0, 2 = GDN, 1 = n-gram + GDN, 3 = attention (sparse from the pass that reaches token 8)
env CHIPS (2), Q4_QSA_GMIN=0 = the gathered-keys attention. orig = unchanged p100a port on simulated Blackhole (baseline). Needs cache/ref_4_8_4.pt: model_test.py ref 0 8 4 4 -"""
import sys, os, json, time, types, faulthandler, torch, ttnn
faulthandler.dump_traceback_later(100, repeat=True)
Q = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")); t0 = time.time()
which, K, T, mode = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
sys.path.insert(0, os.path.join(Q, "ref/p100a" if which == "orig" else "port")); torch.set_num_threads(8)
def log(*a): print(f"[{time.time() - t0:5.1f}s]", *a, flush=True)
if which == "orig":          # an import the traced model never calls
    n = "models.experimental.gated_attention_gated_deltanet.tt.ttnn_delta_rule_ops"; p = n.split(".")
    for i in range(1, len(p) + 1): sys.modules[".".join(p[:i])] = types.ModuleType(p[i - 1])
    sys.modules[n].recurrent_gated_delta_rule_decode_ttnn = None
from tt_qwen4.weights import RandomSource, _tile
from tt_qwen4.fast import Qwen4Fast
base = json.load(open(f"{Q}/ref/config/config.json"))["text_config"]; BUD, NREF = 4, 8; N = int(sys.argv[5]) if len(sys.argv) > 5 else NREF
class Src(RandomSource):     # the port's layer 0 is the real layer K
    nm = staticmethod(lambda n: f"layers.{K}." + n[9:] if n.startswith("layers.0.") else n)
    def _raw(self, n): return super()._raw(self.nm(n))
    def t(self, n):
        if n == "embed_tokens.weight": return torch.load(f"{Q}/cache/rand/{n}.pt", mmap=True)
        return super().t(self.nm(n))
    def dense_tile(self, n): return _tile(torch.zeros(1, 1, 2048, 32), "bfp8") if n == "lm_head.weight" else super().dense_tile(self.nm(n))
    def expert_group(self, L, k, g): return ttnn.load_tensor(f"{Q}/cache/rand/L{K}_{k}_{g}.tensorbin")
    def expert_group_dc(self, L, k, g): return None
src = Src(dict(base, indexer_budget=BUD), 4); src.cfg = dict(src.cfg, layer_types=[base["layer_types"][K]] * 4, ple_layer_ids=[1 if K == 1 else 2])
ref = torch.load(f"{Q}/cache/ref_4_8_4.pt"); import numpy as np
toks = np.random.default_rng(3).integers(0, base["vocab_size"], NREF).tolist(); toks[NREF // 3] = base["eos_token_id"]; Rin, want = ref["inp"][K], ref["inp"][K + 1]
if which == "orig": dev = ttnn.open_device(device_id=0, l1_small_size=32768); host = ttnn.to_torch
else:
    from tt_qwen4.mesh import open_n300
    dev = open_n300(int(os.environ.get("CHIPS", 2)))
    def host(t):
        o = [ttnn.to_torch(q) for q in ttnn.get_device_tensors(t)]; assert all(torch.equal(o[0], q) for q in o), "the chips disagree"; return o[0]
m = Qwen4Fast(dev, src, T=T, max_ctx=4096, n_layers=1, verbose=False); m.keep["ple"] = m.ple_E; w, c = m.w, m.cfg
log(dev.arch(), "chips", 1 if which == "orig" else dev.get_num_devices(), f"layer {K} loaded, {m.bytes / 2**30:.2f} GiB a chip")
def seg(self, R):
    inp = self._pad32(self.inp); ng = ttnn.slice(inp, [0, 0, 0, self.H], [1, 1, 32, 2 * self.H]); rope = self._rope_set(self.ropes)
    if K == 1: R = self.ple_t(R, ng)
    if which == "ours":
        from tt_qwen4.fast import Residual
        res = Residual(self, R); x = res.read(w["layers.0.hca"], share=(self.at if c.is_attention(0) else self.gs) is not None); res.write(self.attn_t(0, x, rope) if c.is_attention(0) else self.gdn_t(0, x)); xm = res.read(w["layers.0.hcm"], w["layers.0.mlp.router"] if self.ms is not None else None); self.xm = host(xm)[0, 0, :T].float(); res.write(self.moe_t(0, xm)); return res.get()
    x, Rn = self.hc_read(R, w["layers.0.hca"]); y = self.attn_t(0, x, rope) if c.is_attention(0) else self.gdn_t(0, x); R = self.hc_write(R, Rn, y, w["layers.0.hca"])
    x, Rn = self.hc_read(R, w["layers.0.hcm"]); return self.hc_write(R, Rn, self.moe_t(0, x), w["layers.0.hcm"])
def stat(a, b): a, b = a.double(), b.double(); return float((a - b).norm() / b.norm()), float((a * b).sum() / (b * b).sum()), float(torch.corrcoef(torch.stack([a.flatten(), b.flatten()]))[0, 1])
m.reset(); got, info, i, xms, tie = [], [], 0, [], []; print(f"case {which} layer {K} rows {T} {mode}")
while m.pos < N:
    pos = m.pos; ch = toks[:N][pos: pos + T]; nv = len(ch); n = nv if mode == "chained" else min(nv, 1 + i % T); i += 1
    m._inputs(ch + [ch[-1]] * (T - nv)); m.sparse = (pos + T) // c.compress > c.idx_budget // c.compress; m.probe = {}
    R = torch.zeros(1, 4, 32, 2048); R[0, :, :nv] = Rin[pos: pos + nv].reshape(nv, 4, 2048).permute(1, 0, 2)
    if nv < T: R[0, :, nv:T] = R[0, :, nv - 1: nv]
    out = host(seg(m, m._up(R)))[0, :, :T].permute(1, 0, 2).reshape(T, -1); got += list(out[:n]); xms += list(m.xm[:n]) if which == "ours" else []; m._v_tokens = ch + [ch[-1]] * (T - nv); m.commit(n)
    if m.sparse and m.probe: info.append((pos + T - 1, m.probe[0]))
    log("tokens", m.pos, "sparse" if m.sparse and K == 3 else "")
if xms:                      # which experts the card's router input picks, against the reference; a different 8th expert is a near-tie, not an error of the math
    lg = torch.stack(xms).double() @ src.t("layers.0.mlp.gate.weight").double().T
    for t in range(min(N, len(xms))):
        v, i_ = torch.sort(lg[t], descending=True); r = ref["routing"][K][t]
        if set(i_[:8].tolist()) != set(r): print(f"NOTE token {t}: experts {sorted(i_[:8].tolist())}, reference {sorted(r)}; 8th and 9th logit {float(v[7]):.5f} {float(v[8]):.5f} (spread of all {float(lg[t].std()):.2f})")
    srt = torch.sort(lg, dim=-1, descending=True)[0]; gap = (srt[:, 7] - srt[:, 8]).tolist(); tie = [t for t, g in enumerate(gap) if g < 1e-3]; print("NOTE gap between the 8th and the 9th expert's logit:", " ".join(f"{g:.5f}" for g in gap))
Rin, want = Rin[:N], want[:N]; G = torch.stack(got); NT = N
if tie: print(f"NOTE tokens {tie}: the 8th and the 9th expert are within 1e-3, so either may be picked; judged without them"); keep = [t for t in range(N) if t not in tie]; Rin, want, G = Rin[keep], want[keep], G[keep]; N = len(keep)
inc, winc = G - Rin, want - Rin; bad = 0
for name, a, b, lim in (("output", G, want, 1e-2), ("what the layer adds", inc, winc, 3e-2)):
    rel, gain, pcc = stat(a, b); worst = max(stat(a[t], b[t])[0] for t in range(N)); ok = rel < lim and worst < 2 * lim; bad += not ok
    if not ok: print("     error of each token:", " ".join(f"{stat(a[t], b[t])[0]:.1e}" for t in range(N)))
    print(f"{'PASS' if ok else 'FAIL'} {name:20s} rel err {rel:.2e} (limit {lim:.0e}) gain {gain:.4f} pcc {pcc:.6f} worst token {worst:.2e}")
if info:
    sel = [s for s in info if s[0] < NT]; good = all(v == ref["sel"][3][p] for p, v in sel) and (bool(sel) or NT < 8); bad += not good; print(f"{'PASS' if good else 'FAIL'} sparse attention: keys kept (token, count) {sel}, reference {[ref['sel'][3][p] for p, _ in sel]}")
print("RESULT", "all passed" if not bad else f"{bad} failed", flush=True); os._exit(bad)
