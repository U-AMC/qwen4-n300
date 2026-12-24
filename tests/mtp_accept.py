"""How often the MTP drafts are right, on texts the card wrote (tests/mtp_dump.py), computed on the host from the original weights: drafts 1..3 (chained as spec.py does), as a
simulated loop with K drafts a round, and for sampling with min(p, q). usage: mtp_accept.py DUMP.pt HF_DIR [MODE ...]   no card
MODE = joint|branch[,wN: the draft layer sees only its last N cells][,new: none of the prompt but its last 23][,none: no prompt cells at all][,b4: experts rounded to 4 bits, as on the card][,b2][,vN: drafts only from the
token ids below N]"""
import sys, os, math, time, torch, torch.nn.functional as F
R_ = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "ref", "p100a"); sys.path.insert(0, R_)
from ref.weights import Weights
from ref.model import Config, norm1p
torch.set_grad_enabled(False); torch.set_num_threads(int(os.environ.get("THREADS", 48))); W = Weights(sys.argv[2]); c = Config.from_dict(W.cfg); t = lambda n: W.t(n).float(); H, D, L = c.hidden, c.head_dim, "layers.40."
data = torch.load(sys.argv[1], weights_only=False); w = {}; g = lambda n: w.setdefault(n, t(n)) if n not in w else w[n]
emb, lm = t("embed_tokens.weight"), t("lm_head.weight"); from_full = lambda n: torch.from_numpy(W._files[W.where[W._full(n)]].raw(W._full(n))[0]) if False else t(n)
gu, dn = t("mtp.layers.0.mlp.experts.gate_up_proj"), t("mtp.layers.0.mlp.experts.down_proj"); print("weights", tuple(gu.shape), tuple(dn.shape), flush=True)
def read(R, p, inj=True):
    n = norm1p(R, g(p + "hc_norm.weight"), c.eps, H); m = torch.sigmoid(F.silu(n @ g(p + "input_mix_weight_down.weight").T / 4) @ g(p + "input_mix_weight_up.weight").T).view(-1, 4, H)
    return (m * n.view(-1, 4, H)).mean(1), (2 * torch.sigmoid(n @ g(p + "block_inject_weight.weight").T / 4) if inj else None)
write = lambda R, i, y: (R.view(-1, 4, H) + i[:, :, None] * y[:, None]).reshape(R.shape)
def rope(x, pos):
    inv = 1.0 / c.rope_theta ** (torch.arange(0, c.rope_dim, 2).float() / c.rope_dim); a = pos.float()[:, None] * inv; co, si = a.cos()[:, None], a.sin()[:, None]; h = c.rope_dim // 2
    return torch.cat([x[..., :h] * co - x[..., h:2 * h] * si, x[..., h:2 * h] * co + x[..., :h] * si, x[..., 2 * h:]], -1)
def moe(x):
    p = L + "mlp."; v, i = torch.softmax(x @ g(p + "gate.weight").T, -1).topk(c.top_k, -1); v = v / v.sum(-1, keepdim=True); o = torch.zeros_like(x)
    for e in i.unique().tolist():
        r, k = (i == e).nonzero(as_tuple=True); h = x[r] @ gu[e].T; o.index_add_(0, r, v[r, k][:, None] * ((F.silu(h[:, :512]) * h[:, 512:]) @ dn[e].T))
    s = p + "shared_expert."; return o + (F.silu(x @ g(s + "gate_proj.weight").T) * (x @ g(s + "up_proj.weight").T)) @ g(s + "down_proj.weight").T * torch.sigmoid(x @ g(p + "shared_expert_gate.weight").T)
def bfp(x, bits):            # shared exponent for 16 values along the last axis, as the card's block formats
    y = x.reshape(-1, 16); e = torch.floor(torch.log2(y.abs().amax(-1, keepdim=True).clamp_min(1e-30))); u = 2.0 ** (e - (bits - 2)); return ((y / u).round().clamp(-(2 ** (bits - 1) - 1), 2 ** (bits - 1) - 1) * u).reshape(x.shape)
SEE, SAVE = {}, []
def seen(n, P_):            # which main cells the row whose first cell is c may look at
    a, b = torch.arange(n)[:, None], torch.arange(P_)[None]; return (b <= a) & (b > a - SEE["w"]) & ((b >= SEE["lo"]) | (a < SEE["lo"]))
def cell(R, tok, pos, main, chain, joint):
    """a cell for each row: residual R [n, 4H], the token after it, its position; main = (K, V) of the cells 0..P-1 (row r sees those < its first cell) or None: these rows are the main cells"""
    a = L + "self_attn."; n = len(tok); e = norm1p(emb[tok], g("mtp.pre_fc_norm_embedding.weight"), c.eps) @ g("mtp.fc_embedding.weight").T
    x = norm1p(R, g("mtp.pre_fc_norm_hidden.weight"), c.eps, None if joint else H).view(n, 4, H) @ g("mtp.fc_hidden.weight").T + e[:, None]; R = x.reshape(n, 4 * H); x, inj = read(R, L + "attn_hyper_connection.")
    qg = (x @ g(a + "q_proj.weight").T).view(n, 16, 2 * D); q = rope(norm1p(qg[..., :D], g(a + "q_norm.weight"), c.eps), pos); k = rope(norm1p((x @ g(a + "k_proj.weight").T).view(n, 2, D), g(a + "k_norm.weight"), c.eps), pos); v = (x @ g(a + "v_proj.weight").T).view(n, 2, D)
    q2 = q.view(n, 2, 8, D)
    if main is None: K, V = k, v; s = torch.einsum("nkhd,pkd->nkhp", q2, K).masked_fill(~seen(n, n)[:, None, None], -math.inf); o = torch.einsum("nkhp,pkd->nkhd", (s / 16).softmax(-1), V)
    else:
        K, V, first = main; s = torch.einsum("nkhd,pkd->nkhp", q2, K).masked_fill(~seen(n, len(K))[:, None, None], -math.inf); ch = chain + [(k, v)]
        sc = torch.stack([torch.einsum("nkhd,nkd->nkh", q2, kk) for kk, _ in ch], -1); w_ = (torch.cat([s, sc], -1) / 16).softmax(-1); o = torch.einsum("nkhp,pkd->nkhd", w_[..., :len(K)], V) + sum(w_[..., len(K) + j, None] * vv[:, :, None] for j, (_, vv) in enumerate(ch))
    y = (o.reshape(n, 16 * D) * torch.sigmoid(qg[..., D:].reshape(n, 16 * D))) @ g(a + "o_proj.weight").T; R = write(R, inj, y); x, inj = read(R, L + "mlp_hyper_connection."); R = write(R, inj, moe(x)); h, _ = read(R, "mtp.hyper_connection_mixer.", False)
    return h @ lm.T, R, k, v
def nucleus(v): p = v.softmax(-1); p = p * (p.cumsum(-1) - p < 0.95); return p / p.sum(-1, keepdim=True)
G0, D0 = gu, dn
for mode in sys.argv[3:] or ["branch"]:
    tot = {}; opt = mode.split(","); SEE["w"] = next((int(o[1:]) for o in opt if o[0] == "w"), 1 << 30); b_ = 4 if "b4" in opt else 2 if "b2" in opt else 0; gu, dn = (bfp(G0, b_), bfp(D0, b_)) if b_ else (G0, D0)
    for q, d in enumerate(data):
        ids = torch.tensor(d["ids"]); n = len(ids) - 1; SEE["lo"] = max(0, d["start"] - 23) if "new" in opt else d["start"] if "none" in opt else 0; R = d["R"][:n].float().reshape(n, 4 * H); pos = torch.arange(n); t0 = time.time(); lg, R1, K, V = cell(R, ids[1:], pos, None, [], opt[0] == "joint"); lg = lg[:, : next((int(o[1:]) for o in opt if o[0] == "v"), lg.shape[-1])]; d1 = lg.argmax(-1); drafts, chain, Rj, last = [d1], [], R1, d1; SAVE.append(d1.tolist())
        for j in ((1, 2) if not os.environ.get("ONE") else ()): lj, Rj, kj, vj = cell(Rj, last, pos + j, (K, V, pos), chain, opt[0] == "joint"); last = lj.argmax(-1); drafts.append(last); chain = chain + [(kj, vj)]
        s, N = d["start"], len(ids); row = {}; ok = [torch.tensor([bool(c_ + 2 + j < N and drafts[j][c_] == ids[c_ + 2 + j]) for c_ in range(n)]) for j in range(len(drafts))] + [torch.zeros(n, dtype=torch.bool)] * (3 - len(drafts)); cells = [c_ for c_ in range(s - 1, N - 2)]
        row["a1"] = (sum(bool(ok[0][c_]) for c_ in cells), len(cells)); r2 = [c_ for c_ in cells if ok[0][c_] and c_ + 3 < N]; row["a2"] = (sum(bool(ok[1][c_]) for c_ in r2), len(r2)); r3 = [c_ for c_ in r2 if ok[1][c_] and c_ + 4 < N]; row["a3"] = (sum(bool(ok[2][c_]) for c_ in r3), len(r3))
        for k in (1, 2, 3):                                            # rounds: the token at x is known (cell x - 1), its k drafts go into the pass with it
            x, rounds = s, 0
            while x < N - 1:
                a = 0
                while a < k and ok[a][x - 1]: a += 1
                x += a + 1; rounds += 1
            row[f"K{k}"] = (x - s, rounds)
        if d["sampled"]:
            c_ = torch.tensor(cells); p = nucleus(d["V"][c_ + 1].float()); pi = d["I"][c_ + 1]; qv, qi = lg[c_].topk(20); qq = nucleus(qv); m = (qi[:, :, None] == pi[:, None, :]).float(); pq = (m * p[:, None]).sum(-1); row["min(p,q)"] = (float(torch.minimum(pq, qq).sum()), len(cells)); row["p(d1)"] = (float(pq[:, 0].sum()), len(cells))
        for k, (a, b) in row.items(): z = tot.setdefault((k, "sampled" if d["sampled"] else "greedy"), [0, 0]); z[0] += a; z[1] += b
        if not os.environ.get("BRIEF"): print(f"ACCEPT {mode} {q} {d['effort']:4s} {'sampled' if d['sampled'] else 'greedy ':8s}" + "  ".join(f"{k} {a / max(b, 1):.3f}" for k, (a, b) in row.items()) + f"   ({time.time() - t0:.0f} s) {d['prompt'][:40]!r}", flush=True)
    if os.environ.get("BRIEF"): print(f"BRIEF {mode:24s}" + "  ".join(f"{kind} {k} {tot[(k, kind)][0] / tot[(k, kind)][1]:.3f}" for kind in ("greedy", "sampled") for k in ("a1", "K1", "K2")), flush=True); continue
    for (k, kind), (a, b) in sorted(tot.items()): print(f"TOTAL {mode} {kind:8s}{k:9s}{a / b:.3f}  of {b}", flush=True)
if os.environ.get("SAVE"): torch.save(SAVE, os.environ["SAVE"])
