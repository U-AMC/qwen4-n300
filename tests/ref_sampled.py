"""Are sampled answers (mixed.py) what the original model would sample? For every token its rank and probability in the original (host, fp32, the same 4-bit experts), and the same for the tokens of foreign scraps.
Two steps: ref_sampled.py ids IN.json OUT.json (server environment), then in the first server's, like check_ref.py: ref_sampled.py score IN_ids.json..."""
import sys, os, json
if sys.argv[1] == "ids":
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "port")); os.environ.setdefault("Q4_WEIGHTS", os.path.expanduser("~/llm-serve/ext/lottolabs/hf")); from tt_qwen4.tok import Chat
    c = Chat(); o = []
    for r in json.load(open(sys.argv[2])):
        a = c.tok.encode(r["text"]); o.append(dict(ids=c.ids([{"role": "user", "content": r["q"]}], effort="off"), new=a, parts=[c.tok.decode([t]) for t in a]))
    json.dump(o, open(sys.argv[3], "w"), ensure_ascii=False); sys.exit()
import re, torch
sys.path.insert(0, os.path.expanduser("~/llm-serve/q4")); import q4engine
eng = q4engine.Engine(); c = eng.card; c.ck1 = c.ck2 = c.ck4
try:
    for f in sys.argv[2:]:
        n = out20 = outp = 0; lp = ent = 0.; odd = []
        for q in json.load(open(f)):
            ids, a = q["ids"], torch.tensor(q["new"]); r = torch.log_softmax(eng.hf(input_ids=torch.tensor([ids + q["new"]]), use_cache=False).logits[0, len(ids) - 1: -1].double(), -1); p = r[torch.arange(len(a)), a]
            v, _ = r.topk(20, -1); w = v.exp(); keep = (w.cumsum(-1) - w) < .95 * w.sum(-1, keepdim=True); low = torch.where(keep, v, torch.inf).amin(-1); rank = (r > p[:, None]).sum(-1) + 1        # the checkpoint's sampling: the 20 best, of these the first 95 %
            z = torch.where(keep, w, 0.); z = z / z.sum(-1, keepdim=True); ent += float(-(z * z.clamp_min(1e-30).log()).sum()); ps = torch.where(p >= low, p - torch.where(keep, w, 0.).sum(-1).log(), torch.nan); lp += float(ps.nansum())
            t = q["new"]; i = 0
            while i < len(t):                                                                  # a token repeated 4 times or more: how likely every step was
                j = i
                while j + 1 < len(t) and t[j + 1] == t[i]: j += 1
                if j - i >= 3 and re.search(r"\w", q["parts"][i]): print(f"  REPEAT {q['parts'][i]!r} x {j - i + 1} at {i} after {''.join(q['parts'][max(0, i - 8): i])!r}: probability of each {[round(float(x), 3) for x in p[i: i + 10].exp()]}, rank {rank[i: i + 10].tolist()}; first the original's best {[(int(k), round(float(x.exp()), 3)) for x, k in zip(*r[i].topk(3))]}", flush=True)
                i = j + 1
            n += len(a); out20 += int((rank > 20).sum()); outp += int((p < low).sum())
            for i, s in enumerate(q["parts"]):
                if i and re.search(r"[A-Za-zÀ-ɏ\u0400-\u04ff\u3040-\u30ff\u4e00-\u9fff\u0600-\u06ff]{2,}", s) and re.search(r"[가-힣]$", q["parts"][i - 1]): odd.append((s, int(rank[i]), round(float(p[i].exp()), 3)))
        print(f"SAMPLED {os.path.basename(f)}: {n} tokens, outside the original's 20 best {out20} ({100 * out20 / n:.1f} %), outside what it would sample {outp} ({100 * outp / n:.1f} %); mean log-prob of the others {lp / (n - outp):.3f}, expected {-ent / n:.3f}; foreign after Hangul (token, rank, probability): {odd[:24]}", flush=True)
finally: eng.close()
print("done", flush=True)
