"""Where an answer of the card leaves the original model: place, both tokens, how far apart the original has them, rank of the card's token. In the first server's environment, like check_ref.py.
usage: PYBIN="$HOME/llm-serve/q4/venv/bin/python -I" tests/card_job.sh NAME tests/ref_where.py ANSWERS.json PROMPT_NUMBER [PLACE]"""
import sys, os, json, torch
sys.path.insert(0, os.path.expanduser("~/llm-serve/q4")); import q4engine
q = json.load(open(sys.argv[1]))[int(sys.argv[2])]; eng = q4engine.Engine(); c = eng.card; run = (c.ck1, c.ck2); ids, ans = q["ids"], q["new"]
try:
    c.ck1 = c.ck2 = c.ck4; r = eng.hf(input_ids=torch.tensor([ids + ans]), use_cache=False).logits[0, len(ids) - 1: -1].float(); c.ck1, c.ck2 = run
    for i, a in enumerate(ans):
        v, t = r[i].topk(8); b = int(t[0])
        if b != a: print(f"WHERE {i:3d} (position {len(ids) + i}): card {a}, original {b}, {float(v[0] - r[i, a]):.2f} apart, rank {int((r[i] > r[i, a]).sum()) + 1}, the original's 8 best: {[round(float(x), 2) for x in v]}", flush=True)
    if len(sys.argv) > 3:                                      # the same text with the original's experts in their usual, coarser setting: how much rounding alone moves this place
        r2 = eng.hf(input_ids=torch.tensor([ids + ans]), use_cache=False).logits[0, len(ids) - 1: -1].float(); at = int(sys.argv[3]); d = []
        for i in range(len(ans)): b = r[i].topk(20).indices; e = (r2[i] - r[i])[b]; d.append((round(float((e - e.mean()).pow(2).mean().sqrt()), 2), i))
        for n, x in (("fine", r), ("usual", r2)): v, t = x[at].topk(5); print(f"AT {at} original, {n} setting: token {ans[at]}: {float(x[at][ans[at]]):.2f}, rank {int((x[at] > x[at][ans[at]]).sum()) + 1}; best {[(int(k), round(float(y), 2)) for k, y in zip(t, v)]}", flush=True)
        print(f"FAR usual against fine: squared {sum(x * x for x, _ in d) / len(d):.3f}, farthest {sorted(d)[-8:]}, here {d[at]}", flush=True)
finally:
    getattr(eng, "close", lambda: None)()
print("done", flush=True)
