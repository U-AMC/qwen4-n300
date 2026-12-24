"""Scores answers with the host reference (HF model in float32, experts on the card at HiFi4): how often it picks the same token given the
same text. Also lets the first server's engine answer the same prompts and scores those. Runs in the first server's venv; changes nothing there.
usage (from ~/llm-serve/q4n300): PYBIN="$HOME/llm-serve/q4/venv/bin/python -I" tests/card_job.sh NAME tests/check_ref.py $PWD/log/gen_new.json"""
import sys, os, json, time, torch
sys.path.insert(0, os.path.expanduser("~/llm-serve/q4")); import q4engine
new = json.load(open(sys.argv[1])); eng = q4engine.Engine(); c = eng.card; run = (c.ck1, c.ck2)
def score(ids, ans):
    c.ck1 = c.ck2 = c.ck4; r = eng.hf(input_ids=torch.tensor([ids + ans]), use_cache=False).logits[0, len(ids) - 1: -1].float(); c.ck1, c.ck2 = run
    a = torch.tensor(ans); p = torch.log_softmax(r.double(), -1); return int((r.argmax(-1) == a).sum()), int((torch.topk(r, 5).indices == a[:, None]).any(-1).sum()), float(p[torch.arange(len(a)), a].sum())
try:
    tot = {"new port": [0, 0, 0., 0], "first server": [0, 0, 0., 0]}
    for q in new:
        st = {}; old = list(eng.generate(q["ids"], max_new=len(q["new"]), temperature=0.0, stats=st))
        for name, ans in (("new port", q["new"]), ("first server", old)):
            s = score(q["ids"], ans); t = tot[name]; t[0] += s[0]; t[1] += s[1]; t[2] += s[2]; t[3] += len(ans)
            print(f"CHECK {name:12s} same token {s[0]}/{len(ans)}, top 5 {s[1]}/{len(ans)}, mean log-prob {s[2] / len(ans):.3f} | {q['prompt'][:40]}", flush=True)
        print(f"   first server: {len(old) / st['decode_s']:.2f} tokens/s", flush=True)
    for n, t in tot.items(): print(f"TOTAL {n:12s} same token {t[0]}/{t[3]} ({100 * t[0] / t[3]:.1f} %), top 5 {100 * t[1] / t[3]:.1f} %, mean log-prob {t[2] / t[3]:.3f}", flush=True)
finally:
    eng.close()
print("done", flush=True)
