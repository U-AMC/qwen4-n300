"""The host reference's own first token (top 5) for the prompts of a card_probe.py file, and the first server's answers. Runs in the first
server's venv, changes nothing there. usage: PYBIN="$HOME/llm-serve/q4/venv/bin/python -I" tests/card_job.sh NAME tests/ref_top.py PROBE.json"""
import sys, os, json, time, torch
sys.path.insert(0, os.path.expanduser("~/llm-serve/q4")); import q4engine
P = {}
for q in json.load(open(sys.argv[1])): P.setdefault(tuple(q["ids"]), q["prompt"].split()[0])
eng = q4engine.Engine(); c = eng.card; run = (c.ck1, c.ck2)
show = lambda lg: ", ".join(f"{eng.tok.decode([int(i)])!r} {float(p):.2f}" for p, i in zip(*torch.topk(torch.softmax(lg.double(), -1), 5)))
try:
    for ids, name in P.items():
        t = time.time(); c.ck1 = c.ck2 = c.ck4; lg = eng.hf(input_ids=torch.tensor([ids]), use_cache=False).logits[0, -1].float(); c.ck1, c.ck2 = run
        print(f"REF {name} {len(ids)} tokens, reference {time.time() - t:.0f} s | {show(lg)}", flush=True)
        t = time.time(); a = list(eng.generate(list(ids), max_new=12, temperature=0.0)); print(f"REF {name} first server {time.time() - t:.0f} s | {eng.tok.decode(a)!r}", flush=True)
finally: eng.close()
print("done", flush=True)
