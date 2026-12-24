"""What the port says to given prompts, read by the wide reader, one row at a time and in two parts; saves the answers for tests/check_ref.py.
usage: card_probe.py CTX NEW OUT.json"""
import sys, os, json, time, random, torch
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "port")); os.environ.setdefault("Q4_WEIGHTS", os.path.expanduser("~/llm-serve/ext/lottolabs/hf"))
from tt_qwen4.serve_n300 import Card, Chat
ctx, new, out = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3]; torch.set_grad_enabled(False); chat = Chat()
R = random.Random(3); w = "river stone cloud lamp violin harbor meadow copper lantern willow".split(); doc = lambda k: f"The secret word is {k}. " + " ".join(R.choice(w) for _ in range(900))
P = [(k, doc(k) + "\nWhat is the secret word? One word.") for k in ("zebra", "tundra")]
R2 = random.Random(5); L = [f"Entry {i}: {R2.choice(['Mina', 'Oskar', 'Teo'])} moved {R2.choice(['a wrench', 'two batteries', 'a camera'])} to the {R2.choice(['archive', 'workshop', 'roof lab'])} at {R2.randint(7, 18)}:{R2.randint(10, 59)}." for i in range(38)]; L.insert(9, "Entry note: the greenhouse code is 7194, set by Ingrid.")
P.append(("log", "\n".join(L) + "\n\nWhat is the greenhouse code? One sentence."))
c = Card(ctx, 23, 64); res = []
try:
    for name, text in P:
        ids = chat.ids([{"role": "user", "content": text}], effort="off")
        for how in ("wide", "one row"):
            c.reset(); t = time.perf_counter(); lg = None; step = c.P if how == "wide" else 1
            for i in range(0, len(ids), step): lg = c.read(ids[i:i + step], "logits" if i + step >= len(ids) else None)
            dt = time.perf_counter() - t; p = torch.softmax(lg, -1); v, ix = torch.topk(p, 5); top = [f"{chat.tok.decode([int(a)])!r} {float(b):.2f}" for a, b in zip(ix, v)]; g = [int(lg.argmax())]
            while len(g) < new and g[-1] not in (248046, 248044): g.append(c.read([g[-1]], "id"))
            print(f"PROBE {name} {how:8s} {len(ids)} tokens {dt:.1f} s | {', '.join(top)} | {chat.tok.decode(g)[:90]!r}", flush=True); res.append(dict(prompt=f"{name} {how}", ids=ids, new=g))
finally: c.close()
json.dump(res, open(out, "w")); print("done", flush=True)
