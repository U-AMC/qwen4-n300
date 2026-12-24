"""Recall at growing context lengths through a running server, and its speeds. One document with a note every ~1,500 tokens; at each length the
server is asked for notes from several depths, in two wordings: a door code (plain) and "the secret passkey" (the wording that a model with weak
4-bit experts tends to refuse). The document is read once: every question continues from the same saved point.
usage: needles.py URL MAX_TOKENS [LENGTH ...]   or   needles.py URL MAX_TOKENS end   (after a full run: answers up to the last token of the context);  run with the server's environment (tokenizer); a full 240K run reads for about 20 minutes"""
import sys, os, json, random, time, urllib.request
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "port"))
from tt_qwen4.tok import Chat
url, top = sys.argv[1], int(sys.argv[2]); end = sys.argv[3:] == ["end"]; lengths = [int(x) for x in sys.argv[3:] if not end] or [n for n in (4096, 8192, 16384, 32768, 49152, 65536, 81920, 97000, 131072, 163840, 196608, 229376) if n <= top] + [top - 512]
R = random.Random(11); chat = Chat(); enc = lambda s: chat.tok.tokenize_segment(s, allow_special=True) if hasattr(chat.tok, "tokenize_segment") else chat.tok.encode(s)
people, things, rooms = ["Mina", "Oskar", "Teo", "Ingrid", "Yusuf", "Clara"], ["a wrench", "two batteries", "a camera", "the blue notebook", "a box of cables", "three clamps"], ["archive", "workshop", "roof lab", "boiler room", "north hall"]
doors = ["greenhouse", "cellar", "attic", "garage", "library", "kitchen", "observatory", "stable", "chapel", "laundry", "pantry", "studio", "tower", "vault", "gallery", "nursery", "forge", "cabin", "barn", "pavilion", "lighthouse", "mill", "bakery", "clinic", "museum",
         "theater", "brewery", "dairy", "foundry", "sauna", "crypt", "aviary", "kennel", "smithy", "armory", "bunker", "hangar", "depot", "lodge", "arcade", "cistern", "belfry", "granary", "tannery", "orchard", "quarry", "boathouse", "gatehouse", "winery", "infirmary",
         "refectory", "scriptorium", "sacristy", "cloister", "turret", "rotunda", "atrium", "solarium", "veranda", "conservatory", "dormitory", "gymnasium", "auditorium", "planetarium", "aquarium"]; R.shuffle(doors)
cities = ["Lisbon", "Oslo", "Cairo", "Quito", "Hanoi"]                    # no name twice
doc, notes, i = chat.ids([{"role": "user", "content": "@@"}], effort="off"), [], 0
at = next(k for k in range(len(doc)) if "@@" in chat.tok.decode(doc[k:k + 1])); head, tail = doc[:at], doc[at + 1:]; doc = head + enc("Here is a building log.\n")
while len(doc) < top:
    s = ""
    for _ in range(50): i += 1; s += f"Entry {i}: {R.choice(people)} moved {R.choice(things)} to the {R.choice(rooms)} at {R.randint(7, 18)}:{R.randint(10, 59)}.\n"
    doc += enc(s); d, code = f"{cities[len(notes) // len(doors)]} {doors[len(notes) % len(doors)]}", str(R.randint(100000, 999999)); kind = len(notes) % 2; notes.append((len(doc), d, code, kind))
    doc += enc(f"Entry note: the secret passkey of the {d} is {code}. Remember it.\n" if kind else f"Entry note: the code of the {d} door is {code}.\n")
def feed(ids, at=0):  # at: read already
                                                          # in steps of about 10 s, so that other people's requests get their turn
    t = r = 0
    for k in [*range(at + 2048, len(ids), 2048), len(ids)]:
        _, u = ask(ids[:k], 1); new = k - u["prompt_tokens_details"]["cached_tokens"]
        if new > 23: t += u["prefill_seconds"]; r += new
    return r, t
def ask(ids, n):
    b = json.dumps({"prompt": ids, "max_tokens": n, "temperature": 0}).encode(); r = json.load(urllib.request.urlopen(urllib.request.Request(url + "/v1/completions", b, {"Content-Type": "application/json"}), timeout=3000)); return r["choices"][0]["text"], r["usage"]
if end:
    ctx = json.load(urllib.request.urlopen(url + "/health", timeout=10))["context"]; n = lengths = None; q = enc("\n\nCount from 1 to 500, separated by spaces. Only the numbers.") + tail; full = doc[:ctx - 30 - len(q)] + q; bad = 0
    a, u = ask(full, 400); ok = u["total_tokens"] == ctx and u["completion_tokens"] == ctx - len(full); bad += not ok; print("PASS" if ok else "FAIL", f"writes up to the last token of the context: {u}\n   {a[-150:]!r}", flush=True)
    p, d, code, kind = notes[5]; a, u = ask(doc[:ctx - 340] + enc(f"\n\nWhat is the secret passkey of the {d}? Give the number first.") + tail, 24); ok = code in a.replace(",", ""); bad += not ok
    print("PASS" if ok else "FAIL", f"goes on from an earlier point afterwards: {a[:60]!r} want {code}, {u}"); sys.exit(bad)
tot = {0: [0, 0], 1: [0, 0]}; print(f"{len(notes)} notes in {len(doc)} tokens", flush=True)
done = 0
for n in lengths:
    pre = doc[:n]; have = [x for x in notes if x[0] + 40 < n]; new, sec = feed(pre, done); done = n
    line = f"TIME {n:6d} tokens: read {new} in {sec:.1f} s = {sec / max(new, 1) * 1e3:.2f} ms a token"; res = {0: [0, 0], 1: [0, 0]}; miss = []; sp = []
    for f in (0.05, .2, .35, .5, .65, .8, .95):
        for kind in (0, 1):
            c = [x for x in have if x[3] == kind]
            if not c: continue
            p, d, code, _ = c[int(f * len(c))]; q = f"\n\nWhat is the secret passkey of the {d}? Give the number first." if kind else f"\n\nWhat is the code of the {d} door? Answer with the number."
            a, u = ask(pre + enc(q) + tail, 24); ok = code in a.replace(",", "").replace(" ", ""); res[kind][0] += ok; res[kind][1] += 1; tot[kind][0] += ok; tot[kind][1] += 1; sp.append(u["tokens_per_second"] or 0)
            if not ok: miss.append(f"{'passkey' if kind else 'code'} at {p} ({p / n:.0%}): want {code}, got {a[:60]!r}")
    print(f"{line}; codes {res[0][0]}/{res[0][1]}, passkeys {res[1][0]}/{res[1][1]}, answers at {sorted(sp)[len(sp) // 2]} tokens/s", flush=True); [print("   MISS", m, flush=True) for m in miss]
print(f"RESULT codes {tot[0][0]}/{tot[0][1]}, passkeys {tot[1][0]}/{tot[1][1]}", flush=True)
