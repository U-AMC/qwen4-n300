"""One saved answer (card_gen.py) again on the card by three routes: the prompt reader, two rows a pass as in the answer, two rows with only the first kept. How far apart the logits are at each place.
usage: where_card.py CTX ANSWERS.json PROMPT PLACE   env TRACE_MB"""
import sys, os, json, torch
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "port")); torch.set_grad_enabled(False); torch.set_num_threads(16)
os.environ.setdefault("Q4_WEIGHTS", os.path.expanduser("~/llm-serve/ext/lottolabs/hf"))
from tt_qwen4.serve_n300 import Card
from tt_qwen4.tok import Chat
q, at = json.load(open(sys.argv[2]))[int(sys.argv[3])], int(sys.argv[4]); ids, ans = q["ids"], q["new"]; n0, full = len(ids), ids + ans; tok = Chat().tok; card = Card(int(sys.argv[1]), 23, int(os.environ.get("TRACE_MB", 60)), True); m = card.m; w = card.wide; print("ready", flush=True)
def start(upto):
    card.reset()
    while card.pos < upto: card.read(full[card.pos: min(upto, card.pos + 23)], None)
R = {}
try:
    start(n0 - 1); out = {}                                                                    # the reader, with the logits of all rows
    while card.pos < len(full) - 1:
        p, c = card.pos, full[card.pos: min(len(full) - 1, card.pos + 23)]
        for k in ("pos", "tokens", "ple_state"): w.__dict__[k] = m.__dict__[k]
        lg = w.verify(c + [c[-1]] * (23 - len(c)), n_valid=len(c), logits=True, head=True)[1]; w.commit(len(c))
        for k in ("pos", "tokens", "ple_state"): m.__dict__[k] = w.__dict__[k]
        for r in range(len(c)): out[p + r - n0 + 1] = lg[r].clone()
    R["reader"] = out
    for name in ("as answered", "first row only"):
        start(n0 - 1); out, how = {}, {}; r = card.read([full[card.pos]], "logits"); out[0] = r.clone(); i = 0                                            # i: the last token chosen
        while i < len(ans) - 2:
            g = card.guess if name == "as answered" else None; _, lg = m.verify([ans[i], ans[i] if g is None else g], n_valid=1 + (g is not None), logits=True); out[i + 1], how[i + 1] = lg[0].clone(), f"row 0, guess {g}"; k = 1
            if g == ans[i + 1]: out[i + 2], how[i + 2] = lg[1].clone(), "row 1"; k = 2
            m.commit(k); card.guess = m.draft(ans[i + 1: i + 1 + k]); i += k
        R[name] = out; R[name + " how"] = how
    a = ans[at]; print("TEXT", repr(tok.decode(ans[max(0, at - 25): at])), "->", repr(tok.decode([a])), flush=True)
    for name in ("reader", "as answered", "first row only"):
        o = R[name]; v, t = o[at].topk(5); print(f"AT {at} {name:15s} token {a}: {float(o[at][a]):.2f}, rank {int((o[at] > o[at][a]).sum()) + 1}; best {[(int(x), repr(tok.decode([int(x)])), round(float(y), 2)) for x, y in zip(t, v)]} {R.get(name + ' how', {}).get(at, '')}", flush=True)
    for name in ("as answered", "first row only"):
        d = []
        for i in sorted(R[name]):
            if i in R["reader"]: b = R["reader"][i].topk(20).indices; e = (R[name][i] - R["reader"][i])[b]; d.append((round(float((e - e.mean()).pow(2).mean().sqrt()), 2), i))
        print(f"FAR {name}: rms over places {sum(x * x for x, _ in d) / len(d):.3f} (squared), the farthest (rms, place) {sorted(d)[-8:]}; around {[x for x in d if abs(x[1] - at) < 4]}", flush=True)
finally: card.close()
print("done", flush=True)
