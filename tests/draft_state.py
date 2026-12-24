"""Conversations with drafts on: going on, coming back after another conversation (all state parked in host memory), and rewinding must leave the card in exactly the same state: the logits of the
next prompt are compared bit for bit. Also a control that must differ. usage: draft_state.py CTX [ANSWER]   env TRACE_MB, REWIND=1: only the rewinding"""
import sys, os, time, torch
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "port")); os.environ.setdefault("Q4_WEIGHTS", os.path.expanduser("~/llm-serve/ext/lottolabs/hf")); torch.set_grad_enabled(False); torch.set_num_threads(16); t0 = time.time()
from tt_qwen4.serve_n300 import Card
from tt_qwen4.convs import Conversations
from tt_qwen4.tok import Chat, EOS
ctx, na = int(sys.argv[1]), int(sys.argv[2]) if len(sys.argv) > 2 else 61; chat = Chat(); enc = lambda *t: chat.ids([{"role": "user" if i % 2 == 0 else "assistant", "content": x} for i, x in enumerate(t)], effort="off"); bad = 0
card = Card(ctx, 23, int(os.environ.get("TRACE_MB", 24)), True); print(f"[{time.time() - t0:.0f}s] ready {card.memory}", flush=True)
def ck(ok, s): global bad; bad += not ok; print("PASS" if ok else "FAIL", s, flush=True)
def ask(cv, ids, n):                                              # -> cached tokens, logits after the prompt, the answer, how many guesses were taken
    c = cv.begin(ids); r = cv.read(ids, "logits"); a = [int(r.argmax())]; k = two = 0
    while len(a) < n and a[-1] not in EOS: x = card.answer(a[-1], "id", lambda r: r, lambda v: v not in EOS); a += x; k += 1; two += len(x) == 2
    return c, r.clone(), a, f"{two} of {k} passes gave two"
long = "The harbour office keeps a record of every ship. " + " ".join(f"On day {i} the {w} arrived with {3 * i + 7} crates." for i, w in enumerate(["Aurora", "Beagle", "Calypso", "Dauntless", "Endeavour", "Fram", "Gjoa", "Halcyon"] * 6)) + " "
A, B = enc(long + "Write a short summary, then list five ships with their crates."), enc(long[::-1][:900] + " Is this text readable? Explain in a few sentences.")
try:
    def run(between, first):
        card.reset(); cv = Conversations(card); c, r, a, h = ask(cv, A, first); at = len(card.tokens); n = card.m._slot["n"]; F = A + a + enc("Which ship came last, and what did it bring?")
        if between: ask(cv, B, 40)
        c2, r2, a2, h2 = ask(cv, F, 30); return dict(r=r, a=a, at=at, left=n, c2=c2, r2=r2, a2=a2, how=h, stats=dict(cv.stats), cv=cv)
    for first in () if os.environ.get("REWIND") else (na, na + 1, na + 2):                            # so that answers end after a kept and after a refused guess
        x, y = run(False, first), run(True, first); ck(torch.equal(x["r"], y["r"]) and x["a"] == y["a"], f"answer of {len(x['a'])} tokens, twice: the same ({x['how']}; the last pass kept {x['left']})")
        ck(x["c2"] == y["c2"] == x["at"] and y["stats"]["switched"] == 1 and torch.equal(x["r2"], y["r2"]), f"follow-up from token {y['c2']} of {x['at']}: gone on, and back after another conversation: the same logits; answers agree for {next((i for i, (p, q) in enumerate(zip(x['a2'], y['a2'])) if p != q), min(len(x['a2']), len(y['a2'])))} of {len(x['a2'])}")
    pad = next(k for k in range(60) if 16 <= (len(enc(long + "very " * k + "short summary, please.")) - 13) % 23)          # so that the changed words are in the prompt's last pass, which has a saved point before it
    for name, D, G, low in (("last words", enc(long + "very " * pad + "short summary, please."), enc(long + "very " * pad + "short summary, now!"), 200), ("question", A, enc(long + "Write a short summary, then name the heaviest load."), 13)):
        z = []
        for first in (5, na, na + 1): card.reset(); cv = Conversations(card); ask(cv, D, first); left = card.m._slot["n"]; c, r, a, h = ask(cv, G, 20); z.append((c, r, a, left)); st = dict(cv.stats)
        ck(z[0][0] >= low and all(c == z[0][0] for c, *_ in z), f"{name} changed after answers of 5, {na}, {na + 1} tokens (last pass kept {[x[3] for x in z]}): goes back to token {[x[0] for x in z]} of {len(G)}, {st}")
        ck(all(torch.equal(x[1], z[0][1]) for x in z), f"{name} changed: the same logits every time")
    card.reset(); cv = Conversations(card); ask(cv, A, na); keep = card.save_rec(); t = list(card.tokens); ask(cv, B, 40); card.load_rec(keep); card.seek(t); F = A + run(False, na)["a"]
    ask(cv, B, 40); card.load_rec(keep); card.seek(t); q = F[len(t):] + enc("Which ship came last?"); r = None
    while q: r = card.read(q[:23], "logits"); q = q[23:]
    card.reset(); cv = Conversations(card); ask(cv, A, na); q = F[len(t):] + enc("Which ship came last?"); r3 = None
    while q: r3 = card.read(q[:23], "logits"); q = q[23:]
    ck(not torch.equal(r, r3), "control: with the attention caches of the other text the logits differ")
finally: card.close()
print("RESULT", "all passed" if not bad else f"{bad} failed", f"[{time.time() - t0:.0f}s]", flush=True)
