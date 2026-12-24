"""Drafts on the card with the real weights, through the server's Card. usage: draft_card.py CTX DUMP.pt DRAFTS.pt|- NEW [Q,Q..]   (DUMP: tests/mtp_dump.py; DRAFTS: SAVE=... tests/mtp_accept.py, mode branch,none,w2080,b4)
1. forced: the dump's text again, one or two rows kept at random: the pass's first choice against the dump's, the card's drafts against the host's.
2. loop: greedy answers with drafts against the dump's greedy answers (made one token at a time); speed. env OFF=1: without drafts, as before; TRACE_MB"""
import sys, os, time, random, torch
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "port")); torch.set_grad_enabled(False); torch.set_num_threads(16); random.seed(5)
from tt_qwen4.serve_n300 import Card, EOS
ctx, data, new, t0, on = int(sys.argv[1]), torch.load(sys.argv[2], weights_only=False), int(sys.argv[4]), time.time(), not os.environ.get("OFF"); host = torch.load(sys.argv[3]) if sys.argv[3] != "-" else None
qs = [int(v) for v in sys.argv[5].split(",")] if len(sys.argv) > 5 else range(len(data))
card = Card(ctx, 23, int(os.environ.get("TRACE_MB", 60)), on); print(f"ready after {time.time() - t0:.0f} s, {card.memory}", flush=True); m = card.m
def prompt(ids, want):
    card.reset()
    while card.pos < len(ids): c = ids[card.pos: card.pos + 23]; r = card.read(c, want if card.pos + len(c) == len(ids) else None)
    return r
try:
    tot = [0, 0, 0, 0]
    for q in qs if host else ():
        d = data[q]; ids, s, first = d["ids"], d["start"], d["I"][:, 0].tolist(); prompt(ids[:s], "id"); same = cnt = dsame = right = dc = 0
        while card.pos + 3 < len(ids):
            p = card.pos; r = m.verify(ids[p: p + 2]); n = random.choice((1, 2)); m.commit(n); same += (r[0] == first[p]) + (r[1] == first[p + 1]); cnt += 2
            g = m.draft(ids[p + 1: p + 1 + n]); dc += 1; dsame += g == host[q][p + n - 1]; right += g == ids[p + n + 1]
        tot = [a + b for a, b in zip(tot, (same, cnt, dsame, dc))]
        print(f"FORCED {q}: first choice as in the dump {same}/{cnt}, draft as on the host {dsame}/{dc}, draft right {right / dc:.3f}", flush=True)
    if host: print(f"FORCED all: first choice {tot[0] / tot[1]:.4f}, drafts {tot[2] / tot[3]:.4f}", flush=True)
    T, D, N = 0, 0.0, 0
    for q in [q for q in qs if not data[q]["sampled"]]:
        d = data[q]; ids, s = d["ids"], d["start"]; x = prompt(ids[:s], "id"); out = [x]; passes = 0; t = time.perf_counter()
        while len(out) < new and out[-1] not in EOS: out += card.answer(out[-1], "id", lambda r: r, lambda v: v not in EOS); passes += 1
        dt = time.perf_counter() - t; ref = ids[s:]; k = next((i for i, (a, b) in enumerate(zip(out, ref)) if a != b), min(len(out), len(ref))); T, D, N = T + len(out) - 1, D + dt, N + passes
        gap = ""
        if k < min(len(out), len(ref)): v = d["V"][s + k - 1].float(); gap = f", there the dump's two best logits are {float(v[0] - v[1]):.3f} apart"
        print(f"LOOP {q}: {len(out) - 1} tokens, {passes} passes = {(len(out) - 1) / passes:.3f} a pass, {(len(out) - 1) / dt:.1f} tokens/s, {dt / passes * 1e3:.2f} ms a pass; the same as one at a time for {k} of {min(len(out), len(ref))}{gap}", flush=True)
    print(f"LOOP all: {T / N:.3f} a pass, {T / D:.1f} tokens/s, {D / N * 1e3:.2f} ms a pass", flush=True)
finally: card.close()
print("done", flush=True)
