"""Reads one text and answers, round after round, with the server's Card (working ahead, drafts unless OFF=1); every round must give the same bits as the first. For faults that need many passes.
usage: soak.py CTX TOKENS MINUTES ANSWER FILE...   a hang ends it with an error after 30 s; the card then needs a reset (tt-smi -r 0)"""
import sys, os, time, torch
os.environ.setdefault("TT_METAL_OPERATION_TIMEOUT_SECONDS", "30"); os.environ.setdefault("TT_METAL_DISPATCH_TIMEOUT_COMMAND_TO_EXECUTE", os.path.join(os.path.dirname(os.path.abspath(__file__)), "on_hang.sh"))
import ttnn
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "port")); os.environ.setdefault("Q4_WEIGHTS", os.path.expanduser("~/llm-serve/ext/lottolabs/hf"))
from tt_qwen4.serve_n300 import Card
from tt_qwen4.tok import tokenizer
ctx, n, minutes, na = int(sys.argv[1]), int(sys.argv[2]), float(sys.argv[3]), int(sys.argv[4]); P = 23; torch.set_num_threads(16); torch.set_grad_enabled(False)
ids = tokenizer().encode("\n\n".join(open(f).read() for f in sys.argv[5:]))[:n]; assert len(ids) == n, len(ids)
card = Card(ctx, P, int(os.environ.get("TRACE_MB", 24)), not os.environ.get("OFF")); passes = tokens = bad = k = rounds = 0; first = None; t0 = t1 = time.time(); print("ready", card.memory, flush=True)
while time.time() - t0 < minutes * 60:
    card.reset(); ans = []
    try:
        card.announce(ids)
        while card.pos < n: c = ids[card.pos: card.pos + P]; r = card.read(c, "logits" if card.pos + len(c) == n else None); passes += 1
        card.announce([]); ans.append(int(r.argmax()))
        while len(ans) <= na: ans += card.answer(ans[-1], "id", lambda r: r, lambda v: True); rounds += 1
        tokens += len(ans) - 1; x = (r.clone(), ans, [ttnn.to_torch(q) for z in card.save_rec() for q in ttnn.get_device_tensors(z)])
    except BaseException as e:
        print(f"HANG or error in round {k + 1} at position {card.pos}, {len(ans)} answer tokens, after {passes} reader passes, {rounds} answer passes and {tokens} answer tokens: {str(e)[:200]!r}", flush=True); print("exit 9", flush=True); os._exit(9)
    k += 1
    if first is None: first = x
    elif not (torch.equal(x[0], first[0]) and x[1] == first[1] and all(torch.equal(p, q) for p, q in zip(x[2], first[2]))): bad += 1; print(f"FAIL round {k} differs from the first: logits {torch.equal(x[0], first[0])}, answer {x[1] == first[1]}, state {all(torch.equal(p, q) for p, q in zip(x[2], first[2]))}", flush=True)
    if time.time() - t1 > 60: t1 = time.time(); print(f"  {k} rounds, {passes} reader passes, {rounds} answer passes, {tokens} answer tokens, {bad} different", flush=True)
print(f"{'PASS' if not bad else 'FAIL'} {k} rounds: {passes} passes of {P} tokens, {rounds} answer passes, {tokens} answer tokens without a hang, {bad} rounds different from the first", flush=True)
card.close()
