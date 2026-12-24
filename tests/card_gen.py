"""Answers from the ported model (greedy, through the server's Card, with drafts unless OFF=1), saved for tests/check_ref.py. usage: card_gen.py CTX NEW OUT.json"""
import sys, os, time, json, torch, ttnn
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "port")); os.environ.setdefault("Q4_WEIGHTS", os.path.expanduser("~/llm-serve/ext/lottolabs/hf"))
from tt_qwen4.serve_n300 import Card
from tt_qwen4.tok import Chat, EOS
PROMPTS = ["Write a Python function that merges two sorted lists, then explain its running time.", "Explain to a new student why a legged robot needs a state estimator.",
           "A train leaves at 9:40 and arrives at 13:05 with a 25 minute stop. How long was it moving? Show the steps.", "Summarize the causes of the French Revolution in five bullet points."]
ctx, new, out = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3]; torch.set_num_threads(16); torch.set_grad_enabled(False); t0 = time.time()
A = torch.load(os.path.expanduser("~/llm-serve/q4/cache/acts_ref.pt"), weights_only=False); chat = Chat(); enc = lambda p: chat.ids([{"role": "user", "content": p}], effort="off")
print("PASS" if enc(A["prompt"]) == A["ids"][0].tolist() else "FAIL", "chat encoding equals the Hugging Face one", flush=True)
card = Card(ctx, 23, int(os.environ.get("TRACE_MB", 24)), not os.environ.get("OFF")); res = []; print(f"ready after {time.time() - t0:.0f} s, {card.memory}", flush=True)
try:
    for p in PROMPTS:
        ids = enc(p); card.reset(); t = time.perf_counter()
        while card.pos < len(ids): c = ids[card.pos: card.pos + 23]; r = card.read(c, "id" if card.pos + len(c) == len(ids) else None)
        t1 = time.perf_counter(); g = [r]; k = 0
        while len(g) < new and g[-1] not in EOS: g += card.answer(g[-1], "id", lambda r: r, lambda v: v not in EOS); k += 1
        dt = time.perf_counter() - t1; res.append(dict(prompt=p, ids=ids, new=g)); print(f"TIME prompt {len(ids)} tokens {(t1 - t) / len(ids) * 1e3:.1f} ms each; answer {len(g)} tokens in {k} passes, {(len(g) - 1) / dt:.2f} tokens/s\n  {chat.tok.decode(g)[:160]!r}", flush=True)
    json.dump(res, open(out, "w"))
finally: card.close()
print("done", flush=True)
