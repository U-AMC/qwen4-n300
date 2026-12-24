"""How far the logits of an answer pass are from the prompt reader's on the same text (tests/mtp_dump.py), and where the time of a round goes.
usage: pair_logits.py CTX DUMP.pt 1|2 KEEP Q,Q..     KEEP: rows kept of a two-row pass: 1, 2 or r (random)     env TRACE_MB"""
import sys, os, time, random, torch, ttnn
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "port")); torch.set_grad_enabled(False); torch.set_num_threads(16); random.seed(5)
from tt_qwen4.serve_n300 import Card
ctx, data, T, keep = int(sys.argv[1]), torch.load(sys.argv[2], weights_only=False), int(sys.argv[3]), sys.argv[4]; card = Card(ctx, 23, int(os.environ.get("TRACE_MB", 60)), T == 2); m = card.m; print("ready", flush=True)
try:
    for q in map(int, sys.argv[5].split(",")):
        d = data[q]; ids, s = d["ids"], d["start"]; card.reset(); dif, flips = [], []
        while card.pos < s: card.read(ids[card.pos: min(s, card.pos + 23)], None)
        while card.pos + 3 < len(ids):
            p = card.pos; _, lg = m.verify(ids[p: p + T], logits=True); n = T if keep == "2" else 1 if keep == "1" or T == 1 else random.choice((1, 2)); m.commit(n)
            for r in range(n):
                v, i = d["V"][p + r].float(), d["I"][p + r].long(); e = lg[r][i] - v; dif.append(e - e.mean())
                if int(lg[r].argmax()) != int(i[0]): flips.append((p + r - s, round(float(v[0] - v[1]), 2)))
        D = torch.stack(dif); e = D[:, :5].abs().amax(-1)
        print(f"LOGITS rows {T} keep {keep} text {q}: {len(D)} positions, rms difference of the 20 best logits {float(D.pow(2).mean().sqrt()):.3f}, first half {float(D[:len(D) // 2].pow(2).mean().sqrt()):.3f}, second {float(D[len(D) // 2:].pow(2).mean().sqrt()):.3f}; "
              f"worst of the 5 best: median {float(e.median()):.3f}, 95% {float(e.quantile(.95)):.3f}, most {float(e.max()):.2f}; other first choice (place, gap) {flips}", flush=True)
    a = [[], [], []]
    if T == 2:
        for _ in range(40):
            t = time.perf_counter(); r = m.verify(ids[-2:]); ttnn.synchronize_device(card.dev); u = time.perf_counter(); m.commit(2); ttnn.synchronize_device(card.dev); v = time.perf_counter(); m.draft([ids[-1], r[1]]); ttnn.synchronize_device(card.dev); w = time.perf_counter()
            for l, x in zip(a, (u - t, v - u, w - v)): l.append(x * 1e3)
        def tr(name):
            ts = []
            for _ in range(15): t = time.perf_counter(); ttnn.execute_trace(card.dev, m.traces[name][0], cq_id=0, blocking=True); ts.append((time.perf_counter() - t) * 1e3)
            return sorted(ts)[7]
        md = lambda l: sorted(l)[len(l) // 2]
        print(f"TIME ms: pass with inputs and ids {md(a[0]):.2f}, commit {md(a[1]):.2f}, draft with inputs {md(a[2]):.2f} | on the card alone: " + ", ".join(f"{k} {tr(k):.2f}" for k in ("pass", "pass_q", "draft1", "draft2", "settle1", "settle2")), flush=True)
finally: card.close()
print("done", flush=True)
