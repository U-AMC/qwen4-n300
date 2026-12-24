"""Host side of the answer loop under cProfile. usage: host_prof.py CTX DUMP.pt"""
import sys, os, time, cProfile, pstats, torch
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "port")); torch.set_grad_enabled(False)
if os.environ.get("THREADS"): torch.set_num_threads(int(os.environ["THREADS"]))
from tt_qwen4.serve_n300 import Card
ctx, data = int(sys.argv[1]), torch.load(sys.argv[2], weights_only=False); card = Card(ctx, 23, int(os.environ.get("TRACE_MB", 60)), True); print("ready", torch.get_num_threads(), flush=True)
def loop(k):
    x = card.tokens[-1]; t = time.perf_counter(); n = 0
    for _ in range(k): o = card.answer(x, "id", lambda r: r, lambda v: True); x = o[-1]; n += len(o)
    t = time.perf_counter() - t; return f"{t / k * 1e3:.2f} ms a round, {n / t:.1f} tokens/s"
try:
    q = data[0]; ids, s = q["ids"], q["start"]
    while card.pos < s: card.read(ids[card.pos: min(s, card.pos + 23)], None)
    print("LOOP", loop(60)); 
    for th in (1, 4, 16): torch.set_num_threads(th); print(f"LOOP {th} torch threads:", loop(60), flush=True)
    p = cProfile.Profile(); p.enable(); r = loop(60); p.disable(); print("LOOP profiled", r); pstats.Stats(p).sort_stats("tottime").print_stats(22)
finally: card.close()
