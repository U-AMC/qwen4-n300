"""Long context: reads a long document with the wide prompt reader, then answers a question about one line in it.
usage: card_long.py CTX DOC_TOKENS ROWS   env TRACE_MB (300)"""
import sys, os, time, torch, ttnn
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "port")); os.environ.setdefault("Q4_WEIGHTS", os.path.expanduser("~/llm-serve/ext/lottolabs/hf"))
from tt_qwen4.fast import Qwen4Fast
from tt_qwen4.mesh import open_n300
from tt_qwen4.source_n300 import ServerSource
from tt_qwen4.tok import Chat, EOS
ctx, want, P = map(int, sys.argv[1:4]); torch.set_num_threads(16); torch.set_grad_enabled(False); t0 = time.time(); chat = Chat()
def log(*a): print(f"[{time.time() - t0:6.1f}s]", *a, flush=True)
import random; random.seed(1); rooms, items, people = ["north hall", "workshop", "east stairs", "archive", "boiler room", "roof lab"], ["a torque wrench", "two spare batteries", "a box of cables", "the blue notebook", "a thermal camera", "three clamps"], ["Mina", "Oskar", "Priya", "Teo", "Ana", "Jun"]
def doc(n): L = [f"Entry {i}: {random.choice(people)} moved {random.choice(items)} to the {random.choice(rooms)} at {random.randint(7, 18)}:{random.randint(10, 59)}." for i in range(1, n + 1)]; L.insert(int(n * .3), "Entry note: the access code for the greenhouse door is 7194, set by Ingrid."); return "\n".join(L)
q = lambda n: chat.ids([{"role": "user", "content": "Here is a building log.\n\n" + doc(n) + "\n\nWhat is the access code for the greenhouse door, and who set it? Answer in one sentence."}], effort="off")
per = len(q(200)) / 200; ids = q(int(want / per)); log(f"prompt {len(ids)} tokens")
short = q(12)
dev = open_n300(2, trace_region_size=int(os.environ.get("TRACE_MB", 300)) << 20)
def gb(): v = ttnn.get_memory_view(dev, ttnn.BufferType.DRAM); return f"DRAM a chip {v.total_bytes_allocated_per_bank * v.num_banks / 1e9:.2f} of {v.total_bytes_per_bank * v.num_banks / 1e9:.2f} GB"
def read(mm, ids):
    m.reset(); mm.__dict__.update({k: m.__dict__[k] for k in ("pos", "tokens", "ple_state")}); i = 0; am = lg = None
    while i < len(ids):
        c = ids[i: i + mm.T]; nv = len(c); lastc = i + nv == len(ids); r = mm.verify(c + [c[-1]] * (mm.T - nv), n_valid=nv, logits=lastc); mm.commit(nv); i += nv
        if lastc: lg = r[1][nv - 1]
    ttnn.synchronize_device(dev); m.__dict__.update({k: mm.__dict__[k] for k in ("pos", "tokens", "ple_state")}); return lg
def answer(lg, n=60):
    am, g = int(lg.argmax()), []; t = time.perf_counter()
    while len(g) < n:
        g.append(am)
        if am in EOS: break
        am = m.verify([am])[0]; m.commit(1)
    return chat.tok.decode(g), len(g) / (time.perf_counter() - t)
try:
    m = Qwen4Fast(dev, ServerSource(), T=1, max_ctx=ctx, verbose=False); log("loaded", gb()); sib = m.sibling(P); log(f"{P}-row prompt reader", gb())
    m.warm(); sib.warm(); log("compiled", gb()); m.capture(warm=False); sib.capture(warm=False); v = ttnn.get_memory_view(dev, ttnn.BufferType.TRACE); log(f"traces {v.total_bytes_allocated_per_bank * v.num_banks / 1e6:.0f} MB of {v.total_bytes_per_bank * v.num_banks / 1e6:.0f}", gb())
    a = read(m, short); b = read(sib, short); print(f"{'PASS' if int(a.argmax()) == int(b.argmax()) else 'FAIL'} short prompt ({len(short)} tokens) one row at a time vs {P} rows: same next token, logits pcc {float(torch.corrcoef(torch.stack([a, b]))[0, 1]):.5f}", flush=True); print("  short answer:", repr(answer(b)[0]), flush=True)
    t = time.perf_counter(); lg = read(sib, ids); dt = time.perf_counter() - t; print(f"TIME prompt {len(ids)} tokens in {dt:.1f} s = {dt / len(ids) * 1e3:.1f} ms a token", flush=True)
    s, r = answer(lg); print(f"{'PASS' if '7194' in s and 'Ingrid' in s else 'FAIL'} long answer: {s!r}\nTIME decode at {len(ids)} tokens of context: {r:.2f} tokens/s", flush=True)
finally:
    ttnn.close_mesh_device(dev); ttnn.set_fabric_config(ttnn.FabricConfig.DISABLED)
print("done", flush=True)
