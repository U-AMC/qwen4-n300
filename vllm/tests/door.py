"""One question about one of long.py's documents on any server: is a wrong answer the model's or the server's? usage: door.py URL N SEED DOOR [DOOR ...]"""
import sys, os
src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "long.py")).read().split("A, na = text(")[0]; doors = [int(x) for x in sys.argv[4:]]; seed = int(sys.argv[3]); sys.argv = sys.argv[:3]; exec(src)
D, nd = text(N, seed); W = {x[1]: x for x in nd}
for d in doors: a, s, _ = ask(door(D, W[d]) if "door" in globals() else D + enc(f"\n\nWhat is the code of door number {d}? Answer with the number.") + tail, 40); print(f"DOOR {d} of text {seed}: want {W[d][2]}, got {a!r}, first token after {s:.1f} s", "ok" if W[d][2] in a else "WRONG", flush=True)
