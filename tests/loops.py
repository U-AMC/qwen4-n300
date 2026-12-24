"""Longest run of one repeated piece in each answer of mixed.py. usage: loops.py FILE.json..."""
import sys, re, json
for f in sys.argv[1:]:
    o = []
    for r in json.load(open(f)):
        for m in re.finditer(r"([^\s\-=*_#|.─]{1,8}?)\1{5,}", r["text"]): o.append((r["q"][:8], r["seed"], m.group(1), len(m.group(0)) // len(m.group(1))))
    print(f"LOOPS {f.split('/')[-1]}: {len(o)} {o[:8]}", flush=True)
