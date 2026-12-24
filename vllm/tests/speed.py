"""Speed by kind of text as a client sees it, for any OpenAI-style server: time to the first text, then tokens a second from the stream. usage: speed.py URL [TOKENS] [greedy|usual|both]"""
import sys, json, time, urllib.request
url, n, how = sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 300, sys.argv[3] if len(sys.argv) > 3 else "both"
model = json.load(urllib.request.urlopen(url + "/v1/models", timeout=10))["data"][0]["id"]
KINDS = {"code": "Write a Python class for an LRU cache with get, put and a test for each method.", "maths": "Solve step by step: a tank fills in 6 hours through pipe A and 4 hours through pipe B, and a drain empties it in 12. How long with all three open?",
         "story": "Write a short story about a lighthouse keeper who finds a strange boat.", "explain": "Explain how vaccines work to a curious adult, in plain paragraphs.",
         "Korean": "한국의 사계절을 여행자에게 소개하는 글을 써 주세요.", "Korean chat": "요즘 잠이 잘 안 와요. 어떻게 하면 좋을까요?"}
def ask(q, **k):
    b = json.dumps({"model": model, "messages": [{"role": "user", "content": q}], "max_tokens": n, "stream": True, "stream_options": {"include_usage": True}, **k}).encode(); t0 = time.perf_counter(); first = last = None; text = ""; u = None
    for l in urllib.request.urlopen(urllib.request.Request(url + "/v1/chat/completions", b, {"Content-Type": "application/json"}), timeout=600):
        if not l.startswith(b"data: ") or l.strip() == b"data: [DONE]": continue
        d = json.loads(l[6:]); u = d.get("usage") or u; c = d["choices"][0]["delta"].get("content") if d.get("choices") else None
        if c: last = time.perf_counter(); first = first or last; text += c
    return first - t0, (u["completion_tokens"] - 1) / (last - first), u["completion_tokens"], last - first, text
tot = {}
for kind, q in KINDS.items():
    row = []
    for name, extra in (("usual", {"seed": 7}), ("greedy", {"temperature": 0})):
        if how not in ("both", name): continue
        f, r, c, s, _ = ask(q, **extra); row.append(f"{name} {r:5.1f} tokens/s, first text {f:.2f} s"); a = tot.setdefault(name, [0, 0.]); a[0] += c - 1; a[1] += s
    print(f"SPEED {kind:12s} " + " | ".join(row), flush=True)
print("SPEED all          " + ", ".join(f"{k} {a / b:.1f} tokens/s over {a} tokens" for k, (a, b) in tot.items()), flush=True)
