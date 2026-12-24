"""Answer speed by kind of text through a running server, at the usual sampling and greedy. usage: kinds.py URL [TOKENS]   (compare with a server started with DRAFTS=off)"""
import sys, json, urllib.request
url, n = sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 300
KINDS = {"code": "Write a Python class for an LRU cache with get, put and a test for each method.", "maths": "Solve step by step: a tank fills in 6 hours through pipe A and 4 hours through pipe B, and a drain empties it in 12. How long with all three open?",
         "story": "Write a short story about a lighthouse keeper who finds a strange boat.", "explain": "Explain how vaccines work to a curious adult, in plain paragraphs.",
         "Korean": "한국의 사계절을 여행자에게 소개하는 글을 써 주세요.", "Korean chat": "요즘 잠이 잘 안 와요. 어떻게 하면 좋을까요?"}
tot = {}
for kind, q in KINDS.items():
    row = []
    for name, extra in (("usual", {"seed": 7}), ("greedy", {"temperature": 0})):
        body = json.dumps({"model": "q4", "messages": [{"role": "user", "content": q}], "max_tokens": n, **extra}).encode()
        u = json.load(urllib.request.urlopen(urllib.request.Request(url + "/v1/chat/completions", body, {"Content-Type": "application/json"}), timeout=300))["usage"]
        row.append(u["tokens_per_second"]); a = tot.setdefault(name, [0, 0.]); a[0] += u["completion_tokens"]; a[1] += u["completion_tokens"] / u["tokens_per_second"]
    print(f"KIND {kind:12s} usual sampling {row[0]:5.1f} tokens/s, greedy {row[1]:5.1f}", flush=True)
print("KIND all          " + ", ".join(f"{k} {a / b:.1f} tokens/s over {a} tokens" for k, (a, b) in tot.items()), flush=True)
