"""Greedy answers of a server, to compare two servers. usage: same.py URL OUT.json   or   same.py --compare A.json B.json"""
import sys, json, urllib.request
Q = ["Explain why the sky is blue in five sentences.", "Write a Python function that merges two sorted lists.", "한국의 전통 음식 세 가지를 소개해 주세요.", "A train leaves at 9:40 and arrives at 13:05. How long is the trip? Show the steps.", "Write a poem about winter in eight lines.", "Translate to Korean: The meeting was moved to Friday because the room was not free.",
     "List the planets with one fact each.", "What is the difference between TCP and UDP?"]
if sys.argv[1] == "--compare":
    a, b = (json.load(open(f)) for f in sys.argv[2:4]); same = 0
    for q, x, y in zip(Q, a, b):
        i = next((i for i, (p, r) in enumerate(zip(x, y)) if p != r), min(len(x), len(y))); same += x == y
        if x != y: print(f"DIFF {q[:40]!r} at character {i} of {len(x)}: {x[max(0, i - 20): i + 25]!r} / {y[max(0, i - 20): i + 25]!r}")
    print(f"RESULT {same} of {len(Q)} greedy answers are identical"); sys.exit()
url = sys.argv[1]; M = json.load(urllib.request.urlopen(url + "/v1/models", timeout=10))["data"][0]["id"]
ask = lambda q: json.load(urllib.request.urlopen(urllib.request.Request(url + "/v1/chat/completions", json.dumps({"model": M, "messages": [{"role": "user", "content": q}], "max_tokens": 250, "temperature": 0}).encode(), {"Content-Type": "application/json"}), timeout=300))["choices"][0]["message"]["content"]
json.dump([ask(q) for q in Q], open(sys.argv[2], "w"), ensure_ascii=False); print("saved", sys.argv[2])
