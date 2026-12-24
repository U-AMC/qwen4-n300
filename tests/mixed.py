"""Foreign scraps inside Korean words (like "아름iabilityda요") in sampled answers, a sign of tokens that should not have been picked. usage: mixed.py URL OUT.json [SEEDS] [TEMPERATURE]"""
import sys, re, json, urllib.request
url, out, seeds = sys.argv[1], sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 5; extra = {"temperature": float(sys.argv[4])} if len(sys.argv) > 4 else {}
Q = ["봄에 가기 좋은 한국 여행지 세 곳을 짧게 추천해 주세요.", "한국의 사계절을 여행자에게 소개하는 글을 써 주세요.", "요즘 잠이 잘 안 와요. 어떻게 하면 좋을까요?", "김치찌개 만드는 법을 알려 주세요."]
BAD = re.compile(r"[가-힣][A-Za-zÀ-ɏ]{3,}|[A-Za-zÀ-ɏ]{4,}[가-힣]|[\u0400-\u04ff\u3040-\u30ff\u0e00-\u0e7f\u0600-\u06ff]+|[가-힣][\u4e00-\u9fff]|[\u4e00-\u9fff][가-힣]"); res = []; n = hits = 0
for q in Q:
    for s in range(seeds):
        r = json.load(urllib.request.urlopen(urllib.request.Request(url + "/v1/chat/completions", json.dumps({"model": "q4", "messages": [{"role": "user", "content": q}], "max_tokens": 200, "seed": s, **extra}).encode(), {"Content-Type": "application/json"}), timeout=300))
        t = r["choices"][0]["message"]["content"]; b = [t[max(0, m.start() - 6): m.end() + 6].replace("\n", " ") for m in BAD.finditer(t)]; n += r["usage"]["completion_tokens"]; hits += len(b); res.append(dict(q=q, seed=s, text=t, bad=b))
json.dump(res, open(out, "w"), ensure_ascii=False); print(f"MIXED {hits} scraps in {n} tokens, {sum(bool(r['bad']) for r in res)} of {len(res)} answers; e.g. {[b for r in res for b in r['bad']][:14]}", flush=True)
