"""Long texts through the vLLM server: reads a document of N tokens (codes hidden in it), then asks again, leaves in the middle of a new part, switches between two conversations. usage: long.py URL N [end]   (end: also an answer up to the last token of the context)"""
import sys, os, json, random, time, http.client, socket, urllib.request, urllib.error
sys.path.insert(0, os.environ.get("Q4_PORT") or os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "port")); os.environ.setdefault("Q4_WEIGHTS", os.path.expanduser("~/llm-serve/ext/lottolabs/hf"))
from tt_qwen4.tok import Chat
url, N = sys.argv[1], int(sys.argv[2]); chat = Chat(); enc = chat.tok.encode; R = random.Random(N); bad = 0
info = json.load(urllib.request.urlopen(url + "/v1/models", timeout=10))["data"][0]; M, ctx = info["id"], info.get("max_model_len", 245760)
def ck(name, ok, x=""): global bad; bad += not ok; print("PASS" if ok else "FAIL", name, "|", str(x)[:200].replace("\n", " "), flush=True)
one = chat.ids([{"role": "user", "content": "@@"}], effort="off"); at = next(k for k in range(len(one)) if "@@" in chat.tok.decode(one[k:k + 1])); head, tail = one[:at], one[at + 1:]
def text(n, seed):
    r, out, notes, i = random.Random(seed), list(head), [], 0
    while len(out) < n:
        s = ""
        for _ in range(40): i += 1; s += f"Entry {i}: {r.choice(['Mina', 'Oskar', 'Teo', 'Clara'])} moved {r.choice(['a wrench', 'a camera', 'three clamps'])} to the {r.choice(['archive', 'workshop', 'roof lab'])} at {r.randint(7, 18)}:{r.randint(10, 59)}.\n"
        c = str(r.randint(100000, 999999)); notes.append((len(out), i, c)); out += enc(s + f"Entry note: the code of door number {i} is {c}.\n")
    return out[:n], [x for x in notes if x[0] + 1500 < n]
def ask(ids, n=40, leave=None):
    """-> text, seconds to the first token, usage. leave: go away after so many seconds"""
    h = http.client.HTTPConnection(url.split("//")[1], timeout=leave or 3000); t = time.perf_counter(); out, first, u = "", None, None
    h.request("POST", "/v1/completions", json.dumps({"model": M, "prompt": ids, "max_tokens": n, "temperature": 0, "stream": True, "stream_options": {"include_usage": True}}), {"Content-Type": "application/json"})
    try:
        r = h.getresponse()
        if r.status != 200: return r.read().decode()[:300], None, None
        for l in r:
            if not l.startswith(b"data: {"): continue
            d = json.loads(l[6:]); u = d.get("usage") or u
            if d.get("choices"): first = first or time.perf_counter() - t; out += d["choices"][0]["text"]
    except (socket.timeout, TimeoutError): h.close(); return "left", None, None
    return out, first, u
def door(doc, note): return doc + enc(f"\n\nWhat is the code of door number {note[1]}? Answer with the number.") + tail
A, na = text(N, 1); a, s, u = ask(door(A, na[len(na) // 2])); before = a; ck(f"reads {len(A)} tokens, finds the middle code", na[len(na) // 2][2] in a, f"{a!r}, first token after {s:.1f} s = {s / len(A) * 1e3:.2f} ms a token")
for k in (0, len(na) // 3, -1): a, s, u = ask(door(A, na[k])); ck(f"same document, code at {na[k][0]}", na[k][2] in a and s < 3 + len(A) * 2e-4, f"{a!r}, first token after {s:.2f} s")
B, nb = text(min(N, 12000), 2); a, _, _ = ask(door(B, nb[0]), leave=6); t = time.perf_counter(); q = one[:at] + enc("What is 2 + 3? Only the number.") + tail; a2, s, _ = ask(q, 4); ck("leaving in the middle of reading frees the card", a == "left" and "5" in a2 and time.perf_counter() - t < 12, f"{a!r}, next answer {a2!r} after {time.perf_counter() - t:.1f} s")
a, s, _ = ask(door(B, nb[0])); ck("the left document goes on", nb[0][2] in a, f"{a!r}, first token after {s:.1f} s for {len(B)} tokens")
a, s, _ = ask(door(A, na[len(na) // 2])); ck("back to the first document: the same answer as before", a == before and s < 3 + len(A) * 2e-4, f"{a!r}, first token after {s:.2f} s")
a, s, u = ask(one[:at] + [9] * (ctx + 5), 4); ck("a text longer than the context is refused", s is None and "context" in a.lower(), a)
if sys.argv[3:] == ["end"]:
    q = enc("\n\nCount from 1 to 500, separated by spaces. Only the numbers.") + tail; full = A[:ctx - 60 - len(q)] + q; a, s, u = ask(full, ctx - len(full)); ck("writes up to the last token of the context", u and u["total_tokens"] == ctx, f"{u} {a[-60:]!r}")
    a, s, u = ask(door(A[:ctx - 200], na[3])); ck("and goes on from an earlier point", na[3][2] in a, f"{a!r} after {s:.1f} s")
print("RESULT", "all passed" if not bad else f"{bad} failed", flush=True)
