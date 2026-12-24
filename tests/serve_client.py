"""Checks a running server over HTTP. usage: serve_client.py URL PART...   parts: basic follow think switch leave tools long
(the end of the context: needles.py URL MAX end)"""
import sys, json, time, threading, urllib.request, urllib.error, http.client, random
url, parts = sys.argv[1], sys.argv[2:]; bad = 0
def ck(ok, s):
    global bad; bad += not ok; print("PASS" if ok else "FAIL", s, flush=True)
def post(path, body, t=900):
    try: return 200, json.load(urllib.request.urlopen(urllib.request.Request(url + path, json.dumps(body).encode(), {"Content-Type": "application/json"}), timeout=t))
    except urllib.error.HTTPError as e: return e.code, json.load(e)
def health(): return json.load(urllib.request.urlopen(url + "/health", timeout=10))
def chat(msgs, n=60, **k):
    t = time.time(); c, r = post("/v1/chat/completions", {"messages": msgs, "max_tokens": n, "temperature": 0, **k}); assert c == 200, r
    m, us = r["choices"][0]["message"], r["usage"]; print(f"   {us['prompt_tokens']} prompt ({us['prompt_tokens_details']['cached_tokens']} kept) {us['prefill_seconds']} s, {us['completion_tokens']} new, {us['tokens_per_second']}/s, total {time.time() - t:.1f} s: {(m.get('content') or '')[:110]!r}", flush=True); return m, us, r
def log(R, n, note): L = [f"Entry {i}: {R.choice(['Mina', 'Oskar', 'Teo'])} moved {R.choice(['a wrench', 'two batteries', 'a camera'])} to the {R.choice(['archive', 'workshop', 'roof lab'])} at {R.randint(7, 18)}:{R.randint(10, 59)}." for i in range(n)]; L.insert(n // 4, note); return "\n".join(L)
U = lambda s: {"role": "user", "content": s}; A = lambda s: {"role": "assistant", "content": s}
if "basic" in parts:
    m, us, r = chat([U("What is the capital of France? One word.")]); ck("Paris" in m["content"] and r["choices"][0]["finish_reason"] == "stop", "answers and stops")
    raw = urllib.request.urlopen(urllib.request.Request(url + "/v1/chat/completions", json.dumps({"messages": [U("Count from 1 to 5, digits only.")], "stream": True, "max_tokens": 40, "temperature": 0}).encode()), timeout=300).read().decode()
    ev = [json.loads(l[6:]) for l in raw.splitlines() if l.startswith("data: {")]; s = "".join(e["choices"][0]["delta"].get("content") or "" for e in ev); ck(all(d in s for d in "12345") and raw.rstrip().endswith("[DONE]"), f"streaming {s!r}")
    m, us, r = chat([U("Count from 1 to 9, separated by commas.")], stop=["5"]); ck(m["content"].rstrip(" ,").endswith("4"), "stop string")
    a, b = (chat([U("Invent a name for a robot dog. Only the name.")], n=12, temperature=1.0, seed=7)[0]["content"] for _ in range(2)); print("   sampled with one seed:", a, "|", b)
    c, r = post("/v1/messages", {"model": "x", "max_tokens": 30, "messages": [U("Say hello in Korean.")]}); ck(c == 200 and r["content"][0]["text"] and r["type"] == "message", f"Anthropic style: {r['content'][0]['text'][:60]!r}")
    c, r = post("/v1/chat/completions", {"messages": [U("word " * (health()["context"] + 600))]}); ck(c == 400 and "too long" in r["error"]["message"], f"too long a prompt: {c} {r['error']['message']}")
    c, r = post("/v1/chat/completions", {"messages": "x"}); ck(c == 400 and "error" in r, f"bad request: {c}")
if "follow" in parts:
    h = [U("My robot is called Pebble and it has six legs. Say OK.")]
    for q, want in (("What is my robot called?", "Pebble"), ("How many legs does it have?", "six"), ("Repeat both facts in one sentence.", "Pebble")):
        m, us, _ = chat(h); h += [A(m["content"]), U(q)]; m, us, _ = chat(h); ck(want.lower() in m["content"].lower() or (want == "six" and "6" in m["content"]), f"remembers {want}"); ck(us["prompt_tokens"] - us["prompt_tokens_details"]["cached_tokens"] <= 26, "reads only the new part"); h += [A(m["content"]), U("Good. Say OK.")]
if "think" in parts:
    m, us, _ = chat([U("Is 91 prime? Answer yes or no with the factors.")], n=1500, reasoning_effort="low"); ck(bool(m.get("reasoning_content")) and "13" in m["content"], f"reasoning: {(m.get('reasoning_content') or '')[:70]!r}")
    m2, us, _ = chat([U("Is 91 prime? Answer yes or no with the factors."), A(m["content"]), U("And 97?")], n=1500, reasoning_effort="low"); ck("prime" in m2["content"].lower() or "yes" in m2["content"].lower(), "follow-up after reasoning")
if "switch" in parts:
    R = random.Random(3); d = {k: [U(log(R, 45, f"Entry note: the password of the archive is {k}.") + "\n\nWhat is the password of the archive? One word.")] for k in ("zebra", "tundra")}; one = {}   # not a list of random words: the original model does not answer that either
    for k in d: m, us, _ = chat(d[k], 10); one[k] = m["content"]; ck(k in m["content"].lower(), f"document {k}")
    for k in d: m, us, _ = chat(d[k] + [A(one[k]), U("Say the password again, one word.")], 10); ck(k in m["content"].lower() and us["prompt_tokens_details"]["cached_tokens"] > 800, f"back to {k} without rereading")
    out = [None] * 3
    def go(i): out[i] = chat([U(f"What is {i} + 10? Only the number.")], 8)[0]["content"]
    th = [threading.Thread(target=go, args=(i,)) for i in range(3)]; [t.start() for t in th]; [t.join() for t in th]; ck(all(str(i + 10) in (out[i] or "") for i in range(3)), f"three clients at once: {out}")
if "leave" in parts:
    for stream in (True, False):
        s0 = health()["served"]; c = http.client.HTTPConnection(url.split("//")[1], timeout=60); c.request("POST", "/v1/chat/completions", json.dumps({"messages": [U("Write a very long story.")], "stream": stream, "max_tokens": 3000}), {"Content-Type": "application/json"})
        time.sleep(4); c.sock.close(); c.close(); t = time.time()
        while health()["served"] == s0 and time.time() - t < 30: time.sleep(.2)
        ck(time.time() - t < 6, f"a client that leaves (stream {stream}) frees the card after {time.time() - t:.1f} s")
if "tools" in parts:
    tl = [{"type": "function", "function": {"name": "get_weather", "description": "Current weather of a city", "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}}]
    m, us, r = chat([U("What is the weather in Seoul right now?")], 200, tools=tl); tc = m.get("tool_calls") or []; ck(bool(tc) and "seoul" in tc[0]["function"]["arguments"].lower(), f"tool call {tc and tc[0]['function']}")
    if tc: m, us, _ = chat([U("What is the weather in Seoul right now?"), m, {"role": "tool", "tool_call_id": tc[0]["id"], "content": "{\"temp_c\": -3, \"sky\": \"snow\"}"}], 80, tools=tl); ck("snow" in m["content"].lower() or "3" in m["content"], "uses the tool result")
if "long" in parts:
    R = random.Random(5); h = [U(log(R, 480, "Entry note: the greenhouse code is 7194, set by Ingrid.") + "\n\nWhat is the greenhouse code? One sentence.")]; m, us, _ = chat(h); ck("7194" in m["content"], f"{us['prompt_tokens']}-token document")
    m, us, _ = chat(h + [A(m["content"]), U("Who set it?")]); ck("Ingrid" in m["content"] and us["prefill_seconds"] < 1, f"follow-up starts after {us['prefill_seconds']} s")
print("RESULT", "all passed" if not bad else f"{bad} failed", flush=True); sys.exit(bad > 0)
