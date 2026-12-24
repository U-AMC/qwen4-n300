"""What a client can ask of the vLLM server: chat, stream, Korean, reasoning, tools, JSON by schema, penalties, stop, seeds, n = 2, two at once, abort, Anthropic style, metrics. usage: features.py URL"""
import sys, json, time, re, threading, urllib.request, urllib.error
url = sys.argv[1]; bad = 0; M = json.load(urllib.request.urlopen(url + "/v1/models", timeout=10))["data"][0]["id"]
def post(path, **k):
    try: return json.load(urllib.request.urlopen(urllib.request.Request(url + path, json.dumps({"model": M, **k}).encode(), {"Content-Type": "application/json"}), timeout=300))
    except urllib.error.HTTPError as e: return {"error": e.code, "text": e.read().decode()[:300]}
def ck(name, ok, x=""): global bad; bad += not ok; print("PASS" if ok else "FAIL", name, "|", str(x)[:230].replace("\n", " "), flush=True)
def chat(q, **k): return post("/v1/chat/completions", messages=q if isinstance(q, list) else [{"role": "user", "content": q}], **{"max_tokens": 200, "temperature": 0, **k})
msg = lambda r: r["choices"][0]["message"] if "choices" in r else {"content": None, "error": r}
r = chat("What is the capital of France? One word."); ck("chat", "Paris" in (msg(r)["content"] or "") and r["choices"][0]["finish_reason"] == "stop", msg(r))
r = chat("한국의 수도는? 한 단어로.", temperature=1.0); ck("Korean, usual sampling", "서울" in (msg(r)["content"] or ""), msg(r)["content"])
r = chat("What is 17 * 23?", max_tokens=1500, chat_template_kwargs={"enable_thinking": True, "reasoning_effort": "low"}); m = msg(r); ck("reasoning by chat_template_kwargs", "391" in (m["content"] or "") and bool(m.get("reasoning") or m.get("reasoning_content")), m)
r = chat("What is 17 * 24?", max_tokens=1500, reasoning_effort="low"); m = msg(r); ck("reasoning by reasoning_effort", "408" in (m["content"] or "") and bool(m.get("reasoning") or m.get("reasoning_content")), m)
T = [{"type": "function", "function": {"name": "get_weather", "description": "Current weather of a city", "parameters": {"type": "object", "properties": {"city": {"type": "string"}, "days": {"type": "integer"}}, "required": ["city"]}}}]
r = chat("What is the weather in Seoul for the next 3 days?", tools=T); m = msg(r); c = (m.get("tool_calls") or [{}])[0]; a = json.loads(c.get("function", {}).get("arguments", "{}")); ck("tool call", "Seoul" in str(a.get("city")) and a.get("days") == 3 and r["choices"][0]["finish_reason"] == "tool_calls", c or m)
if c: r = chat([{"role": "user", "content": "What is the weather in Seoul for the next 3 days?"}, {"role": "assistant", "content": None, "tool_calls": [c]}, {"role": "tool", "tool_call_id": c["id"], "content": "Sunny, 21 degrees"}], tools=T); ck("answer after the tool result", "21" in (msg(r)["content"] or ""), msg(r)["content"])
S = {"type": "object", "properties": {"name": {"type": "string"}, "age": {"type": "integer"}, "tags": {"type": "array", "items": {"type": "string"}, "maxItems": 3}}, "required": ["name", "age", "tags"], "additionalProperties": False}
r = chat("Invent a person.", temperature=1.0, response_format={"type": "json_schema", "json_schema": {"name": "p", "schema": S}})
try: j = json.loads(msg(r)["content"]); ck("JSON by schema", set(j) == set(S["required"]) and isinstance(j["age"], int), j)
except Exception as e: ck("JSON by schema", False, msg(r))
r = chat("List ten animals.", presence_penalty=0.5, temperature=0.8); ck("penalty", bool(msg(r)["content"]), msg(r)["content"] or r)
r = chat("Count from 1 to 20 separated by spaces.", stop=["7"]); ck("stop string", "6" in (msg(r)["content"] or "") and "7" not in msg(r)["content"], msg(r)["content"])
q = "Write two sentences about rain."; x, y, z = (msg(chat(q, temperature=1.0, seed=s))["content"] for s in (5, 5, 6)); ck("seed", x == y != z, [x, y, z])
r = chat("Say a random word.", n=2, temperature=1.0, max_tokens=10); ck("n = 2", len(r.get("choices", [])) == 2, r)
res = {}; th = [threading.Thread(target=lambda i=i: res.__setitem__(i, msg(chat(f"What is {i} + {i}? Only the number.", max_tokens=8))["content"])) for i in range(1, 6)]; [t.start() for t in th]; [t.join() for t in th]; ck("five at once wait their turn", all(str(2 * i) in (res[i] or "") for i in res) and len(res) == 5, res)
import http.client, socket; h = http.client.HTTPConnection(url.split("//")[1], timeout=60); h.request("POST", "/v1/chat/completions", json.dumps({"model": M, "messages": [{"role": "user", "content": "Write a very long story."}], "max_tokens": 4000, "stream": True}), {"Content-Type": "application/json"}); w = h.getresponse(); [w.readline() for _ in range(40)]; w.close(); h.sock and h.sock.shutdown(socket.SHUT_RDWR); h.close(); t = time.time(); r = chat("What is 2 + 3? Only the number.", max_tokens=8); ck("a client that leaves frees the card", "5" in (msg(r)["content"] or "") and time.time() - t < 5, f"{time.time() - t:.2f} s")
r = chat("Name a colour.", logprobs=True, top_logprobs=2, max_tokens=5); print("INFO logprobs:", str(r.get("text") or r["choices"][0].get("logprobs"))[:200].replace("\n", " "))
r = post("/v1/messages", max_tokens=50, messages=[{"role": "user", "content": "What is the capital of Japan? One word."}]); ck("Anthropic style /v1/messages", "Tokyo" in json.dumps(r), r)
r = post("/v1/responses", input="What is the capital of Italy? One word.", max_output_tokens=50); ck("/v1/responses", "Rome" in json.dumps(r), r.get("output") or r)
m = urllib.request.urlopen(url + "/metrics", timeout=10).read().decode(); v = {k: sum(float(l.split()[-1]) for l in m.splitlines() if l.startswith(k)) for k in ("vllm:spec_decode_num_drafts_total", "vllm:spec_decode_num_accepted_tokens_total", "vllm:generation_tokens_total")}; drafts = "vllm:spec_decode_num_drafts_total" in m; ck("metrics" + ("; guesses taken" if drafts else " (drafts are off)"), v["vllm:generation_tokens_total"] > 0 and (not drafts or v["vllm:spec_decode_num_accepted_tokens_total"] > 0), v)
print("RESULT", "all passed" if not bad else f"{bad} failed", flush=True)
