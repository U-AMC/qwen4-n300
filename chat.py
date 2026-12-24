#!/usr/bin/env python3
"""chat.py : terminal chat with the Qwen4 server, our own (port 8010) or vLLM (--url http://127.0.0.1:8000); standard library only.

  chat.py                      interactive chat
  chat.py "one question"       a single answer, then exit
In the chat: /new clears the conversation, /think off|low|high|xhigh sets reasoning, /max N sets the answer length,
/quit (or Ctrl-D) leaves, Ctrl-C stops the answer being written.
The conversation goes on without end: when the context is nearly full, the oldest exchanges are forgotten.
"""
import argparse, json, sys, urllib.error, urllib.request

try:
    import readline  # noqa: F401  (line editing and history at the prompt)
except ImportError:
    pass

ap = argparse.ArgumentParser()
ap.add_argument("--url", default="http://127.0.0.1:8010")
ap.add_argument("--max-tokens", type=int, default=4096)
ap.add_argument("--think", default="off", choices=("off", "low", "high", "xhigh"))
ap.add_argument("--temperature", type=float, default=None)
ap.add_argument("--system", default=None)
ap.add_argument("prompt", nargs="*")
a = ap.parse_args()
for s in (sys.stdin, sys.stdout):
    s.reconfigure(encoding="utf-8", errors="replace")
TTY = sys.stdout.isatty()
DIM, OFF = ("\033[2m", "\033[0m") if TTY else ("", "")


class TooLong(Exception):
    pass


def call(path, body=None):
    req = urllib.request.Request(a.url + path, None if body is None else json.dumps(body).encode(), {"Content-Type": "application/json"})
    try:
        return urllib.request.urlopen(req, timeout=3600)
    except urllib.error.HTTPError as e:
        try:
            msg = json.load(e)["error"]["message"]
        except (ValueError, KeyError, TypeError):
            msg = str(e)
        raise (TooLong if "too long" in msg or "maximum context length" in msg else RuntimeError)(msg) from None


def size(messages):
    """prompt tokens of a conversation, counted by the server"""
    sys_ = [m["content"] for m in messages if m["role"] == "system"]
    body = {"model": MODEL, "messages": [m for m in messages if m["role"] != "system"], **({"system": sys_[0]} if sys_ else {})}
    return json.load(call("/v1/messages/count_tokens", body))["input_tokens"]


def fit(messages):
    """leave room for an answer: when the context is nearly full, forget the oldest exchanges down to half of it. Half, because the shortened
    conversation has to be read again once, so this should happen rarely"""
    room = min(a.max_tokens, CTX // 8)
    if size(messages) + room <= CTX:
        return
    first, n = 1 if messages[0]["role"] == "system" else 0, 0
    while len(messages) - first > 1 and size(messages) > CTX // 2:
        del messages[first:first + 2]
        n += 1
    if n:
        print(f"{DIM}[the {CTX:,}-token context was nearly full: forgot the oldest {n} exchange{'s' if n > 1 else ''}]{OFF}")


def ask(messages):
    """Stream one answer to the terminal; returns (text, usage, finish_reason)."""
    body = {"model": MODEL, "messages": messages, "max_tokens": a.max_tokens, "stream": True, "stream_options": {"include_usage": True},
            **({"chat_template_kwargs": {"enable_thinking": a.think != "off", "reasoning_effort": a.think}} if VLLM else {"reasoning_effort": a.think})}
    if a.temperature is not None:
        body["temperature"] = a.temperature
    text, usage, finish, thinking = "", None, None, False
    try:
        with call("/v1/chat/completions", body) as r:
            for raw in r:
                line = raw.decode("utf-8").strip()
                if not line.startswith("data: ") or line == "data: [DONE]":
                    continue
                d = json.loads(line[6:])
                if "error" in d:
                    raise RuntimeError(d["error"]["message"])
                usage = d.get("usage") or usage
                if not d.get("choices"):
                    continue
                ch = d["choices"][0]
                finish = ch.get("finish_reason") or finish
                delta = ch["delta"]
                thought = delta.get("reasoning_content") or delta.get("reasoning")
                if thought:
                    if not thinking:
                        sys.stdout.write(DIM + ("" if TTY else "[thinking] "))
                        thinking = True
                    sys.stdout.write(thought)
                if delta.get("content"):
                    if thinking:
                        sys.stdout.write(OFF + "\n\n")
                        thinking = False
                    text += delta["content"]
                    sys.stdout.write(delta["content"])
                sys.stdout.flush()
    except KeyboardInterrupt:  # closing the connection makes the server stop generating
        finish = "interrupted"
    sys.stdout.write((OFF if thinking else "") + "\n")
    return text, usage, finish


def turn(messages):
    """One exchange"""
    try:
        fit(messages)
        text, usage, finish = ask(messages)
    except (TooLong, RuntimeError, OSError) as e:        # keep the conversation, also while the server restarts; only this message is dropped
        if a.prompt:
            sys.exit(f"server error: {e}")
        print(f"[{'the server is not reachable' if isinstance(e, OSError) else e}; your last message was not answered, send it again]")
        messages.pop()
        return
    if text:
        messages.append({"role": "assistant", "content": text})
    else:
        messages.pop()
    note = []
    if usage:
        rate = usage.get("tokens_per_second")
        note.append(f"{usage['completion_tokens']} tokens" + (f", {rate} tokens/s" if rate else "") + f", context {usage['total_tokens']:,}/{CTX:,}")
    if finish == "length":
        note.append("cut off at the length limit (/max N raises it)")
    if finish == "interrupted":
        note.append("stopped")
    if note and (TTY or not a.prompt):
        print(f"{DIM}[{'; '.join(note)}]{OFF}")


try:
    info = json.load(call("/v1/models"))["data"][0]
    MODEL, CTX, VLLM = info["id"], info.get("max_model_len") or 2048, info.get("owned_by") == "vllm"
except urllib.error.URLError as e:
    sys.exit(f"cannot reach the server at {a.url}: {e}")
base = [{"role": "system", "content": a.system}] if a.system else []
try:
    if a.prompt:
        turn(base + [{"role": "user", "content": " ".join(a.prompt)}])
        sys.exit(0)
    print("Qwen4-35B-A3B on the n300.  /new  /think off|low|high|xhigh  /max N  /quit")
    messages = list(base)
    while True:
        try:
            q = input("\nyou> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not q:
            continue
        if q in ("/quit", "/exit", "/q"):
            break
        if q == "/new":
            messages = list(base)
            print("[new conversation]")
            continue
        if q.startswith("/think"):
            v = q.split()[1:] or [""]
            if v[0] in ("off", "low", "high", "xhigh"):
                a.think = v[0]
            print(f"[reasoning: {a.think}]")
            continue
        if q.startswith("/max"):
            v = q.split()[1:]
            if v and v[0].isdigit():
                a.max_tokens = int(v[0])
            print(f"[answer length limit: {a.max_tokens} tokens]")
            continue
        if q.startswith("/"):
            print("[commands: /new  /think off|low|high|xhigh  /max N  /quit]")
            continue
        messages.append({"role": "user", "content": q})
        print()
        turn(messages)
except urllib.error.URLError as e:
    sys.exit(f"cannot reach the server at {a.url}: {e}")
except RuntimeError as e:
    sys.exit(f"server error: {e}")
