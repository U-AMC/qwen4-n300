"""The chat template that vLLM uses (tokenizer-compat) against the checkpoint's own encoder, token by token. No card. usage: template_test.py MODEL_FOLDER"""
import sys, os
sys.path.insert(0, os.environ.get("Q4_PORT") or os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "port")); os.environ.setdefault("Q4_WEIGHTS", os.path.expanduser("~/llm-serve/ext/lottolabs/hf"))
from transformers import AutoTokenizer; from tt_qwen4.tok import Chat
t, c, bad = AutoTokenizer.from_pretrained(sys.argv[1]), Chat(), 0
tool = [{"type": "function", "function": {"name": "get_weather", "description": "Weather of a city", "parameters": {"type": "object", "properties": {"city": {"type": "string"}, "days": {"type": "integer"}}, "required": ["city"]}}}]
u = lambda x: {"role": "user", "content": x}; a = lambda x, **k: {"role": "assistant", "content": x, **k}; s = {"role": "system", "content": "Be brief."}
call = {"id": "c1", "type": "function", "function": {"name": "get_weather", "arguments": {"city": "서울", "days": 2}}}
CASES = {"one question": ([u("Hello, who are you?")], None), "Korean, code, spaces": ([u("봄에 갈 만한 곳은?  \n\n```python\nx = 1\n```\n끝")], None), "system": ([s, u("Hi")], None), "several turns": ([s, u("Hi"), a("Hello!"), u("How are you?"), a("Fine.\n"), u("Good")], None),
         "reasoning kept": ([u("2+2?"), a("4", reasoning_content="easy"), u("3+3?")], None), "tools": ([u("Weather?")], tool), "tool call and result": ([u("Weather?"), a("", tool_calls=[call]), {"role": "tool", "tool_call_id": "c1", "content": "sunny"}], tool), "emoji": ([u("🌸 ok 👩‍👩‍👧")], None)}
for name, (m, tools) in CASES.items():
    for e in ("off", "low", "high", "xhigh"):
        x = t.apply_chat_template(m, tools=tools, add_generation_prompt=True, tokenize=True, reasoning_effort=e, return_dict=False); y = c.ids(m, tools=tools, effort=e)
        if list(x) != list(y): bad += 1; i = next((i for i, (p, q) in enumerate(zip(x, y)) if p != q), min(len(x), len(y))); print(f"FAIL {name}, {e}: differ at {i}: template {t.decode(x[max(0, i - 3): i + 6])!r}, encoder {t.decode(y[max(0, i - 3): i + 6])!r}")
    x = t.apply_chat_template(m, tools=tools, add_generation_prompt=True, tokenize=True, enable_thinking=False, return_dict=False); bad += list(x) != c.ids(m, tools=tools, effort="off")
r = "The quick 갈색 여우 🦊 jumps\n\n  over def f(x): return x**2  <|im_end|>"; bad += t.encode("plain 텍스트 1234") != c.tok.encode("plain 텍스트 1234")
print("RESULT", "all passed" if not bad else f"{bad} failed", len(CASES), "texts, 5 settings each; vocabulary", len(t))
