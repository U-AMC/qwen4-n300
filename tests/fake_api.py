"""Our server's API (port/tt_qwen4/api.py) without a card, for testing clients such as chat.py: every answer is the same text, with a thought when reasoning is on. usage: fake_api.py PORT"""
import sys, os, threading
from http.server import ThreadingHTTPServer
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "port")); os.environ.setdefault("Q4_WEIGHTS", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "dl", "hf"))
from tt_qwen4.serve_n300 import Engine, make_handler
e = Engine(4096); e.status = "ok"
def work():
    while True:
        j = e.jobs.get(); think = e.tok.decode(j.ids[-8:]).rstrip().endswith("<think>"); out = e.tok.encode(("I think briefly.</think>" if think else "") + f"The prompt had {len(j.ids)} tokens. 안녕하세요!", **({"parse_special": True} if think else {}))
        j.out.put(("start", 0)); [j.out.put(("token", t)) for t in out]; j.out.put(("end", INFO(j, out)))
def INFO(j, out): return {"prompt_s": 0.1, "decode_s": 0.2, "cached": 0, "passes": len(out), "tokens": len(out), "eos": True}
threading.Thread(target=work, daemon=True).start(); print("up", flush=True); ThreadingHTTPServer(("127.0.0.1", int(sys.argv[1])), make_handler(e)).serve_forever()
