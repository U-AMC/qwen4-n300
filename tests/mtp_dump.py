"""What the MTP draft head would see: the model writes answers (even ones greedy, odd ones sampled as the server does), then the 23-row reader goes over prompt + answer and
the final residuals (4 branches), and the 20 likeliest next tokens are saved, for tests/mtp_accept.py. usage: mtp_dump.py CTX NEW OUT.pt"""
import sys, os, time, torch, ttnn
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "port")); os.environ.setdefault("Q4_WEIGHTS", os.path.expanduser("~/llm-serve/ext/lottolabs/hf"))
from tt_qwen4.fast import Qwen4Fast
from tt_qwen4.mesh import open_n300
from tt_qwen4.source_n300 import ServerSource
from tt_qwen4.tok import Chat, EOS
DOC = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "README.md")).read()[:6000]
PROMPTS = [("off", "Write a Python class for a thread-safe LRU cache with a time limit per entry, with tests."), ("off", "Explain to a new student why a legged robot needs a state estimator, and how one works."),
           ("low", "A train leaves at 9:40 and arrives at 13:05 with a 25 minute stop. How long was it moving? Show the steps."), ("high", "Find all integer solutions of x^2 - 7 y^2 = 2 with 0 < x < 200 and explain the method."),
           ("off", "Summarize this document and list its three most important warnings:\n\n" + DOC), ("off", "Write a short story about a lighthouse keeper who repairs old radios."),
           ("off", "강화학습으로 사족보행 로봇을 학습시킬 때 보상 함수를 어떻게 설계해야 하는지 설명해 주세요."), ("off", "Refactor this C++ loop to use std::span and ranges, and explain each change:\nfor (int i = 0; i < n; i++) { if (a[i] > 0) { b[k++] = a[i] * 2; } }")]
ctx, new, out, P = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3], 23; torch.set_num_threads(16); torch.set_grad_enabled(False); torch.manual_seed(7); chat = Chat(); t0 = time.time(); res = []
def sample(l):                       # temperature 1, top k 20, top p 0.95
    v, i = l.topk(20); p = v.softmax(-1); keep = p.cumsum(-1) - p < 0.95; p = p * keep; return int(i[torch.multinomial(p / p.sum(), 1)])
dev = open_n300(2, trace_region_size=60 << 20)
try:
    m = Qwen4Fast(dev, ServerSource(), T=1, max_ctx=ctx, verbose=False); r = m.sibling(P); r.warm(); m.warm(); r.capture(warm=False); m.capture(warm=False); print(f"ready after {time.time() - t0:.0f} s", flush=True)
    def read(ids, keep):
        r.reset(); R, V, I = [], [], []
        for i in range(0, len(ids), P):
            c = ids[i: i + P]; n = len(c); _, l = r.verify(c + [c[-1]] * (P - n), n_valid=n, logits=True); last = l[n - 1]
            if keep: v, k = l[:n].topk(20); V.append(v); I.append(k); R.append(ttnn.to_torch(ttnn.get_device_tensors(r.tail)[0]).float()[0, :, :n].permute(1, 0, 2).half())
            r.commit(n)
        return (torch.cat(R), torch.cat(V), torch.cat(I)) if keep else last
    for q, (eff, p) in enumerate(PROMPTS):
        ids = list(chat.ids([{"role": "user", "content": p}], effort=eff)); l = read(ids, False); m.pos, m.tokens, m.ple_state, g = r.pos, list(r.tokens), r.ple_state, []; t = time.perf_counter()
        while len(g) < new:
            x = sample(l) if q % 2 else int(l.argmax()); g.append(x)
            if x in EOS: break
            l = m.verify([x], logits=True)[1][0]; m.commit(1)
        dt = time.perf_counter() - t; R, V, I = read(ids + g, True); res.append(dict(prompt=p[:80], effort=eff, sampled=bool(q % 2), ids=ids + g, start=len(ids), R=R, V=V, I=I))
        same = float((I[len(ids) - 1: -1, 0] == torch.tensor(g)).float().mean()); print(f"TEXT {q} {eff} {'sampled' if q % 2 else 'greedy'}: {len(ids)} + {len(g)} tokens, {len(g) / dt:.1f}/s with logits; the reader's first choice is the token in {same:.3f}", flush=True)
    torch.save(res, out)
    ttnn.synchronize_device(dev)
finally: ttnn.close_mesh_device(dev); ttnn.set_fabric_config(ttnn.FabricConfig.DISABLED)
print("done", flush=True)
