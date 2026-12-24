"""The whole ported model with real weights on the n300, against the host reference (q4/cache/acts_ref.pt: 94-token prompt, all layers).
usage: card_model.py CTX NEW_TOKENS [layers]"""
import sys, os, time, torch, ttnn
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "port")); os.environ.setdefault("Q4_WEIGHTS", os.path.expanduser("~/llm-serve/ext/lottolabs/hf"))
from tt_qwen4.fast import Qwen4Fast
from tt_qwen4.mesh import open_n300
from tt_qwen4.source_n300 import ServerSource
from tt_qwen4.tok import tokenizer, EOS
ctx, new = int(sys.argv[1]), int(sys.argv[2]); nl = int(sys.argv[3]) if len(sys.argv) > 3 else 40; t0 = time.time(); torch.set_num_threads(16); torch.set_grad_enabled(False)
def log(*a): print(f"[{time.time() - t0:6.1f}s]", *a, flush=True)
A = torch.load(os.path.expanduser("~/llm-serve/q4/cache/acts_ref.pt"), weights_only=False); ids = A["ids"][0].tolist(); N = len(ids)
def stat(a, b): a, b = a.double(), b.double(); return float((a - b).norm() / b.norm()), float((a * b).sum() / (b * b).sum()), float(torch.corrcoef(torch.stack([a.flatten(), b.flatten()]))[0, 1])
dev = open_n300(2, trace_region_size=int(os.environ.get("TRACE_MB", 200)) << 20)
def gb(): v = ttnn.get_memory_view(dev, ttnn.BufferType.DRAM); return f"DRAM a chip {v.total_bytes_allocated_per_bank * v.num_banks / 1e9:.2f} of {v.total_bytes_per_bank * v.num_banks / 1e9:.2f} GB"
try:
    src = ServerSource(); log("open", gb())
    # the rearranged experts must equal the files, on both chips
    gu, dn = src.card_experts(dev, 0, "gate_up"), src.card_experts(dev, 0, "down"); ok = True
    for j, k, dim in ((0, "g", 3), (3, "u", 3), (2, "d", 2)):
        host = ttnn.load_tensor(f"{src.experts}/L00_c{j}_{k}.tensorbin")
        for c, h in enumerate(ttnn.get_device_tensors(host)):
            h = ttnn.to_torch(h).float()[0, 0]; card = ttnn.to_torch(ttnn.get_device_tensors(dn if k == "d" else gu)[c]).float()[0]
            for i in (0, 17, 31):
                e = card[j * 32 + i]; want = h[i * 512:(i + 1) * 512] if k == "d" else h[:, i * 512:(i + 1) * 512]; have = e if k == "d" else e[:, :512] if k == "g" else e[:, 512:]; ok &= torch.equal(want, have)
    print("PASS" if ok else "FAIL", "experts on the card equal the files (18 samples, both chips)", flush=True); ttnn.deallocate(gu); ttnn.deallocate(dn)
    m = Qwen4Fast(dev, src, T=1, max_ctx=ctx, n_layers=nl, verbose=True); log("loaded", gb())
    got = {L: [] for L in range(nl)}; lgs = []; t = time.time()
    for i, tk in enumerate(ids):
        last = i >= N - 32; r = m.verify([tk], logits=last, observe=(lambda L, R: got[L].append(R[0])) if last else None); m.commit(1)
        if last: lgs.append(r[1][0])
        if i == 0: log("first token through (kernels compiled)")
    log(f"prompt read untraced, {(time.time() - t) / N * 1e3:.0f} ms a token")
    for L in range(nl):
        out = A[f"L{L}.out"]; rel, gain, pcc = stat(torch.stack(got[L]), out)
        print(f"after layer {L:2d}: rel err {rel:.3f} gain {gain:.4f} pcc {pcc:.5f}")
    if nl == 40:
        lg = torch.stack(lgs); rel, gain, pcc = stat(lg, A["logits"]); print(f"logits: rel err {rel:.3f} gain {gain:.4f} pcc {pcc:.5f} | same next token {int((lg.argmax(-1) == A['logits'].argmax(-1)).sum())}/32", flush=True)
    if new:
        def read():                  # the prompt from the start as in serving: observe (above) makes every layer leave plain tiles, another route with other rounding
            m.reset(); out = []
            for i, tk in enumerate(ids):
                r = m.verify([tk], logits=i >= N - 32); m.commit(1)
                if i >= N - 32: out.append(r[1][0]); am = r[0][0]
            return torch.stack(out), am
        def same(name, a, b): d = (a - b).abs().amax(-1); print("PASS" if torch.equal(a, b) else "FAIL", f"{name}: identical logits at {int((d == 0).sum())} of 32 positions, largest difference {float(d.max()):.2e}", flush=True)
        l1, _ = read(); log("read again without observing")
        if nl == 40: rel, gain, pcc = stat(l1, A["logits"]); print(f"logits as served: rel err {rel:.3f} gain {gain:.4f} pcc {pcc:.5f} | same next token {int((l1.argmax(-1) == A['logits'].argmax(-1)).sum())}/32 | observed route: rel err to it {stat(torch.stack(lgs), l1)[0]:.3f}", flush=True)
        if nl == 40:                 # where the two routes and the reference differ most
            tk = tokenizer(); lr = torch.log_softmax(A["logits"].double(), -1); kl = lambda g: (lr.exp() * (lr - torch.log_softmax(g.double(), -1))).sum(-1); ka, kb = kl(torch.stack(lgs)), kl(l1); top = lambda g, i: [(tk.decode([int(j)]), round(float(torch.softmax(g[i].double(), -1)[j]), 3)) for j in g[i].topk(3).indices]
            for i in kb.topk(4).indices.tolist(): print(f"KL at position {N - 32 + i} after {tk.decode(ids[N - 34 + i: N - 31 + i])!r}: served {float(kb[i]):.3f}, observed route {float(ka[i]):.3f} | reference {top(A['logits'], i)} | served {top(l1, i)} | observed {top(torch.stack(lgs), i)}", flush=True)
        t = time.time(); m.capture(); log(f"traces captured in {time.time() - t:.0f} s", gb())
        l2, am = read(); same("traced = untraced", l2, l1)
        for k in range(3): l3, am = read(); same(f"traced again ({k + 1})", l3, l2)
        out, ts = [], []
        for _ in range(new):
            out.append(am)
            if am in EOS: break
            t = time.perf_counter(); am = m.verify([am])[0]; t1 = time.perf_counter(); m.commit(1); ttnn.synchronize_device(dev); ts.append((t1 - t, time.perf_counter() - t))
        a = sorted(b for _, b in ts); v = sorted(b for b, _ in ts); print(f"TIME one token: median {a[len(a) // 2] * 1e3:.1f} ms ({1 / a[len(a) // 2]:.1f} tokens/s), pass {v[len(v) // 2] * 1e3:.1f} ms, slowest {a[-1] * 1e3:.1f} ms, {len(a)} tokens")
        print("ANSWER", repr(tokenizer().decode(out)), flush=True)
finally:
    ttnn.close_mesh_device(dev); ttnn.set_fabric_config(ttnn.FabricConfig.DISABLED)
print("done", flush=True)
