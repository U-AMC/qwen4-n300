"""How much the format of the folded hyper-connection weights (norm * down | norm * inject) matters: real weights, real residuals of the reference (host only).
Prints the largest and the median relative error over the layers, of what the down matmul gives (d) and of the write gates 2 sigmoid(cc). usage: hc_weights.py"""
# Plain torch on purpose: ttnn opens the card even for conversions on the host, and the server may be using it.
import sys, os, torch
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "port")); os.environ.setdefault("Q4_WEIGHTS", os.path.expanduser("~/llm-serve/ext/lottolabs/hf"))
from ref.weights import Weights
assert "ttnn" not in sys.modules
torch.set_num_threads(8); torch.set_grad_enabled(False); H, HC = 2048, 4; src = Weights(os.environ["Q4_WEIGHTS"]); A = torch.load(os.path.expanduser("~/llm-serve/q4/cache/acts_ref.pt"), weights_only=False)

def q8(t):
    """BFP8: 16 neighbours in a row share an exponent, 7 bits each"""
    v = t.reshape(*t.shape[:-1], -1, 16); m = v.abs().amax(-1, keepdim=True); step = torch.exp2(torch.floor(torch.log2(m.clamp_min(1e-30))) - 6)
    return (torch.round(v / step).clamp(-127, 127) * step).reshape(t.shape)
q = lambda t, dt: q8(t.float()) if dt == "bfp8" else t.bfloat16().float()
rel = lambda a, b: float((a - b).norm() / b.norm()); res = {}
for L in range(1, 40, 2):
    R = A[f"L{L - 1}.out"].reshape(-1, HC, H).permute(1, 0, 2).float(); Rn = R / torch.sqrt((R ** 2).mean(-1, keepdim=True) + 1e-6)
    p = f"layers.{L}.attn_hyper_connection."; wn = ((1 + src.t(p + "hc_norm.weight")).reshape(HC, H) / HC).float(); dn = q8(src.t(p + "input_mix_weight_down.weight").float().T).reshape(HC, H, -1); inj = src.t(p + "block_inject_weight.weight").T.reshape(HC, H, HC).float()
    down, ij = dn * wn[..., None], torch.zeros(HC, H, 32); ij[..., :4] = inj * wn[..., None]; two = ij.clone(); hi = q(ij, "bfp8"); two[..., :4] = hi[..., :4]; two[..., 16:20] = ij[..., :4] - hi[..., :4]
    f = lambda w: (Rn @ w).sum(0); g = lambda cc: 2 * torch.sigmoid(cc); d, cc = f(down), f(ij)[:, :4]
    for n, w in (("d bf16", "bf16"), ("d BFP8", "bfp8")): res.setdefault(n, []).append(rel(f(q(down, w)), d))
    for n, w in (("gates bf16", q(ij, "bf16")), ("gates BFP8", hi), ("gates BFP8 in two parts", q(two, "bfp8"))): c = f(w); c = c[:, :4] + c[:, 16:20]; res.setdefault(n, []).append(rel(g(c), g(cc)))
    res.setdefault("inject columns, largest / smallest rms", []).append(float(inj.pow(2).mean((0, 1)).sqrt().max() / inj.pow(2).mean((0, 1)).sqrt().min()))
for n, v in res.items(): print(f"{n:42s} median {sorted(v)[len(v) // 2]:.2e}  largest {max(v):.2e}", flush=True)
