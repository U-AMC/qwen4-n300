"""What sits in the cores' memory: every L1 buffer of the server's programs, by the class that made it. usage: l1_list.py ROWS...  (rows of each model, e.g. 2 23)   simulator or card, no weights"""
import sys, os, traceback, collections, torch, ttnn
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "port")); from tt_qwen4.mesh import open_n300; d = open_n300(int(os.environ.get("CHIPS", 1))); tot = collections.OrderedDict(); real = ttnn.from_torch
def spy(t, *a, **k):
    o = real(t, *a, **k); mc = k.get("memory_config")
    if mc is not None and mc.buffer_type == ttnn.BufferType.L1:
        f = next(x for x in reversed(traceback.extract_stack()[:-1]) if "/tt_qwen4/" in x.filename and x.name != "<lambda>"); b = o.buffer_num_pages() * o.buffer_page_size() / 64 if hasattr(o, "buffer_num_pages") else t.numel() * (4 if k["dtype"] == ttnn.float32 else 2) / 64
        tot.setdefault((MODEL, os.path.basename(f.filename), f.line[:90]), []).append(b / 1024)
    return o
ttnn.from_torch = spy; T_ = [int(v) for v in sys.argv[1:]]
from tt_qwen4 import khc, khcx, kmoes, kouts, kgdns, kgdn2, kattn, kattn2, kattnw, kqsa, kmoe, kgdn
for T in T_:
    MODEL = T; moe = None
    if T <= 4: h = khc.HcStep(d, T); moe = h.moe; kmoes.MoeStep(d, T, moe); kouts.OutStep(d, T, 64); kouts.packed(d, T, 2)
    else: khcx.HcWide(d, T, 2048)
    s = kqsa.QsaScore(d, T, 61440, 512)
    if T == 1: kgdns.GdnStep(d, moe); kattn.AttnStep(d, moe)
    if T == 2: kgdn2.GdnPair(d, moe); kattn2.AttnPair(d, moe)
    if T > 4: kattnw.AttnWide(d, T, s, 512)
    kmoe.Moe(d, picks_T=T).new_ctl()
al = 0
for (T, f, l), v in tot.items(): al += sum(v); print(f"L1 T={T:2d} {sum(v):7.1f} KB a core  {f:12s} {l}")
for T in T_: print(f"SUM T={T}: {sum(sum(v) for (t, _, _), v in tot.items() if t == T):.1f} KB")
