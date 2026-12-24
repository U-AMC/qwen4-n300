"""Qwen4-35B-A3B server for the n300 (both chips). OpenAI chat / completions / responses and Anthropic messages, with tools and streaming
(api.py). One request at a time, others wait in line; conversations stay on the card or in host memory (convs.py), so a follow-up message
reads only what is new.

    python -m tt_qwen4.serve_n300 [--host 127.0.0.1] [--port 8010] [--ctx 245760] [--effort off]      (start it with serve.sh)

The main thread owns the card and closes it on SIGTERM / SIGINT. Never kill -9 it: with the chip-to-chip link on, that wedges the card."""
from __future__ import annotations

import argparse, os, queue, select, signal, socket, sys, threading, time

import torch

from .api import make_handler
from .convs import Conversations
from .tok import EOS, Chat, tokenizer

NAME = "Qwen4-35B-A3B"


def pick(lg, temperature, top_k, top_p, rng) -> int:
    """one token: temperature, then top k, then the smallest set of tokens with probability top_p (as Hugging Face). lg: all logits, or (values, ids) of the top_k likeliest or more"""
    if isinstance(lg, tuple):
        p, i = torch.softmax(torch.from_numpy(lg[0][:top_k].copy()).double() / temperature, -1), lg[1]
        if top_p < 1.0:
            p = torch.where(torch.cumsum(p, 0) - p < top_p, p, torch.zeros_like(p))
        return int(i[int(torch.multinomial(p, 1, generator=rng))])
    if temperature <= 0:
        return int(lg.argmax())
    lg = lg / temperature
    if top_k and top_k < lg.numel():
        v, i = torch.topk(lg, top_k)
        p = torch.softmax(v.double(), -1)
    elif top_p < 1.0:
        full = torch.softmax(lg.double(), -1)
        p, i = torch.topk(full, 1024)
        if float(p.sum()) < top_p:
            p, i = torch.sort(full, descending=True)
    else:
        return int(torch.multinomial(torch.softmax(lg.double(), -1), 1, generator=rng))
    if top_p < 1.0:
        p = torch.where(torch.cumsum(p, 0) - p < top_p, p, torch.zeros_like(p))
    return int(i[torch.multinomial(p, 1, generator=rng)])


class Card:
    """the model behind convs.Conversations; read() returns the last token's argmax (want "id"), its likeliest tokens (want "top") or its logits (want "logits")"""
    LOGITS = {"top": "top", "logits": True}

    def __init__(self, ctx: int, rows: int, trace_mb: int, drafts: bool = True, dev=None):
        """dev: a card that is open already, as open_n300(2) opens it, and that its owner closes (vLLM); drafts: a pass for an answer reads the newest token and a guess for the next one (Qwen4Fast.draft), so that it often gives two tokens"""
        import ttnn
        from .ahead import Ahead
        from .fast import Qwen4Fast
        from .mesh import open_n300
        from .source_n300 import ServerSource
        self.ttnn, self.ctx, self.P, self.drafts, self.guess = ttnn, ctx - drafts, rows, drafts, None          # such a pass needs room for two tokens
        self.own, self.dev = dev is None, dev or open_n300(2, trace_region_size=trace_mb << 20)
        try:
            self.m = Qwen4Fast(self.dev, ServerSource(), T=1 + drafts, max_ctx=ctx, verbose=False, mtp=drafts)
            self.wide = self.m.sibling(rows)
            self.wide.ahead = Ahead(self.wide._rows, rows, self.m.cfg.ngram - 1)
            for x in (self.m, self.wide):
                x.warm()
            for x in (self.m, self.wide):
                x.capture(warm=False)
            from . import state_n300 as st
            self.st, self.rec, self.kv = st, st.rec_tensors(self.m), st.kv_tensors(self.m)
            st.load(st.save(self.rec), self.rec)
            v = ttnn.get_memory_view(self.dev, ttnn.BufferType.DRAM)
            u = ttnn.get_memory_view(self.dev, ttnn.BufferType.TRACE)
            self.memory = (f"{v.total_bytes_allocated_per_bank * v.num_banks / 1e9:.2f} of {v.total_bytes_per_bank * v.num_banks / 1e9:.2f} GB a chip (largest free piece {v.largest_contiguous_bytes_free_per_bank * v.num_banks / 1e6:.0f} MB), "
                           f"traces {u.total_bytes_allocated_per_bank * u.num_banks / 2 ** 20:.1f} of {trace_mb} MB")
        except BaseException:
            self.close()
            raise

    pos = property(lambda self: self.m.pos)
    tokens = property(lambda self: self.m.tokens)

    def reset(self):
        self.m.reset()

    def seek(self, tokens):
        from .model import PLEState
        c = self.m.cfg
        self.m.cut_drafts(len(tokens) - 1)
        self.m.pos, self.m.tokens = len(tokens), list(tokens)
        self.m.ple_state = PLEState(tokens=([c.eos] * (c.ngram - 1) + list(tokens))[-(c.ngram - 1):], conv=None) if tokens else None

    def announce(self, ids):
        """ids[pos:] will be read next; [] = nothing"""
        a, c = self.wide.ahead, self.m.cfg
        a.start(ids, self.pos, [c.eos] * (c.ngram - 1)) if len(ids) - self.pos > 2 * self.P else a.stop()

    def read(self, chunk, want):
        x, n = (self.m if len(chunk) == 1 else self.wide), len(chunk)
        for k in ("pos", "tokens", "ple_state"):
            x.__dict__[k] = self.m.__dict__[k]
        r = x.verify(list(chunk) + [chunk[-1]] * (x.T - n), n_valid=n, logits=self.LOGITS.get(want, False), head=want is not None)
        x.commit(n)
        for k in ("pos", "tokens", "ple_state"):
            self.m.__dict__[k] = x.__dict__[k]
        self.guess = None
        return None if want is None else r[n - 1] if want == "id" else r[1][n - 1]

    def answer(self, x, want, choose, more):
        """read x, the newest token of an answer -> the tokens that follow it, one or two; all but the last have been read as well. choose(r): a token from its id or logits;
        more(token): False = the answer ends with it. With drafts every token is still chosen from the model's own output: a guess only decides whether its row can be used."""
        m, g = self.m, self.guess
        if not self.drafts:
            return [choose(self.read([x], want))]
        r = m.verify([x, x if g is None else g], n_valid=1 + (g is not None), logits=self.LOGITS.get(want, False))
        r = r if want == "id" else r[1]
        out = [choose(r[0])]
        go = more(out[0])
        if go and out[0] == g:
            out.append(choose(r[1]))
            go = more(out[1])
        m.commit(len(out))
        self.guess = m.draft(out) if go else None
        return out

    def save_rec(self):
        self.m.settle()
        return self.st.save(self.rec)

    def load_rec(self, h):
        self.st.load(h, self.rec)
        self.m._slot["n"] = 0

    def save_kv(self): return self.st.save(self.kv)

    def load_kv(self, h):
        self.st.load(h, self.kv)
        self.m.forget_drafts()

    def close(self):
        if self.own:
            self.ttnn.close_mesh_device(self.dev)
            self.ttnn.set_fabric_config(self.ttnn.FabricConfig.DISABLED)


class Job:
    def __init__(self, ids, max_new, sampling):
        self.ids, self.max_new, self.sampling, self.out, self.cancel = ids, max_new, sampling, queue.Queue(), threading.Event()


class Engine:
    """generate() runs in the HTTP threads and talks to work(), which owns the card, through a queue"""

    def __init__(self, ctx: int, effort: str = "off"):
        self.name, self.ctx, self.ctx_limit, self.default_effort, self.think_mode = NAME, ctx, ctx - 1, effort, "request"
        self.sampling = {"temperature": 1.0, "top_p": 0.95, "top_k": 20}          # the checkpoint's generation_config.json
        self.tok, self.chat, self.lock = tokenizer(), Chat(), threading.Lock()
        self.jobs, self.local = queue.Queue(), threading.local()
        self.status, self.busy, self.served, self.convs, self.stop = "loading", False, 0, None, threading.Event()

    client = property(lambda self: getattr(self.local, "client", None), lambda self, c: setattr(self.local, "client", c))

    def health(self):
        o = {"status": self.status, "busy": self.busy, "queued": self.jobs.qsize(), "served": self.served, "context": self.ctx}
        if self.convs:
            o["conversations"] = {"on_card_tokens": len(self.convs.card.tokens), "parked_tokens": [len(c.tokens) for c in list(self.convs.parked)],
                                  **self.convs.stats}
        return (200 if self.status == "ok" else 503), o

    # ---- HTTP side
    def _gone(self) -> bool:
        c = self.client
        try:
            return c is not None and bool(select.select([c], [], [], 0)[0]) and c.recv(1, socket.MSG_PEEK) == b""
        except (OSError, ValueError):
            return True

    def generate(self, ids, max_tokens: int, sampling=None):
        from .api import ApiError
        if self.status != "ok":
            raise ApiError(503, "overloaded_error", f"the server is {self.status}")
        if len(ids) > self.ctx_limit:
            raise ApiError(400, "invalid_request_error", f"prompt is too long: {len(ids)} tokens > {self.ctx_limit} maximum")
        return self._generate(ids, max(1, min(max_tokens, self.ctx - len(ids))), sampling or {})

    def _generate(self, ids, max_tokens, sampling):
        stops = sampling.get("stop") or []
        stops = [stops] if isinstance(stops, str) else [s for s in stops if s]
        hold = max((len(s) - 1 for s in stops), default=0)                        # do not send a possible start of a stop string
        job, gen, sent, text, hit, info = Job(list(ids), max_tokens, sampling), [], "", "", None, None
        self.jobs.put(job)
        try:
            while info is None:
                try:
                    kind, v = job.out.get(timeout=2)
                except queue.Empty:
                    if self._gone():
                        raise BrokenPipeError
                    yield {"type": "ping"}
                    continue
                if kind == "start":
                    yield {"type": "start", "prompt_tokens": len(ids), "cached_tokens": v}
                elif kind == "error":
                    raise RuntimeError(v)
                elif kind == "end":
                    info = v
                elif hit is None and v not in EOS:
                    gen.append(v)
                    text = self.tok.decode(gen)
                    at = [(text.find(s, max(0, len(sent) - len(s))), s) for s in stops]
                    at = [a for a in at if a[0] >= 0]
                    if at:
                        j, hit = min(at)
                        job.cancel.set()
                        text = text[:j]
                    elif text.endswith("\ufffd"):                                 # half of a character: wait for the rest
                        continue
                    end = len(text) if hit is not None else len(text) - hold
                    if end > len(sent):
                        yield text[len(sent):end]
                        sent = text[:end]
                    if len(gen) % 16 == 0 and self._gone():
                        raise BrokenPipeError
            if len(text) > len(sent):
                yield text[len(sent):]
        finally:
            job.cancel.set()
        n, pre, dec = len(gen), info["prompt_s"], info["decode_s"]
        read = len(ids) - info["cached"]
        yield {"type": "end", "finish_reason": "stop" if hit is not None or info["eos"] else "length", "stop_hit": hit, "cached_tokens": info["cached"],
               "usage": {"prompt_tokens": len(ids), "completion_tokens": n, "total_tokens": len(ids) + n,
                         "prompt_tokens_details": {"cached_tokens": info["cached"]}, "prefill_seconds": round(pre, 3), "decode_seconds": round(dec, 3),
                         "tokens_per_second": round(info["tokens"] / dec, 2) if info["passes"] else None},
               "timings": {"prompt_n": read, "cache_n": info["cached"], "prompt_ms": round(pre * 1e3, 1), "prompt_per_second": round(read / max(pre, 1e-9), 1),
                           "predicted_n": n, "predicted_ms": round(dec * 1e3, 1), "predicted_per_second": round(info["tokens"] / dec, 2) if info["passes"] else None}}

    # ---- card side (main thread)
    def _run(self, job):
        s, convs, card = job.sampling, self.convs, self.convs.card
        temp, top_k, top_p = float(s.get("temperature") or 0), int(s.get("top_k") or 0), float(s.get("top_p") or 1)
        seed = s.get("seed")
        rng = torch.Generator().manual_seed(int(seed) & (2 ** 63 - 1) if seed is not None else int.from_bytes(os.urandom(6), "little"))
        want = "id" if temp <= 0 else "top" if 0 < top_k <= 32 else "logits"
        off = lambda: job.cancel.is_set() or self.stop.is_set()
        t0 = time.perf_counter()
        cached = convs.begin(job.ids)
        job.out.put(("start", cached))
        r = convs.read(job.ids, want, off)
        t1, n, passes, eos = time.perf_counter(), 0, 0, False
        choose = lambda r: pick(r, temp, top_k, top_p, rng) if temp > 0 else r
        new, tokens = [choose(r)] if r is not None else [], 0
        while new:
            for x in new:
                n += 1
                job.out.put(("token", x))
            eos = x in EOS
            if eos or n >= job.max_new or off() or card.pos >= card.ctx:
                break
            new = card.answer(x, want, choose, lambda x: x not in EOS and n + 1 < job.max_new)
            tokens += len(new)
            passes += 1
        t2 = time.perf_counter()
        job.out.put(("end", {"prompt_s": t1 - t0, "decode_s": t2 - t1, "cached": cached, "passes": passes, "tokens": tokens, "eos": eos}))
        print(f"{time.strftime('%H:%M:%S')} prompt {len(job.ids)} ({cached} kept) {t1 - t0:.2f} s, answer {n} tokens {t2 - t1:.1f} s"
              f"{f' = {tokens / (t2 - t1):.1f}/s, {tokens / passes:.2f} a pass' if passes else ''}{' (stopped)' if off() else ''}", flush=True)

    def work(self, card):
        self.convs = Conversations(card)
        self.status = "ok"
        while not self.stop.is_set():
            try:
                job = self.jobs.get(timeout=1)
            except queue.Empty:
                continue
            if job.cancel.is_set():
                continue
            self.busy = True
            try:
                self._run(job)
            except Exception as e:  # noqa: BLE001  (goes to the client; the card starts the next request afresh)
                import traceback
                traceback.print_exc()
                job.out.put(("error", f"{type(e).__name__}: {str(e)[:300]}"))
                self.convs.forget()
            finally:
                self.busy = False
                self.served += 1
        self.status = "stopping"
        while not self.jobs.empty():
            self.jobs.get().out.put(("error", "the server is stopping"))


def main(argv=None):
    from http.server import ThreadingHTTPServer
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8010)
    ap.add_argument("--ctx", type=int, default=245760)
    ap.add_argument("--rows", type=int, default=23, help="prompt tokens a pass")
    ap.add_argument("--trace-mb", type=int, default=24)
    ap.add_argument("--drafts", default="on", choices=["on", "off"], help="guess the next token with the model's draft layer and check it in the same pass")
    ap.add_argument("--effort", default="off", choices=["xhigh", "high", "low", "off"], help="reasoning when a request does not say")
    a = ap.parse_args(argv)
    torch.set_grad_enabled(False)
    eng = Engine(a.ctx, a.effort)
    for s in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
        signal.signal(s, lambda *_: eng.stop.set())
    http = ThreadingHTTPServer((a.host, a.port), make_handler(eng))
    http.daemon_threads = True
    threading.Thread(target=http.serve_forever, daemon=True).start()
    t0, card = time.time(), None
    try:
        card = Card(a.ctx, a.rows, a.trace_mb, a.drafts == "on")
        print(f"ready on http://{a.host}:{a.port} after {time.time() - t0:.0f} s, context {a.ctx}, card memory {card.memory}", flush=True)
        eng.work(card)
    finally:
        eng.status = "stopping"
        if card is not None:
            print("closing the card", flush=True)
            card.close()
            print("card closed", flush=True)
        time.sleep(0.3)                                                           # let the HTTP threads send their last lines
        http.server_close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
