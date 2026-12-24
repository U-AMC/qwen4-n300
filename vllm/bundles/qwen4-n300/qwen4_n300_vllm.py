"""Qwen4-35B-A3B on the n300 as a model of vllm-tt-plugin (docs/MODEL_INTERFACE.md, SPEC_DECODE_CONTRACT.md there).

vLLM owns the requests, the API and the parsers. This class hands its steps to the same Card and Conversations as our own server (tt_qwen4/serve_n300.py, convs.py):
- One request at a time (--max-num-seqs 1). The card's caches hold one text; vLLM's block tables are only its bookkeeping and are ignored here.
- vLLM's prefix cache stays off. Conversations finds what the card or host memory still holds of a prompt, so a follow-up reads only what is new although vLLM plans the whole prompt.
- Drafts: vLLM's step with a guess (verify) = Card's pass over two rows. Sampling happens here, from the 32 likeliest tokens the card returns; "device sampling" for vLLM. What that cannot do
  (penalties, structured output, top_k 0 or above 32) runs one token a step from all logits, sampled by vLLM."""
from __future__ import annotations

import os

import torch

ROWS, TRACE_MB = 23, 24


class Qwen4N300ForCausalLM:
    model_capabilities = {
        "supports_chunked_prefill": True, "prefill_next_token_ids": True, "supports_prefix_caching": False, "supports_async_decode": False,
        "supports_sample_on_device": True, "max_device_top_k": 32, "supports_device_penalties": False,
        "supports_spec_decode": True, "spec_requirements": ["device_propose"], "spec_ids_are_sampled": True,
    }

    # ---- before the card is open
    @classmethod
    def get_max_tokens_all_users(cls, *, max_model_len, **_):
        return max_model_len

    @classmethod
    def spec_plan(cls, vllm_config, max_num_seqs, requested_k):
        from vllm_tt_plugin.spec_decode import DRAFTER_STATE_INTERNAL, SpecPlan, SpecReject
        if max_num_seqs != 1:
            return SpecReject(reason=f"this port serves one request at a time (--max-num-seqs 1), not {max_num_seqs}")
        if requested_k < 1:
            return SpecReject(reason="the draft layer guesses one token", supported_k=(1,))
        return SpecPlan(effective_k=1, lanes_per_request=1, extra_bytes_per_seq=0, extra_bytes_per_token=0, accept_modes=("argmax_ids",), drafter_state=DRAFTER_STATE_INTERNAL, supports_narrow_decode=True)

    @classmethod
    def initialize_vllm_model(cls, hf_config, mesh_device, max_batch_size, max_seq_len, tt_data_parallel=1, optimizations=None):
        if max_batch_size != 1 or tt_data_parallel != 1:
            raise ValueError(f"this port serves one request at a time (--max-num-seqs 1), not {max_batch_size}")
        from tt_qwen4.convs import Conversations
        from tt_qwen4.serve_n300 import Card
        torch.set_num_threads(int(os.environ.get("Q4_THREADS", 16)))
        with torch.inference_mode(False), torch.no_grad():
            card = Card(max_seq_len, ROWS, TRACE_MB, True, dev=mesh_device)
        return cls(card, Conversations(card), hf_config.vocab_size)

    def __init__(self, card, convs, vocab, vllm_config=None, **_):
        from tt_qwen4.serve_n300 import pick
        self.card, self.convs, self.vocab, self.pick = card, convs, vocab, pick
        self.open = None                                       # a pass whose tokens are not taken yet: (its guess or None, what was chosen after its first row)
        self.none, self.rng = torch.zeros(1, 1, vocab), torch.Generator().manual_seed(int.from_bytes(os.urandom(6), "little"))
        print(f"Qwen4 on the n300: card memory {card.memory}", flush=True)

    # ---- never called: vLLM knows a text model by these three names
    def embed_input_ids(self, input_ids): raise NotImplementedError
    def forward(self, input_ids, positions, **_): raise NotImplementedError
    def compute_logits(self, hidden_states): raise NotImplementedError

    # ---- hooks with nothing to do: Card has compiled and recorded its programs, and holds the caches
    def allocate_kv_cache(self, shape, dtype, num_layers): return [None] * num_layers
    def warmup_model_prefill(self, **_): pass
    def warmup_model_decode(self, **_): pass
    def release_request(self, slot): self._take()

    def release_persistent_capture(self):
        self.card.wide.ahead.stop()

    # ---- steps
    def _take(self, n=None):
        """keep n rows of the last pass; not told how many: as vLLM counts them"""
        if self.open is not None:
            guess, first = self.open
            self.card.m.commit(n or 1 + (guess is not None and guess == first))
            self.open, self.card.guess = None, None

    def _sampler(self, sp, at):
        """-> what to read from the card, and how to choose row j's token, which takes place at + j of the text. With a seed the choice depends on seed and place only, not on the guesses."""
        if sp is None:
            return "logits", None
        t = float(sp.temperature[0])
        if t <= 0:
            return "id", lambda r, j: int(r)
        k, p, seed = int(sp.top_k[0]), float(sp.top_p[0]), sp.seed[0]
        rng = lambda j: self.rng if seed is None else torch.Generator().manual_seed((int(seed) * 1_000_003 + at + j) & (2 ** 63 - 1))
        return "top", lambda r, j: self.pick(r, t, k, p, rng(j))

    @torch.no_grad()
    def prefill_forward(self, tokens, start_pos, prompt_lens, sampling_params=None, next_token_ids=None, **_):
        assert tokens.shape[0] == 1, tokens.shape
        self._take()
        ids, last = tokens[0, : int(prompt_lens[0])].tolist(), next_token_ids is None or int(next_token_ids[0]) < 0
        if not last:                                           # a part of a longer prompt. Known text waits: only the whole prompt shows from where to go on
            from tt_qwen4.convs import common
            if any(common(t, ids) == len(ids) for t in (self.card.tokens, *(c.tokens for c in self.convs.parked))):
                return self.none
        self.convs.begin(ids)
        want, choose = self._sampler(sampling_params, len(ids)) if last else (None, None)
        if not last:
            self._read_part(ids)
            return self.none
        r = self.convs.read(ids, want)
        return r.reshape(1, 1, -1) if choose is None else torch.tensor([choose(r, 0)])

    def _read_part(self, ids):
        self.convs.read(ids, None)

    @torch.no_grad()
    def decode_forward(self, tokens, start_pos, spec_mode=None, num_valid_drafts=None, sampling_params=None, **_):
        self._take()
        card, at = self.card, int(start_pos.reshape(-1)[0])
        if at != card.pos:
            raise RuntimeError(f"vLLM is at token {at}, the card at {card.pos}")
        x, n = int(tokens[0, 0]), 0 if spec_mode is None else int(num_valid_drafts[0])
        g = int(tokens[0, 1]) if n else None
        want, choose = self._sampler(sampling_params, at + 1)
        if spec_mode is not None and choose is None:
            raise NotImplementedError("a pass with a guess needs sampling_params (sample_on_device_mode all)")
        r = card.m.verify([x, x if g is None else g], n_valid=1 + (g is not None), logits=card.LOGITS.get(want, False))
        r = r if want == "id" else r[1]
        if choose is None:
            self.open = (None, None)
            return r[0].reshape(1, 1, -1).clone()
        out = [choose(r[0], 0)]
        if g is not None and out[0] == g:
            out.append(choose(r[1], 1))
        self.open = (g, out[0])
        if spec_mode is None:
            return torch.tensor([out[0]])
        from vllm_tt_plugin.spec_decode import VerifyOutput
        return VerifyOutput(spec_mode=spec_mode, argmax_ids=torch.tensor([(out + [0])[:2]], dtype=torch.int32))

    @torch.no_grad()
    def propose_draft_tokens(self, num_drafts, committed_tokens, committed_positions, accepted_counts, hidden=None):
        from vllm_tt_plugin.spec_decode import DraftOutput
        n = int(accepted_counts[0])
        self._take(n)
        g = self.card.m.draft([int(t) for t in committed_tokens[0, :n]])
        return DraftOutput(draft_token_ids=torch.tensor([[0 if g is None else int(g)]], dtype=torch.int32), num_valid=torch.tensor([int(g is not None)], dtype=torch.int32))
