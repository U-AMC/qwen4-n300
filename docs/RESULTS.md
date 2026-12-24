# Measurements

All on one n300 with real weights, 2026-12-22 and 23. Scripts are in `tests/` unless another folder is named.

## The model on the card, by version (our own server)
| | first server | 16K version | 128K version | without drafts | now, with drafts (2026-12-23 evening) |
|---|---|---|---|---|---|
| answer speed, short text | 4.7-4.9 tokens/s | 15.4 | 18.7 | 48 | 75.7 over six kinds of text (table below); `--drafts off` 58.2 |
| answer speed, long text | - | 12.1 at 12K tokens | 16.4 at 130K | 41 at 16K, 39.5 at 131K, 37.8 at 245K | 63 at 16K, 57 at 131K, 55 at 245K (`needles.py`, short answers; the version before in the same test 42, 40, 39) |
| prompt reading (23 rows a pass) | 18-38 ms a token | 7.6 ms at 12K | 4.4-5.1 ms | 2.9 ms at 16K, 3.2 at 131K, 3.6 at 245K | the same |
| context | 2,048 | 16,384 | 131,072 | 245,760 (12.52 of 12.83 GB a chip) | 245,760 (12.78 of 12.85 GB, largest free piece 34 MB) |
| same token as the host reference, 480 tokens | 97.5 % | 96.7 % | 97.3 % | 97.3 % | 95.7 % (462 of 483), drafts off 96.2 % (462 of 480) |

| tokens/s, 300 tokens (`tests/kinds.py`) | code | maths | story | explanation | Korean essay | Korean advice | all |
|---|---|---|---|---|---|---|---|
| usual sampling (tokens a pass) | 86.8 (1.94) | 87.6 (1.93) | 71.1 (1.55) | 74.1 (1.64) | 63.8 (1.39) | 76.3 (1.67) | 75.7 |
| greedy | 86.2 | 88.3 | 75.7 | 76.9 | 70.6 | 74.2 | 78.1 |
| drafts off | 58.3 | 57.9 | 58.6 | 58.5 | 57.9 | 57.9 | 58.2 |

- With drafts one token of the 483 was not among the reference's five best (6.2 behind its first). Not a fault of the pass: the prompt reader has that token 2nd too, and so has the reference itself in its
  usual, coarser setting (15.80 against 20.77 for the same token, `tests/ref_where.py`, `tests/where_card.py`). Accuracy of a two-row pass against the reader: rms 0.36, a one-row pass 0.34 (`tests/pair_logits.py`).
- Conversations with drafts (`tests/draft_state.py 16384`): going on, coming back after another conversation, and rewinding give the next prompt the same logits bit for bit, whether the last guess was
  kept or not. After coming back the draft layer starts empty, so an answer can take other two-row steps and differ where rounding decides.
- **Known weakness, not from the drafts: sampled Korean answers contain foreign scraps** ("아름iabilityda요"), about one in 110-140 tokens at the default temperature 1.0 (`tests/mixed.py`, 12 answers a
  setting: 21 with drafts, 17 in the version before; at 0.3: 6 and 9). At 0.7 and 0.3 one answer each fell into a repeat with drafts, none in the version before. The original model code with the same
  4-bit experts gives those tokens real probability too (99.1 % of all sampled tokens are among those it would sample, the version before 98.4 %) and goes on with the repeats
  (`tests/ref_sampled.py`). So it is the model or its 4-bit experts; which of the two is not known. Finer experts: see [APPROACH](APPROACH.md), what could come next, 4.
- Endurance (`tests/soak.py 245760 6000 12 400`): 35 rounds, 9,135 reader and 7,945 answer passes, no hang, every round the same bits.

- Recall (`tests/needles.py`, a plain building log): 182 of 182 notes, 14 at each of 13 lengths from 4K to 245K tokens (before the drafts 181, one was refused); writes up to the last token of the context (`needles.py ... end`). Harder texts are not tested.
- A token without drafts: 17.2 ms in all. One program, in microseconds (`tests/few_time.py 1`): fused step 44, with picking the experts 59, experts
  49-112 (3 to 9 on the chip), output projection 28, packed parts to the other chip 10.
- New reader against the old one (`tests/card_pair.py`), 10,948 positions of real text: surprise at the real next token +0.0007 +- 0.0017, same first choice 96.5 %. Working
  ahead gives the same bits as waiting for every pass (`tests/read_test.py`). Times of the parts: `tests/read_prof.py`, `wide_prof.py`, `hcx_prof.py`.
- Same route, same bits: traced = untraced, and four runs in a row are identical (`tests/card_model.py`); also after a rewind (`tests/card_state.py`).
- Two routes with other rounding differ at sensitive positions: at position 63 of the reference prompt the original says `<|endoftext|>` (66 %), the card "0". The
  error follows the same curve through the layers on the old and the new kernels (`tests/pos_probe.py CTX 63`; packed and plain sums 0.4 % apart). `observe=` takes another route.

## Through vLLM
| tokens/s, 200 tokens, usual sampling (`vllm/tests/speed.py`) | code | maths | story | explanation | Korean essay | Korean advice | all |
|---|---|---|---|---|---|---|---|
| vLLM | 81.4 | 82.2 | 64.8 | 71.8 | 58.9 | 68.4 | 70.2 |
| own server | 85.9 | 86.5 | 70.9 | 74.8 | 64.0 | 76.3 | 75.6 |

- One request at a time; others wait in vLLM's queue. vLLM's prefix cache and its block tables are not used: `Conversations` finds what the card still holds, so follow-ups are fast although vLLM's log shows the whole prompt as read.
- Drafts run as vLLM's speculative decoding with a model-owned drafter, one guess a step. Tokens are chosen in the adapter from the 32 likeliest (temperature, top_k up to 32, top_p, seed). Penalties and JSON schemas work, one token a step.
  With drafts vLLM refuses `logprobs`, `min_p` and `logit_bias`; `DRAFTS=off` allows logprobs (checked).
- **Never lower `VLLM_WORKER_SHUTDOWN_TIMEOUT_SECONDS` in serve.sh.** By default vLLM kills its engine (kill -9) right after asking it to end, while it is closing the card. Stopping in the middle of an answer, of reading and idle: 3-4 s, card closed properly.
- Measured: 70.2 tokens/s over the six kinds of text (own server 75.6 in the same test), drafts off 49.8 (own server 58.2): vLLM's own work between two steps, while the card waits. `vllm bench serve`, 1,000 random tokens in, 200 out: 12.0 ms a token, first token after 3.8 s.
  Greedy answers: 8 of 8 identical to our own server's. Chat encoding identical to the checkpoint's own encoder in 40 of 40 cases (`vllm/tests/template_test.py`).
- One planted code (door 80 in the 12,000-token text of `vllm/tests/long.py`) is answered wrong by both servers, and right when the text ends at 2,600 tokens. Not compared with the original model.
- Whole context: 245,000 tokens read in 775 s (3.16 ms a token), codes found at the start, a third, the middle and the end (4 of 4), later questions about it answered after 4.2 s, after another conversation 2.1 s; writes up to token 245,760.

## Our own server
- `own-server/chat.sh` chats in the terminal and starts the server when needed; `own-server/serve.sh` / `stop.sh` start and stop it (port 8010, local only;
  log `~/llm-serve/logs/q4n300.log`). Never `kill -9` it: that wedges the card's Ethernet link.
- API (`port/tt_qwen4/api.py`): /v1/chat/completions, /v1/completions, /v1/responses, /v1/messages, tools, streaming; /health.
  Without other values in the request: reasoning off, temperature 1.0, top p 0.95, top k 20 (the checkpoint's own), 4,096 tokens.
- One request at a time, others wait. `convs.py` keeps the conversation on the card and up to 5 more in host memory (at most 19 GB; saving one takes about 1.4 s); a new prompt reads only
  what is new. With reasoning on, the template drops earlier reasoning, so the last answer is read again (about 3 ms a token).
- Changing the reasoning effort changes the first line of the prompt, so the whole conversation is read again once.
- Tests: `tests/convs_test.py SEED ROUNDS` (conversation logic, no hardware), `tests/serve_client.py URL basic follow think switch leave tools
  long` and `tests/needles.py URL MAX_TOKENS [LENGTH ... | end]` (a running server), `tests/card_state.py`, `tests/card_probe.py` + `tests/ref_top.py` (first token against the original model).
