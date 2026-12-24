# Qwen4-35B-A3B on a Tenstorrent n300

Serves [Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) from one n300 card (two Wormhole chips, 24 GB together) through **vLLM**, with an OpenAI and Anthropic style API:

| | |
|---|---|
| answer speed | **70 tokens/s** (59-82 depending on the text; 76 behind our own small server) |
| context | 245,760 tokens |
| reading a prompt | about 3 ms a token; a follow-up question reads only what is new |
| same token as the original model, given the same text | 95.7 % of 483 positions (with drafts), 96.2 % (without) |
| works | chat, streaming, reasoning, tool calls, JSON by schema, penalties, seeds, vLLM's metrics and benchmark |
| one at a time | requests queue; the card holds one text |

## Use it
On the machine with the card ([docs/SETUP.md](docs/SETUP.md) says what has to be there):
```
./chat.sh          # chat in the terminal; starts the server when needed
./serve.sh         # only the server: about 50 s, then http://127.0.0.1:8000/v1, model name qwen4-35b-a3b
./stop.sh          # stop it and free the card. Never kill -9 it: that can wedge the card
```
From another machine: `ssh -t USER@SERVER llm-serve/qwen4-n300/chat.sh`. For programs there, open a tunnel, `ssh -N -L 8000:127.0.0.1:8000 USER@SERVER`, and use `http://127.0.0.1:8000/v1`.
In a browser only `/docs` shows a page; `/` and `/v1` answer `Not Found`. The server listens on this machine only; `HOST=0.0.0.0` opens it to the network **without any password** unless you add `--api-key`.

- Settings: `PORT`, `HOST`, `CTX`, `DRAFTS=off` (about 50 tokens/s; allows `logprobs`). Other arguments go to `vllm serve`.
- Reasoning is off unless a request asks for it: `"reasoning_effort": "low"`, or `"chat_template_kwargs": {"enable_thinking": true, "reasoning_effort": "low"}`.
- `own-server/serve.sh`, `stop.sh`, `chat.sh` (port 8010): the same model without vLLM, 76 tokens/s. Only one of the two can have the card.

## How it works, in short
```
client -> vLLM (API, queue, parsers) -> vllm/bundles/qwen4-n300 (adapter) -> port/tt_qwen4 (Card, Conversations) -> own kernels on both chips
```
1. **Both chips carry every layer.** Experts are split 128 + 128, attention and recurrent heads half and half; one sum between the chips per layer.
2. **Weights in 4 and 8 bits**, chosen per part, so that model and cache fit in 2 x 12.85 GB. The 20 GB n-gram table stays in the computer's memory or on its disk.
3. **Own kernels instead of ttnn operations**: a whole layer is a few programs, replayed from a recorded trace.
4. **Drafts**: the model's own draft layer guesses the next token; the next pass checks the guess and computes one more. 1.4 to 1.9 tokens a pass, chosen by the main model only.
5. **Prompts 23 tokens at a time**, while the computer prepares the next passes; conversations stay on the card or are parked in memory.
6. **vLLM on top** through Tenstorrent's `vllm-tt-plugin`; its speculative decoding drives the drafts.

The whole story, with what each step brought: **[docs/APPROACH.md](docs/APPROACH.md)**.

## What is where
| | |
|---|---|
| `serve.sh`, `stop.sh`, `chat.sh`, `chat.py`, `config.sh` | the main way in; `config.sh` holds the shared paths |
| `vllm/` | the vLLM adapter, the model description it needs, its tests |
| `port/tt_qwen4/` | the model on the card: `fast.py` (passes), `k*.py` + `kernels/` (programs), `serve_n300.py` (`Card`, own server), `convs.py` (conversations), `api.py` |
| `port/ref/` | the original model in float32, for checks |
| `own-server/` | start and stop scripts of the server without vLLM |
| `tests/`, `sim/` | checks and measurements, on the card and on Tenstorrent's simulator: [docs/TESTING.md](docs/TESTING.md) |
| `docs/` | [APPROACH](docs/APPROACH.md), [INTERNALS](docs/INTERNALS.md) (each program), [RESULTS](docs/RESULTS.md) (all measurements), [SETUP](docs/SETUP.md), [TESTING](docs/TESTING.md), `n300.html` (illustrated explainer of card and port; before vLLM) |

## State
The numbers above were measured on the card on 2026-12-22 and 23. On 2026-12-24 the same code was put in order here: unused files left out, folders renamed, start scripts made independent of the place. In this form it passes all 28 simulator checks
(`sim/all.sh`) and a dry run of the start scripts, but **it has not run on the card yet**; the first thing to do there is `vllm/tests/all.sh 8012`.

## Known limits
- Sampled Korean answers contain foreign scraps ("아름iabilityda요"), about one in 120 tokens at temperature 1.0. The original model code with the same 4-bit experts rates them as likely, so it is the model or its 4-bit experts, not the port. Lower temperature helps.
- One code hidden in a 12,000-token test text is answered wrong, with and without vLLM, and right when the text is shorter. Not compared with the original model. The other recall test found 182 of 182 notes up to 245,000 tokens.
- With drafts on, vLLM refuses `logprobs`, `min_p` and `logit_bias`.
- 1M tokens, the model's own limit, does not fit on the card.

## Licence and origin
Apache-2.0. The model code is a rework of [tt-qwen4-35b-a3b-p100a](https://github.com/SunandBean/tt-qwen4-35b-a3b-p100a) (one Blackhole card, commit 1e1e122) for the two Wormhole chips of the n300; see `NOTICE` and `THIRD-PARTY.md`. No weights are included.

Thanks to @changh95 for providing n300 card for development. 
