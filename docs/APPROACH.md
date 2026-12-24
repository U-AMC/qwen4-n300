# How Qwen4-35B-A3B came to run on the n300

## The problem
Qwen4-35B-A3B has 40 layers: 30 recurrent ones (Gated DeltaNet) and 10 with attention. Every layer has 256 experts, of which 8 are used per token, and passes four parallel streams on (hyper-connections). One layer adds
rows from a 20 GB table of word sequences (n-grams), and attention looks only at the 512 most relevant blocks of 4 tokens. No Tenstorrent software served it on Wormhole chips: the ports that existed were for Blackhole.

An n300 has two Wormhole chips. Each has 64 usable cores with 1.5 MB of fast memory, and 12.85 GB of slower memory. The two are linked, but every exchange costs time. So three things decide the speed: how many bytes a token has to
read from the slow memory, how many separate programs are started, and how often the chips have to talk.

## The steps
| date (2026) | step | tokens/s | context |
|---|---|---|---|
| Dec 15 | **First version.** Prompt computed on the host by the original code, answers on the card with ttnn's ready operations | 4.7 | 2,048 |
| Dec 22 | **Reworked port.** Took the best open port (tt-qwen4-35b-a3b-p100a, for Blackhole) and changed it for two Wormhole chips, first on the simulator while the server was off | 15.4 | 16,384 |
| Dec 22 | **All layers split over both chips**, sparse attention rewritten | 18.7 | 131,072 |
| Dec 22-23 | **8-bit cache format** for keys and values | 22 | 245,760 |
| Dec 23 | **One token = a few programs of our own**: each kind of layer fused into one or a few kernels | 48 | 245,760 |
| Dec 23 | **Prompt reader** with own programs for 23 tokens at a time, host working ahead; 4.7-5.9 -> about 2.9 ms a token. Freeze of the card found and fixed | 48 | 245,760 |
| Dec 23 | **Drafts**: the model's own draft layer guesses, the next pass checks | 76 | 245,760 |
| Dec 23 | **vLLM** on top, through Tenstorrent's plugin | **70** | 245,760 |

The last step costs 6 tokens/s, because the card waits while vLLM does its own work between two passes. It buys a standard server: queue, metrics, tool and reasoning parsers, JSON by schema, benchmarks.

## The ideas that mattered
**1. Read less.** Computing all 256 experts of every layer cost about 62 ms a token in memory reads alone. The routed version reads only the 8 chosen ones: each chip holds 128 experts and computes those of the 8 that it has.

**2. Fewer, bigger programs.** With ttnn's ready operations a token took many small programs, each with its own start and its own trip through the slow memory. Now a recurrent layer is one program (125 us), the hyper-connections
one, the experts one. Data stays in the cores' fast memory in between, and the whole pass is recorded once and replayed (trace).

**3. Split by head, sum once.** Each chip takes half of the heads of every layer, and the results are added over the link once per layer, packed so that only the used rows travel.

**4. Precision where it counts.** Experts in 4 bits, the shared expert and the output table in 8, recurrent state and routing in 32-bit floats (in 16 bits, near ties pick wrong experts). Wormhole's fastest multiply mode shrinks results
by 6 % without showing in the usual correlation check, so HiFi3 is used, and tests compare size as well as direction.

**5. Two tokens in one pass.** The draft layer guesses the token after the next. A pass over two rows costs little more than one row, because starting programs and reading weights is shared. The recurrent layers keep the state after one token and after
both, so dropping a wrong guess costs nothing. Every token is chosen from the main model's output; a guess only decides whether the second row can be used.

**6. Keep what was read.** The text on the card is compared with the next prompt, and reading goes on from the last common point. Other conversations are parked in the computer's memory. This is why vLLM's own prefix cache is off.

**7. An adapter, not a second port.** vLLM's plugin asks a model for "read this prompt", "check this guess", "propose the next". `Card` already did exactly that, so the adapter is one file of 140 lines, and both servers share one engine.

## How it was kept correct
- **Simulator first.** Each program is checked against the same computation in PyTorch, with random data, on Tenstorrent's simulator. It says nothing about speed, only about results.
- **Against the original on the card.** The original model gets the text the card wrote and is asked which token it would have chosen: 95.7-97.5 % the same in all versions. In all but one of the 483 places of the current version, the card's token is among the original's five best.
- **Same bits.** Traced = untraced, 35 endurance rounds identical, conversations after parking and rewinding identical, vLLM's greedy answers identical to our own server's (8 of 8).
- **Long texts.** 182 of 182 planted notes found between 4,000 and 245,000 tokens; an answer up to the last token of the context.
- **When an answer looked wrong, the original was asked first.** Twice the "error" was the original's own answer.

## What went wrong, and what it taught
- **The card froze once in about 60,000 passes.** Wormhole's network can hang for good if a core sends to many others while its previous such message is still on the way. Provoked on purpose, the old way froze after 345,000 messages; the new way
  (`kernels/cast.hpp`) sent 22 million. Every multicast goes through that file now.
- **vLLM kills its engine the moment it is told to stop** (kill -9, no waiting time by default), in the middle of closing the card. `serve.sh` gives it 100 s; it needs 3-4.
- **Closing a terminal ended the server** and left the card open. `serve.sh` now goes to the background by itself.
- **Good scores can hide bad text.** Greedy scores and note finding looked fine while sampled Korean answers contained foreign scraps. Read real answers, in every language that matters, before calling a version good.
- **Collecting cores must not stand in one row.** Moving nine of them onto a diagonal took one program from 128 to 89 us.
- **Small host costs add up.** Tiny PyTorch calls woke 16 threads each time, 0.4 ms apiece, nine times a pass.

## What could come next
1. Still faster prompt reading: a 23-row pass takes 59 ms. Not merged yet: recurrent layers (0.39 ms x 30), the front part of the attention layers (about 0.6 ms x 10), router (0.11 ms x 40).
2. Faster answers: a round is 17.7 ms pass + 2.8 ms draft + about 1.2 ms host. Left: the front of the n-gram layer (0.6 ms) and of the draft pass (0.65 ms), both still ttnn operations; the prompt's
   last cells for the draft layer (+2 % tokens a round).
3. 1M tokens (the model's limit): the K/V cache does not fit on the card. K/V in host memory, block keys on the card, the chosen blocks fetched for each
   attention layer. This cuts the trace into pieces around 10 attention layers; reading 1M tokens takes roughly 1.2 hours (extrapolated) at today's speed, before the transfers.
4. Korean answers with foreign scraps (above), or if harder long texts show refusals or misses: the original's a15k64 expert format (about 0.55 GB a chip more; needs the BF16 weights, about 70 GB to download).
5. Closing the gap between vLLM and our own server: start the next pass right after the guess, before vLLM asks for it.
