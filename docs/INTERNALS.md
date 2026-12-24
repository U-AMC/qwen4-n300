# How the port works

Paths are relative to `port/tt_qwen4/`. The original is [tt-qwen4-35b-a3b-p100a](https://github.com/SunandBean/tt-qwen4-35b-a3b-p100a) (Apache-2.0, commit 1e1e122) for one Blackhole card; the tables say what is different here.

## Changed for the n300
| file | change |
|---|---|
| fast.py | layers split over the chips by head: GDN value heads 16 + 16, one K/V head with its 8 query heads a chip; one cross-chip sum per layer |
| kqsa.py, kernels/qsag | attention past 2,048 tokens: scoring and choosing blocks in one program on all cores, one read per block |
| kkv.py, kernels/kvw | K/V cache with one page per block of 4 positions |
| kgdn.py, kernels/gdn_core, gdn_hist.cpp | per-chip heads and decay constants; 32 circular buffers a core instead of 37 |
| moe_n300.py, kmoe.py, kernels/route_*.cpp | experts split 128 a chip, only routed ones computed, HiFi3 instead of HiFi2, shared expert in BFP8 |
| khc.py, kernels/hcr, kernels/hcw | 64 output columns also on 32 cores, if fewer than 64 are available |
| mesh.py, model.py | two-chip loading, cross-chip sum, picking the token on the card |
| kkv.py, kernels/kvw | K/V past the first 2,080 positions only in an 8-bit page format (240K context) |

### One token at a time: every layer as a few programs of our own
Used for answers without drafts (T = 1); `HcStep` and `MoeStep` with drafts too. Prompts go through the 23-row reader below; both share weights and state.
| program | does | old route again with |
|---|---|---|
| khc.py `HcStep`, kernels/hcs | hyper-connections: write + read in one step; leaves x on all cores and picks the experts | `Q4_HCS=0` |
| kmoes.py `MoeStep`, kernels/moes | the chosen experts and the shared one | `Q4_MOES=0` |
| kgdns.py `GdnStep`, kernels/gdns | a whole recurrent layer, state and history included | `Q4_GDNS=0` |
| kattn.py `AttnStep`, kernels/attn_in, attn_out | an attention layer: projections, norms, rotary, caches; then attention, gate, output (scoring in between: kqsa.py) | `Q4_ATTNS=0` |
| kouts.py, kernels/outs, packed.hpp | output projection; only the rows in use go to the other chip | `Q4_OUTS=0` |

`GdnStep` moves the recurrent state on inside the pass: every one-token pass must be followed by `commit(1)` (`verify` checks this). To run a token again,
restore the state first (`state_n300.py`).

### Answers with drafts: a token and a guess for the next one in one pass (since 2026-12-23 evening; `--drafts off` or `DRAFTS=off ./serve.sh` = one token a pass)
The checkpoint's MTP block (`mtp.*`, one more attention layer with its own 256 experts) guesses the token after the next one; the next pass reads the newest token and the guess
together. Every token is still chosen from the model's own output for its place (greedy or sampled): the guess only decides whether the second row can be used. Guesses right: see below.
| program | does |
|---|---|
| kgdn2.py `GdnPair`, kernels/gdn2 | a recurrent layer for 2 rows, 147 us (one row 125). Keeps the state after one token AND after both; the next pass is told which counts, so taking a guess back costs nothing |
| kattn2.py `AttnPair`, kernels/attn2_in, attn2_out | an attention layer for 2 rows, each with its own choice of blocks; also the draft layer itself (`draft=True`) |
| kple.py `PleConv`, kernels/ple2 | end of the n-gram layer; its history needs no commit either |
| khead.py `HeadStep`, kernels/head | the output table (270 MB a chip) at 180 GB/s, 1.5 ms (was 3.9 + 0.5), and the 32 likeliest tokens of a row, so sampling does not fetch 250,000 logits. Also used with drafts off. `Q4_HEADS=0` |
| fast.py `seg_draft`, `draft()`, `settle()` | the draft pass, 2.8 ms; `settle` puts the state where the prompt reader and the copies to the host expect it |

- The draft layer sees the last 2,080 cells of the answers (cell = residual at a position + the token after it), nothing of the prompts: 1.785 tokens a round instead of 1.836 (greedy), 1.720 instead
  of 1.748 (sampled), see `tests/mtp_accept.py`. Its experts are the official values rounded to 4 bits (`$LLM_SERVE/q4/cache/experts_mtp`, made at the first start, 0.45 GB), which costs nothing.
- More than one guess a round brings no more here: the second is right 50 % of the time, and each row costs time.
- The host prepares the next pass while the card drafts. Tiny torch calls (`cos`) woke 16 threads, 0.4 ms each, nine a round: numpy now. Table rows are asked from the disk all at once (`want`).
- A pass with drafts needs room for two tokens: 245,759 tokens fit instead of 245,760.

### Prompts, 23 tokens at a time (since 2026-12-23)
| program | does | old route again with |
|---|---|---|
| khcx.py `HcWide`, kernels/hcx | hyper-connections: a write and the next read as one program, 89 us (was 242) | `Q4_HCX=0` |
| kmoew.py `MoeWide`, kernels/moew | the routed experts as one program, 0.47-0.64 ms a layer (was 0.85-1.13) | `Q4_MOEW=0` |
| kattnw.py `AttnWide`, kernels/attn_wide | sparse attention: choice of the blocks, keys, values, gate, 0.44 ms (was about 1.0). `Q4_AWFID` = fidelity, HiFi3 | `Q4_ATTNW=0` |
| ahead.py `Ahead` | 8 threads prepare the embedding and n-gram rows of the next passes; the card gets up to 2 passes ahead of the host's checks | - |

The output head runs only for the last pass of a prompt. Recurrent layers, router, and the projections and caches of the attention layers still use the older route.

- Where many cores send to a few, those few must not stand in one row: moving the nine collecting cores of `HcWide` from the top row to a diagonal took it from 128 to 89 us.
- Wormhole's matrix engine now and then misses by a power of two when it sums in fp32 (tt-metal issue #38306). `ttnn.matmul` itself: 13 of 50 million results at HiFi4,
  none of 50 million at HiFi3 (`tests/slip_test.py`). `AttnWide` and `HcWide` use HiFi3; it is rarer, not impossible. Rounding is otherwise the same.

On both chips in full: hyper-connections (a split would need two sums a read and gain nothing), router, n-gram block, indexer and block keys.

Left out of this repository because nothing here uses it: the original's server, prefix cache, profiling and weight download (`server.py`, `engine.py`, `prefix.py`, `sessions.py`, `spec.py`, `wsource.py`, ...). They are in the original repository.

## Things the hardware taught us
- The worker grid is 8x8 = 64 cores (ttnn 0.84.0 default), not 56. The traces need 14.3 MB of the 24 (`--trace-mb`).
- The shared expert is BFP8: plain BFP4 put 5-6 % error on the MoE output. The output table is split over the chips.
- all_reduce rounds (5e-3), all_gather + add does not. ttnn 0.84.0 ignores num_links and topology.
- ttnn opens the card even for conversions on the host: use plain torch in scripts that must not touch it.
- **Multicasts only through `kernels/cast.hpp`** (one linked transaction, started when everything before it is acknowledged, from writer kernels on NoC 1). Wormhole can lose part of a
  multicast and hang its network for good when another one is still on its path (tt-isa-documentation, WormholeB0/NoC/MemoryMap.md, `NOC_CMD_PATH_RESERVE`), and
  `noc_async_write_multicast` splits more than 8 KB into several. On 2026-12-23 the prompt reader froze the card once in about 60,000 passes. Provoked directly (`tests/cast_stress.py`): the old
  way froze after 345,000 multicasts of 128 KB (7 s), `cast.hpp` sent 22 million without. All versions before 2026-12-23 06:20 send the old way (they are not in this repository).
  `tests/soak.py` = endurance test, `tests/stress.py` = one program over and over, `tests/on_hang.sh` = what hangs (needs `~/llm-serve/triage_env`).
- After such a hang the server reacts to no signal: only then `kill -9` it, and reset the card (`~/.tenstorrent-venv/bin/tt-smi -r 0`).
- Never stop a job while the link is on: it wedges an Ethernet core and the card needs `tt-smi -r 0`.
