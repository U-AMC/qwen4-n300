# Checks

## Without the card
`sim/all.sh` runs every program against PyTorch on Tenstorrent's simulator (ttsim), all at the same time, and says `ALL PASSED` or what failed. One check alone: `CHIPS=2 sim/run.sh NAME n300 100 gdn2_test.py 4`, output in `log/NAME.log`; the usage is in the first
lines of each test. The simulator says nothing about speed, and tracing and the link between the chips do not work in it: the two chips' results are added on the host there.

It needs a folder `$Q4SIM` (default `~/llm-serve/q4sim`) with `venv/` (Python 3.10, `ttnn` 0.84.0, torch), `sim/v1.19.0/libttsim_wh.so` and `libttsim_wh_x2.so`, and `cache/`. `layer_test.py` also needs random weights and a reference there: `gen_rand.py 0` to `3`,
then `model_test.py ref 0 8 4 4 -`. To compare with the unchanged original (`orig`), clone it at commit 1e1e122 into `ref/p100a`.

## On the card
| what | command |
|---|---|
| everything through vLLM, about 6 minutes: long texts, all API features, benchmark, three ways of stopping | `vllm/tests/all.sh 8012` |
| the whole context, about 15 minutes | `vllm/tests/up.sh 8012`, then `python vllm/tests/long.py http://127.0.0.1:8012 245000 end` |
| speed by kind of text, any server | `python vllm/tests/speed.py URL` |
| our own server: API, speed, recall up to MAX tokens | `KINDS=1 END=1 tests/api_next.sh 8011 245760` |
| two versions against each other | `tests/ab_serve.sh NAME FOLDER CMD...` |
| single tests while the server is off | `tests/card_go.sh SECONDS PATTERN "NAME tests/x.py args" ...` |
| borrow the card from our own server and give it back | `tests/card_session.sh MINUTES "NAME tests/x.py args" ...` |

Card jobs run detached and without a time limit: stopping one in the middle can wedge the card. `long.py` and `template_test.py` want the environment of the server (`source config.sh; card_env`).

| kind | scripts in `tests/` |
|---|---|
| programs against PyTorch | `moe`, `moes`, `hc`, `hcs`, `gdn`, `gdns`, `gdn2`, `attn`, `attnw`, `attn2`, `qsa`, `route`, `outs`, `head`, `ple` (`_test.py`) |
| whole layers and model | `layer_test`, `model_test`, `card_model`, `card_state`, `pos_probe` |
| logic without hardware | `convs_test`, `ahead_test`, `pick_test`, `fake_api` (our API without a card, for testing clients) |
| against the original model | `card_gen` + `check_ref`, `card_probe` + `ref_top`, `ref_where`, `where_card`, `mixed` + `ref_sampled`. `check_ref` and `ref_*` need the first server's environment, only on the server |
| prompt reader and drafts | `read_test`, `card_readers`, `card_pair`, `pair_logits`, `mtp_dump` + `mtp_accept`, `draft_card`, `draft_state` |
| recall and endurance | `needles`, `card_long`, `soak`, `stress`, `cast_stress` (provokes the multicast fault, the card then needs a reset), `on_hang.sh` |
| times | `few_time`, `pair_time`, `head_time`, `hcs_time`, `round_time`, `read_prof`, `part_prof`, `wide_prof`, `hcx_prof`, `card_prof`, `card_speed`, `host_prof`, `kinds` |
| hardware behaviour | `slip_test`, `mm_rate`, `sigmoid_test`, `l1_list` |
