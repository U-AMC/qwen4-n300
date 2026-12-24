# What the machine with the card needs

This repository holds code only. `config.sh` looks for the rest in `$LLM_SERVE` (default `~/llm-serve`).

| what | where | version used |
|---|---|---|
| n300, driver and firmware | - | `ttnn` opens it as a 1x2 mesh, 8x8 cores a chip |
| Python environment, switched on by `env.sh` | `$LLM_SERVE/env.sh`, `env/` | Python 3.12, `ttnn` 0.84.0 (wheel, needs SFPI 8.4.0), `vllm` 0.34.0, `transformers` 5.16.1, torch, numpy, safetensors, tiktoken |
| Tenstorrent's vLLM plugin | `$LLM_SERVE/vllm-tt-plugin`, installed editable | 0.34.0, commit c548b93, unchanged |
| dense weights, config, tokenizer | `$LLM_SERVE/ext/lottolabs/hf` (`Q4_WEIGHTS`) | the official values, from Lottolabs' bundle |
| n-gram table in int8, 20 GB | `$LLM_SERVE/ext/lottolabs/ple_int8` | same bundle |
| experts in 4 bits, 17 GB | `$LLM_SERVE/q4/cache/experts_ec32` | same bundle, rearranged: 32 experts a file, for two chips. Uploaded to [Marimo380/Qwen4-35B-A3B-n300](https://huggingface.co/Marimo380/Qwen4-35B-A3B-n300) (private) |
| experts of the draft layer, 0.45 GB | `$LLM_SERVE/q4/cache/experts_mtp` | made by the first start from the dense weights |
| card lock | `~/ttxla/run/device.lock` (`N300_LOCK`) | any file; its folder must exist |

About 60 GB of computer memory was available; the n-gram table is read through the disk cache, and parked conversations take up to 19 GB.

**The Hugging Face repository holds the first version** (December 15: about 5 tokens/s, 2,048 tokens of context) and the rearranged experts. Its experts are the ones this port loads; its code is not. Its `install.sh` also fetches the dense weights and the n-gram table from Lottolabs.

**Not in this repository yet:** the script that rearranges the expert files, and `env.sh`. Both exist only on the server.

## First start
```
git clone git@github.com:U-AMC/qwen4-n300.git ~/llm-serve/qwen4-n300 && cd ~/llm-serve/qwen4-n300
./serve.sh        # makes vllm/model/ (config, tokenizer, chat template) once, then loads: about 50 s; the very first time longer, because the kernels are compiled
```

## If the card does not open
A process killed while it had the card can leave the link between the chips stuck ("Timed out waiting for ETH heartbeat"). `~/.tenstorrent-venv/bin/tt-smi -r 0` resets the card. After an unclean end the next start may log
`Read unexpected run_mailbox value` once and work normally.
