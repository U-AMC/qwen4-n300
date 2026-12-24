"""The model folder that vLLM is pointed at: config, tokenizer and chat template, no weights (the adapter loads those itself). usage: make_model.py CHECKPOINT OUT
vLLM 0.34 and transformers 5.16 do not know qwen4_moe, so the config describes the text model with the plain "qwen3" type and an architecture name of our own."""
import sys, os, json, shutil
src, out = sys.argv[1:3]; os.makedirs(out, exist_ok=True); c = json.load(open(f"{src}/config.json")); t = c["text_config"]
keep = {k: t[k] for k in ("hidden_size", "num_hidden_layers", "num_attention_heads", "num_key_value_heads", "head_dim", "vocab_size", "max_position_embeddings", "rms_norm_eps", "hidden_act", "attention_bias", "bos_token_id", "initializer_range")}
json.dump({"architectures": ["TTQwen4N300ForCausalLM"], "model_type": "qwen3", **keep, "intermediate_size": t["moe_intermediate_size"], "eos_token_id": [248046, 248044], "tie_word_embeddings": False, "dtype": "bfloat16",
           "_comment": "Qwen4-35B-A3B on the n300: only sizes for vLLM, see qwen4_n300_vllm.py"}, open(f"{out}/config.json", "w"), indent=1)
for f in os.listdir(f"{src}/tokenizer-compat"): shutil.copy(f"{src}/tokenizer-compat/{f}", out)
shutil.copy(f"{src}/generation_config.json", out); print(sorted(os.listdir(out)))
