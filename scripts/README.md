# scripts

## Use

| script | what it does |
|---|---|
| `chat27.sh` | build, serve Bonsai 2.5 27B on :8080 and open the chat page (`CTX=65536` for OpenCode) |
| `openwebui.sh` | Open WebUI in front of a running server |
| `get_bonsai.sh` | download Bonsai 27B GGUF into `models/` (`2` for Bonsai 2) |
| `move_tl_internal.sh` | move the repacked `.tl` weights from an external disk to the internal SSD (faster cold start) |

## Reference and comparison

| script | what it does |
|---|---|
| `get_llama_prism.sh` | build PrismML's llama.cpp fork (KL reference, comparisons) |
| `test_server.py` | functional server checks (used by `bench/mac_27b.sh`) |
| `build_eval_data.py` | rebuild the pinned eval questions in `eval/data/` |
| `make_charts.py` | redraw `docs/img/*.svg` from the results in `bench/` |

## The first engine (llama2.c, Qwen3 safetensors)

cpurun27 started on these models; their golden tests still run (`bench/dev/mac_run.sh`).

| script | what it does |
|---|---|
| `get_models.sh` | the tiny llama2.c models and tokenizer |
| `get_qwen.sh`, `get_hf.sh` | Qwen3 0.6B / any Hugging Face safetensors model |
| `setup_py.sh` | Python env (torch, transformers) for the references below |
| `golden_qwen.py`, `eval_qwen.py` | Qwen3 reference outputs and next-token distributions |
| `compare_llama2c.sh` | greedy output must equal Karpathy's `run.c` |
