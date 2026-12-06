# bench

Run from anywhere; each script moves to the repo root itself. Models go in `models/`
(`bash scripts/get_bonsai.sh`, or `target/release/cpurun27 pull 27b` and a symlink).

## Checks and the numbers in the main README

| script | what it does |
|---|---|
| `ab.py` | neutral speed measurement: one version (`ab.py HEAD`), two against each other (`ab.py v0.2.0 HEAD`), or the machine's own spread (`ab.py HEAD HEAD`); fixed prompts from the public eval sets, alternating order, every run kept, verdict only when all 6 rounds agree; waits until you are not using the Mac and reruns any run you disturbed → `ab/` |
| `mac_27b.sh` | tokenizer and KL against llama.cpp, generation, server tests (needs `scripts/get_llama_prism.sh`) |
| `mac_spec_server.sh` | server with speculation (MTP) on vs off: identical replies, speedup |
| `mac_parallel.sh` | several requests at once: identical replies, total speed, an agent's side request (`parallel.py`, `agent_side.py`) |
| `mac_long_decode.sh` | decode speed at a 12K-token context |
| `mac_compare.sh` | the same model on cpurun27, llama.cpp CPU/GPU and MLX (`ONLY=mlx` after `mlx/setup.sh`) → `compare/` |
| `mac_eval.sh` | accuracy and speed of the three setups in the README → `eval/` |
| `mac_models.sh` | speed and memory of every Bonsai size and other 4-bit models → `models/` |
| `mac_vs_llama.sh` | the first comparison with PrismML's llama.cpp (CPU and Metal GPU) |
| `race/` | the side-by-side recordings: `record.py` per engine, then `render.mjs` |

`compare/`, `eval/`, `models/` hold the results the README charts are drawn from
(`python3 scripts/make_charts.py`).

## dev/: experiments from the development

One-off measurements behind decisions in [docs/DEVLOG.md](../docs/DEVLOG.md). They still run,
but are not needed to use or check cpurun27.

| script | question it answered |
|---|---|
| `dev/mac_run.sh` | first build-verify-benchmark run (llama2.c and Qwen3 golden tests) |
| `dev/threads.sh` | thread sweep on the small llama2.c model (`dev/results-*.md`) |
| `dev/mac_probe.sh` | what limits decode: cores, DRAM bandwidth, fork-join cost |
| `dev/mac_spin.sh` | spinning worker pool vs rayon |
| `dev/mac_pf.sh` | software prefetch in the decode kernel |
| `dev/mac_prefill.sh` | prefill: table kernel vs SMMLA GEMM |
| `dev/mac_long.sh` | long-prompt prefill time split and recall |
| `dev/mac_kv.sh` | int8 vs f16 K/V cache |
| `dev/mac_spec.sh` | speculation cost per step and speedup by k |
| `dev/mac_state.sh` | prompt states on disk |
