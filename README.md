# cpurun27

Run a **27B** language model on the **CPU of a Mac**: no GPU, about **7 GB of RAM**.

cpurun27 is a small inference engine in Rust for [Ternary Bonsai 27B](https://huggingface.co/prism-ml/Ternary-Bonsai-2.5-27B-GGUF)
(PrismML's ternary build of Qwen3.8-27B: weights in {−1, 0, +1}, 1.76 bits per weight, 5.9 GB).
It gives the same answers as llama.cpp on the same model file, with an OpenAI-compatible server, a
chat page, tool calls, thinking mode and a prompt cache on disk.

Measured on one Mac (Apple M6, 24 GB), Bonsai 27B, CPU only:

| | cpurun27 (CPU) | llama.cpp (CPU) | llama.cpp (Metal GPU) |
|---|---|---|---|
| peak RAM | **6.7 GB** | 8.6 GB | 11.9 GB |
| decode | 12–15 tok/s | 4.5 tok/s | 15.0 tok/s |
| decode, code tasks with MTP speculation | up to **1.5x** faster | | |
| prefill | 45–50 tok/s | 29 tok/s | 180–210 tok/s |
| same answers as llama.cpp (GSM8K, Thai O-NET, tool calls) | yes | | |

- **Quality:** next-token distributions match llama.cpp: KL 0.0007–0.0009, top-1 agreement 99.6–100%.
  Eval (temperature 0, thinking off): GSM8K 94%, MMLU 82%, Thai O-NET 58%, tool calls 24/24
  (see [Results](#results-same-memory-budget-cpu-only)).
- **8 GB Macs:** the engine was built to fit in 8 GB. The numbers above are from a 24 GB machine and it
  has not been tested on an 8 GB Mac yet.
- llama.cpp numbers are from PrismML's fork, which has the ternary kernels, on the same machine and file.

## Quick start

```bash
# Rust (once): curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh
git clone https://github.com/RiwRiwara/cpurun27 && cd cpurun27
bash scripts/get_bonsai.sh            # Bonsai 2.5 27B with its MTP head, 6.2 GB, checked by sha256
bash scripts/chat27.sh                # builds, serves on http://127.0.0.1:8080 and opens the chat page
```

The first start repacks the weights into `models/<model>.tl` (~6 GB, about 40 s). Later starts take
seconds.

Any OpenAI client works against `http://127.0.0.1:8080/v1` with any API key:

```bash
curl -s localhost:8080/v1/chat/completions -H 'content-type: application/json' \
  -d '{"messages":[{"role":"user","content":"What is Bangkok known for? Three short points."}],"temperature":0}'
```

Also tested with [Open WebUI](scripts/openwebui.sh) and [Continue](docs/continue-config.yaml).

## What is in it

- **Ternary kernels for Apple Silicon (NEON):** a table-lookup kernel for decode (BitNet-style: three
  weights → one of 14 codes, `tbl` looks up 16 rows at once) and an int8 SMMLA GEMM for prompt processing.
- **Qwen3.5/3.8 hybrid model:** 48 Gated DeltaNet layers + 16 gated attention layers, with PrismML's
  Hadamard-rotated weights.
- **Speculative decoding with the MTP head:** the model's own next-token head drafts 1–4 tokens and the
  main model checks them in one batch. The output is exactly the plain greedy output. The number of
  drafts adapts to how often they are accepted. Code rewrite: 96% accepted, 1.53x; thinking 1.2x.
- **Long context:** int8 K/V cache (32K tokens by default), split-K decode attention.
- **Prompt states on disk:** a new chat with the same long system prompt starts 31x faster, and a
  follow-up after other chats 14x faster. This works across restarts.
- **Server:** `/v1/chat/completions` and `/v1/completions`, streaming, tool calls,
  `reasoning_content`, a thinking budget and `reasoning_effort`. Requests run one at a time.
- **RAM report:** every request logs where the memory goes (weights, K/V, recurrent state, MTP, other).

## Usage

```bash
cargo build --release
M=models/bonsai-2.5-27b-mtp.gguf
target/release/cpurun27 $M -m gen -t 0 -i "Explain how a CPU cache works."      # one prompt
target/release/cpurun27 $M -m serve -P 8080                                     # server (MTP speculation on)
target/release/cpurun27 $M -m eval                                              # KL vs llama.cpp reference
```

| option | |
|---|---|
| `-m gen \| serve \| eval \| spec` | mode |
| `-t`, `-p`, `-n`, `-s` | temperature (0 = greedy), top-p, max tokens, seed |
| `-c <n>` | context length (default 32768) |
| `-d <gguf>` | MTP head file for speculative decoding (Bonsai 2.5 has one built in, used without `-d`) |
| `-H`, `-P` | listen address and port |
| `-j <n>` | threads (default: all performance cores) |

| environment | |
|---|---|
| `CPURUN_SPEC=0` | turn speculation off in the server |
| `CPURUN_MTP=0` | do not load the built-in MTP head (saves ~0.3 GB) |
| `CPURUN_MTP_Q=q8` | int8 MTP head instead of 4-bit (+0.2 GB) |
| `CPURUN_STATE=0`, `CPURUN_STATE_DIR`, `CPURUN_STATE_GB` | prompt states on disk (default `~/.cpurun27/state`, 8 GB) |
| `CPURUN_KV=f16` | f16 K/V cache instead of int8 |
| `CPURUN_ATTN_DEC=0` | previous decode attention path |

## Models

| model | status |
|---|---|
| Ternary Bonsai 2.5 27B (`PTQ1_0-mtp.gguf`) | default; MTP head built in |
| Ternary Bonsai 2 27B (`PTQ1_0.gguf`) | works (`bash scripts/get_bonsai.sh 2`); MTP needs a separate head file |
| Ternary Bonsai 2 9B (`PTQ1_0`) | works, evaluated below: 2.5 GB of RAM, 33–39 tok/s |
| Ternary Bonsai 2 4B / 2B (`PTQ1_0`) | same architecture family, not tested yet |
| Qwen3 0.6B–4B (safetensors), llama2.c stories | the engine's earlier milestones: f32 / Q8 / Q4, golden tests against transformers and run.c |

## Results: same memory budget, CPU only

What fits in the RAM of an 8 GB Mac, on the CPU only: Ternary Bonsai 27B on cpurun27, against a 9B model
in the usual 4-bit format on llama.cpp, plus Ternary Bonsai 9B on cpurun27 as a light mode. Same
questions for all three, temperature 0, thinking off. Apple M6, 24 GB, 12 threads, December 2026.

| | **Bonsai 2.5 27B**<br>cpurun27 | Qwen3.5-9B Q4_K_M<br>llama.cpp CPU | **Bonsai 2 9B**<br>cpurun27 |
|---|---|---|---|
| GSM8K (200, math) | 94% ±3 | 96% ±3 | 94% ±3 |
| MMLU (285, 57 subjects) | **82% ±4** | 81% ±5 | 70% ±5 |
| Thai O-NET (162) | 58% ±8 | 60% ±7 | 44% ±8 |
| tool calls (24, English + Thai) | 24/24 | 23/24 | 23/24 |
| decode, 0.5K / 2K / 8K prompt (tok/s) | 15.8 / 14.5 / 13.1 | 13.7 / 13.1 / 10.6 | **38.9 / 36.2 / 32.5** |
| prefill (tok/s) | 44–49 | 79–90 | **138–160** |
| first token after an 8K prompt | 178 s | 100 s | **57 s** |
| RAM needed | 7.5 GB | 5.8 GB | **2.5 GB** |
| RSS reported by the OS | 7.5 GB | 10.2 GB | 2.5 GB |

```mermaid
xychart-beta
    title "Decode speed, 2K-token prompt (tok/s, higher is better)"
    x-axis ["Bonsai 27B (cpurun27)", "Qwen3.5-9B Q4 (llama.cpp)", "Bonsai 9B (cpurun27)"]
    y-axis "tok/s" 0 --> 40
    bar [14.5, 13.1, 36.2]
```

What this shows, honestly:

- **Bonsai 27B ≈ Qwen3.5-9B Q4 in quality.** The differences are inside the ±95% intervals. Bonsai 27B
  decodes 10–25% faster (more at long context, with MTP speculation) but prefills at about half the
  speed and needs ~1.7 GB more RAM.
- **Bonsai 9B is the light mode:** 2.5 GB, ~3x faster decode and ~1.7x faster prefill than the 4-bit
  9B, with the same GSM8K and tool-call scores but lower MMLU and Thai.
- **Same model, same file:** cpurun27 decodes Bonsai 27B ~3x faster than llama.cpp on the CPU (top of
  this page) at similar RAM (llama.cpp: 7.2 GB RSS after a short prompt, 8.6 GB peak).
- **RAM needed vs RSS:** llama.cpp on the CPU repacks Q4_K weights into its own memory, and the model
  file it mapped stays in RSS too (3.5 GB of clean, reclaimable pages), so RSS overstates what it
  needs. The "RAM needed" row is the process footprint plus the file pages it actually reads.
  cpurun27 runs from the mapped file, so its RSS is what it needs.
- **Thinking off:** all three were asked to answer directly. Thinking mode was not part of this run.
- Each GSM8K answer may use up to 1024 tokens. Bonsai 27B writes long step-by-step answers (~300
  tokens), and a 400-token cap cut off most of its wrong answers.

Reproduce: `bash bench/mac_eval.sh` (results in `bench/eval/`).
Questions: [eval/data](eval/data/README.md).

## Checking it yourself

| | |
|---|---|
| `cargo test --release` | unit tests: kernels vs reference math, batched = token by token, attention modes |
| `bench/mac_27b.sh` | tokenizer and KL vs llama.cpp, generation, server tests (needs `scripts/get_llama_prism.sh`) |
| `bench/mac_spec_server.sh` | speculation on vs off in the server: identical replies, speedup |
| `bench/mac_long_decode.sh` | decode speed at a 12K-token context |
| `bench/mac_compare.sh` | speed + GSM8K / MMLU / Thai O-NET / tools against llama.cpp (`eval/compare.py`) |
| `bench/mac_eval.sh` | the results table above: Bonsai 27B, Qwen3.5-9B Q4 (llama.cpp CPU), Bonsai 9B |

How it was built, step by step with every measurement: [docs/DEVLOG.md](docs/DEVLOG.md).


## Limits

- Apple Silicon only (NEON + i8mm). Other CPUs would need their own kernels.
- One request at a time.
- Prefill on the CPU is ~4x slower than llama.cpp on the GPU: a 12K-token prompt takes ~5 minutes the
  first time. The prompt cache makes repeats fast.
- Speculation helps most on predictable text (code, reasoning) and little on free-form Thai.

## Acknowledgements

[PrismML](https://huggingface.co/prism-ml) for Ternary Bonsai and their llama.cpp fork (the reference
for correctness), [llama2.c](https://github.com/karpathy/llama2.c) (where this engine started),
[llama.cpp / ggml](https://github.com/ggml-org/llama.cpp), BitNet.cpp / T-MAC (table-lookup kernels).
See [NOTICE](NOTICE).

## License

Apache-2.0. Models are not included; Ternary Bonsai is Apache-2.0 from PrismML.
