# cpurun27

**27B language models on the CPU of a Mac. No GPU, 4.3 to 7.2 GB of RAM.**

[![License: Apache-2.0](https://img.shields.io/badge/license-Apache--2.0-blue)](LICENSE)
![Platform: Apple Silicon, Linux](https://img.shields.io/badge/platform-Apple%20Silicon%20%7C%20Linux%20arm64%20%2F%20x86--64-lightgrey)
![CPU only](https://img.shields.io/badge/GPU-not%20needed-success)
![Rust](https://img.shields.io/badge/rust-stable-orange)
![OpenAI-compatible API](https://img.shields.io/badge/API-OpenAI--compatible-6e40c9)

cpurun27 is a small inference engine in Rust for PrismML's low-bit Bonsai models. It runs them on
the CPU about 3x faster than llama.cpp does, and comes with an OpenAI-compatible server, a chat page,
tool calls, thinking mode and a prompt cache on disk.

<p align="center"><img src="docs/img/highlights.svg" alt="3x faster than llama.cpp on the CPU; 99.6% or more of next tokens the same as llama.cpp; a 27B model in 4.3 GB; 92% on HumanEval" width="820"></p>

**[Quick start](#quick-start)** · [Models](#models) · [Use it](#use-it) · [Speed and accuracy](#speed-and-accuracy) ·
[How it works](#how-it-works) · [Options](#options) · [Development](#development) · [Limits](#limits)

## Quick start

```bash
curl -fsSL https://raw.githubusercontent.com/RiwRiwara/cpurun27/main/install.sh | sh
cpurun27 serve      # downloads the model that fits this machine's RAM; chat on http://127.0.0.1:8080
```

Prebuilt for macOS on Apple Silicon, Linux arm64 and Linux x86-64 (AVX2). Other commands:

```bash
cpurun27 models                      # the models, their size and RAM, and the one recommended here
cpurun27 serve 27b-1bit              # a given model: 27b, 27b-1bit, 9b, 4b, 2b (or a .gguf path)
cpurun27 run 9b "Explain how a CPU cache works."   # one answer in the terminal
cpurun27 pull 27b                    # download only (~/.cpurun27/models, CPURUN_MODELS to change)
```

The recommended model: 27b with 16 GB of RAM or more, 27b-1bit with 8 GB, 9b with 4 GB.

Build from source: [Development](#development).

The first start repacks the weights into `<model>.tl` next to the model (~6 GB for 27b, about 40 s). Later starts take
seconds.

## Models

| | **[Ternary Bonsai 2.5 27B](https://huggingface.co/prism-ml/Ternary-Bonsai-2.5-27B-GGUF)**<br>best answers | **[1-bit Bonsai 27B](https://huggingface.co/prism-ml/Bonsai-27B-gguf)**<br>least memory for 27B | Ternary Bonsai 2 9B<br>fastest |
|---|---|---|---|
| weights | −1, 0, +1 (1.76 bits) | −1, +1 (1.125 bits) | −1, 0, +1 |
| built from | Qwen3.8-27B | Qwen3.6-27B | – |
| file | 6.2 GB | 3.8 GB | 2.0 GB |
| RAM in use | 7.2 GB | **4.3 GB** | 2.2 GB |
| decode (tok/s) | 15.4–15.7 | 18.0–18.2 | 38–40 |
| prompt processing (tok/s) | 62–65 | 67–70 | 178–201 |
| decode on stock llama.cpp, CPU | 5.8–6.4 | 5.7–6.3 | – |
| GSM8K, math | 94% | 94% | 94% |
| HumanEval, Python code | **92%** | 87% | 87% |
| MMLU, general knowledge | **82%** | 68% | 70% |
| Thai O-NET | **58%** | 29% | 44% |
| tool calls (24) | **24/24** | 22/24 | 23/24 |

- **Ternary Bonsai 2.5 27B** is the default: the best answers, on par with Qwen3.5-9B in 4-bit
  ([details](#accuracy-against-a-4-bit-9b)). It needs about 7.2 GB.
- **1-bit Bonsai 27B** leaves room on an 8 GB Mac and is a little faster. It is as good at math, close
  at code, and much weaker at general knowledge and Thai. It is built from an older Qwen (3.6).
- **Ternary Bonsai 2 9B** is the light mode: 2.5x faster, and better than the 1-bit 27B at Thai.
- Speed: ~500- and ~2000-token prompts, 128 tokens generated, 12 threads, Apple M6
  ([more models](#more-models-speed-and-memory-only)). Accuracy: the same questions for each,
  temperature 0 ([how](#accuracy-against-a-4-bit-9b)).

### All models that run

| model | RAM | status |
|---|---|---|
| Ternary Bonsai 2.5 27B (`PTQ1_0-mtp.gguf`) | ~7.5 GB | default, MTP head built in |
| Ternary Bonsai 2 27B (`PTQ1_0.gguf`) | 6.7 GB | works (`bash scripts/get_bonsai.sh 2`); MTP needs a separate head file |
| Ternary Bonsai 2 9B (`PTQ1_0.gguf`) | 2.5 GB | works, 33–39 tok/s |
| Ternary Bonsai 2 4B (`PTQ1_0.gguf`) | 1.5 GB | works, ~68 tok/s; KL 0.003, top-1 99.5% vs ik_llama.cpp |
| Ternary Bonsai 2 2B (`PTQ1_0.gguf`) | 0.8 GB | works, ~132 tok/s; KL 0.002, top-1 98.5% vs ik_llama.cpp |
| 1-bit Bonsai 27B (`Q1_0.gguf`) | 4.3 GB | works, ~18 tok/s (no MTP head); KL 0.0001, top-1 100% vs stock llama.cpp. Own 1-bit kernel: RAM near the 3.8 GB file; GSM8K 94%, MMLU 68%, Thai O-NET 29%, HumanEval 87% (Bonsai 2.5 27B: 94 / 82 / 58 / 92) |

The engine started from [llama2.c](https://github.com/karpathy/llama2.c) and Qwen3 0.6B–4B
(safetensors, f32 / Q8 / Q4); that code is still here with its golden tests.

## Use it

<p align="center"><img src="docs/img/chat.png" alt="The chat page served by cpurun27" width="760"></p>

Any OpenAI client works against `http://127.0.0.1:8080/v1`, with any API key:

```bash
curl -s localhost:8080/v1/chat/completions -H 'content-type: application/json' \
  -d '{"messages":[{"role":"user","content":"What is Bangkok known for? Three short points."}]}'
```

```python
from openai import OpenAI
client = OpenAI(base_url="http://127.0.0.1:8080/v1", api_key="local")
reply = client.chat.completions.create(model="bonsai", messages=[{"role": "user", "content": "Hi!"}])
print(reply.choices[0].message.content)
```

Also tested with [Open WebUI](scripts/openwebui.sh) and [Continue](docs/continue-config.yaml).

### Coding agent: OpenCode

[OpenCode](https://opencode.ai) works with cpurun27 as its model: it reads files, edits them and
runs the tests itself.

```bash
CTX=65536 bash scripts/chat27.sh                  # serve with a 64K context (OPEN=0: no browser)
cp docs/opencode.json /path/to/your/project/      # in another terminal
cd /path/to/your/project && opencode
```

- **Use a 64K context.** With 32K, OpenCode summarizes the conversation after every tool call and
  never finishes.
- **Skills are off** in [docs/opencode.json](docs/opencode.json) (`"tools": {"skill": false}`).
  OpenCode lists every skill it finds on the machine (`~/.claude/skills` and others) in its system
  prompt: with 57 of them that was 19K tokens instead of ~7.4K.
- **The first request takes ~3 minutes** (7.4K tokens at ~45 tok/s). The server saves the prompt
  state on disk (`~/.cpurun27/state/`), including the part every project shares (the working
  directory and date come near the end of OpenCode's prompt). In our test a third project started
  in 18 s: 7,188 tokens loaded from disk, 183 read.
- After that each request continues from the previous one: 99% of the prompt came from the cache in
  our test, and each request read only 7–230 new tokens. At a 20K context it writes ~11 tok/s.
- On a small test project, two tasks (change a function, add tests) took 62 s and 97 s with 4 and 8
  requests, and all tests passed. Aider also works, but it puts the files at the start of the prompt,
  so after an edit it reads most of the prompt again (~40% from the cache, 25–40 s per request).
- OpenCode runs shell commands. Without `--auto` it asks before each one; with it, it may install
  packages (it ran `pip install --break-system-packages` in our test).

### Several requests at once

The server answers up to 4 requests at the same time (`CPURUN_PARALLEL`, 1 = one at a time as
before). Each step then reads the weights once for all of them, so the total speed goes up while
each request runs slower: 4 requests on the M6 gave 1.4–1.75x the total tokens per second of one at
a time (27B; 1.6x for 9B), with the same greedy answers. A single user gets the same speed as
before, with speculation (MTP); an agent's side request (a chat title, a sub-task) is answered
while the main one runs instead of waiting for it. Test: `bash bench/mac_parallel.sh`.

## Speed and accuracy

### Against other engines

The same Ternary Bonsai 2.5 27B weights on cpurun27, llama.cpp and MLX:

<p align="center"><img src="docs/img/race.gif" alt="The same prompt answered by cpurun27 on the CPU, llama.cpp on the CPU and on the Metal GPU, and MLX on the Metal GPU, replayed together" width="820"></p>
<p align="center"><sub>Each engine ran alone on the same Mac with the same weights; the recordings are replayed together in real time.<br>On this prompt cpurun27 on the CPU finishes together with llama.cpp and MLX on the GPU, and all four write the same answer, word for word.</sub></p>

- **~3x faster than llama.cpp on the CPU** with the same model file (15.8 vs 5.3 tok/s), in less
  memory (7.3 vs 8.0 GB).
- **Level with the GPU engines** without using the GPU: a little faster than MLX (15.8 vs 14.6 tok/s) and 91% of
  llama.cpp on the Metal GPU (17.4 tok/s), in less memory than both. Prompt processing is where the
  GPU stays far ahead (48–59 vs 220–290 tok/s).
- **Same answers as llama.cpp:** next-token distributions match (KL 0.0007–0.0009, top-1 agreement
  99.6–100%).
- **Sized for 8 GB Macs:** 7.3–7.5 GB peak with a 16K context. Not yet tried on an 8 GB machine.

<p align="center"><img src="docs/img/engine.svg" alt="Bonsai 27B decode speed, prompt processing and peak memory: cpurun27 on the CPU against llama.cpp on the CPU and on the Metal GPU, and MLX on the Metal GPU" width="820"></p>

### Accuracy against a 4-bit 9B

What fits in the memory of an 8 GB Mac, CPU only: Ternary Bonsai 27B on cpurun27, against a 9B model
in the common 4-bit format on llama.cpp, and Ternary Bonsai 9B on cpurun27 as a light mode.

<p align="center"><img src="docs/img/speed.svg" alt="Decode speed, prompt processing speed and RAM for the three setups" width="820"></p>
<p align="center"><img src="docs/img/accuracy.svg" alt="Accuracy on GSM8K, MMLU, Thai O-NET and tool calls for the three setups" width="820"></p>

| | |
|---|---|
| **Bonsai 27B ≈ Qwen3.5-9B Q4 in quality** | Every difference is inside the 95% interval. Against Qwen3.5-9B on PrismML's llama.cpp fork, Bonsai 27B decodes 25–40% faster (more at long context), processes prompts at about two thirds the speed and needs ~1.6 GB more RAM. Stock llama.cpp (December 2026) runs Qwen3.5-9B faster: about as fast as Bonsai 27B on cpurun27 (17.1 vs 16.9 tok/s at 2K, [more models](#more-models-speed-and-memory-only)), so the gain is a 3x larger model at the same speed, not a faster answer. |
| **Bonsai 9B is the light mode** | 2.4 GB, ~3x faster decode and ~1.7–1.9x faster prompt processing than the 4-bit 9B, same GSM8K and tool-call scores, lower MMLU and Thai. |

<details>
<summary>All numbers, and how they were measured</summary>

<br>

| | **Bonsai 2.5 27B**<br>cpurun27 | Qwen3.5-9B Q4_K_M<br>llama.cpp CPU | **Bonsai 2 9B**<br>cpurun27 |
|---|---|---|---|
| GSM8K (200, math) | 94% ±3 | 96% ±3 | 94% ±3 |
| MMLU (285, 57 subjects) | 82% ±4 | 81% ±5 | 70% ±5 |
| Thai O-NET (162) | 58% ±8 | 60% ±7 | 44% ±8 |
| tool calls (24, English + Thai) | 24/24 | 23/24 | 23/24 |
| decode, 0.5K / 2K / 8K prompt (tok/s) | 17.4 / 16.9 / 14.8 | 13.7 / 13.1 / 10.6 | 42.9 / 42.5 / 30.5 |
| prompt processing (tok/s) | 48–60 | 79–90 | 134–174 |
| first token after an 8K prompt | 163 s | 100 s | 59 s |
| RAM needed | 7.4 GB | 5.8 GB | 2.4 GB |
| RSS reported by the OS | 7.4 GB | 10.2 GB | 2.4 GB |

- Apple M6, 24 GB, 12 threads, December 2026. Temperature 0, thinking off, same questions for all
  three ([eval/data](eval/data/README.md)). ± is the 95% Wilson interval.
- **RAM needed vs RSS:** llama.cpp on the CPU copies the Q4_K weights into its own memory, and the
  model file it mapped stays in RSS as clean, reclaimable pages (3.5 GB), so RSS overstates what it
  needs. "RAM needed" is its own memory plus the file pages it reads. cpurun27 runs straight from the
  mapped file, so its RSS is what it needs.
- GSM8K answers may use up to 1024 tokens: Bonsai 27B writes long step-by-step answers (~300 tokens).
- **HumanEval** (OpenAI, 164 Python problems, pass@1, greedy; each answer is run against the
  problem's own tests): Bonsai 2.5 27B 92% ±4 (151/164), Qwen3.5-9B Q4_K_M 86% ±5 (141/164, run on
  stock llama.cpp), Bonsai 2 9B 87% ±5 (143/164), 1-bit Bonsai 27B 87% ±5 (142/164). Answers are
  capped at 1024 tokens: about a third of the failures are answers cut off in the middle of long
  comments, the rest fail the tests.
- **1-bit Bonsai 27B** (4.3 GB) on the same questions: GSM8K 94% ±3, MMLU 68% ±5, Thai O-NET 29% ±7,
  tool calls 22/24. cpurun27's output matches stock llama.cpp on this file (KL 0.0001), so the drop is
  the model's: 1-bit weights, and a different release (Bonsai 27B, not Bonsai 2.5).
- llama.cpp is PrismML's fork, which has the ternary kernels, run with `--cache-ram 0`. On the CPU it
  runs fastest with all 12 threads ([thread sweep](bench/compare/llama.cpp-cpu-threads.md): decode
  2.0 tok/s at 2 threads up to 5.8 at 12), which is what the chart uses.
- Not compared yet: stock llama.cpp (b11556 or newer) runs this model from PrismML's `Q2_0` file
  (2 bits per weight, 7.7 GB), and ik_llama.cpp reads `PTQ1_0`; neither has been measured here.
  PrismML benchmarks Apple GPUs with the `PQ2_0` file, which may be faster on Metal than the
  `PTQ1_0` file used above. MLX's CPU backend took 160 s for a first 3-token step and then failed on
  a Metal timeout.
- **MLX** runs PrismML's [MLX pack](https://huggingface.co/prism-ml/Ternary-Bonsai-2.5-27B-mlx-2bit)
  of the same weights (the ternary values stored as 2-bit affine, 8.6 GB with an FP16 vision tower,
  which is dropped for these text-only runs) with its own loader and mlx-vlm, behind a small
  OpenAI-compatible wrapper ([bench/mlx](bench/mlx/server.py)), prompts in 512-token chunks.
  Its weights live in GPU buffers, which RSS does not count, so its memory is the macOS footprint.
  On a smaller question set (30–60 per task) it scored GSM8K 97%, MMLU 78%, tool calls 21/24 and
  Thai O-NET 48% (vs 72% for the GGUF engines on 25 questions; not investigated).
- Reproduce: `bash bench/mac_eval.sh` and `bash bench/mac_compare.sh`, then
  `python3 scripts/make_charts.py` redraws the charts from `bench/eval/` and `bench/compare/`.

</details>

### More models, speed and memory only

The same speed test on the CPU for every Bonsai size cpurun27 runs, Bonsai 27B on the other CPU
engines, and popular 4-bit models on stock llama.cpp. This compares speed and memory only, not
quality: a smaller or faster model is not a better one.

<p align="center"><img src="docs/img/models.svg" alt="Decode speed, prompt processing speed and peak memory for Bonsai 2B to 27B on cpurun27, Bonsai 27B on stock llama.cpp and ik_llama.cpp, and Gemma 4, Qwen3.5 and Llama 3.1 in Q4_K_M on llama.cpp, all on the CPU" width="820"></p>

| model | engine | file | peak RAM | prompt processing (tok/s) | decode (tok/s) | busy cores |
|---|---|---|---|---|---|---|
| **Bonsai 2.5 27B** | **cpurun27** | 6.2 GB | 7.2 GB | 62–65 | 15.4–15.7 | 8.8 |
| Bonsai 2.5 27B | stock llama.cpp (`Q2_0`) | 7.7 GB | 9.3 GB | 24–25 | 5.8–6.4 | 6.6 |
| Bonsai 2.5 27B | ik_llama.cpp | 6.2 GB | 7.1 GB | 6 | 2.5–2.6 | 11.2 |
| **Bonsai 27B 1-bit** | **cpurun27** | 3.8 GB | 4.3 GB | 67–70 | 18.0–18.2 | 10.4 |
| Bonsai 27B 1-bit | stock llama.cpp | 3.8 GB | 5.3 GB | 28–29 | 5.7–6.3 | 11.5 |
| **Bonsai 2 9B** | **cpurun27** | 2.0 GB | 2.2 GB | 178–201 | 38–40 | 9.2 |
| **Bonsai 2 4B** | **cpurun27** | 0.95 GB | 1.5 GB | 204–219 | 68–70 | 10.6 |
| **Bonsai 2 2B** | **cpurun27** | 0.43 GB | 0.8 GB | 637–675 | 132–138 | 10.2 |
| Gemma 4 12B Q4_K_M | stock llama.cpp | 7.1 GB | 8.2 GB | 55–65 | 7.9–11.8 | 11.2 |
| Qwen3.5 9B Q4_K_M | stock llama.cpp | 5.7 GB | 5.9 GB | 85–87 | 17.1–18.1 | 11.5 |
| Llama 3.1 8B Q4_K_M | stock llama.cpp | 4.9 GB | 6.9 GB | 93–102 | 14.0–18.4 | 11.5 |
| Gemma 4 E4B Q4_K_M | stock llama.cpp | 5.0 GB | 3.6 GB | 234–252 | 20–21 | 11.3 |
| Qwen3.5 4B Q4_K_M | stock llama.cpp | 2.7 GB | 4.1 GB | 155–170 | 29.7–29.9 | 11.4 |

- ~500- and ~2000-token prompts (the ranges), 128 tokens generated, 16K context, 12 threads, one
  run each: [bench/mac_models.sh](bench/mac_models.sh), results in [bench/models](bench/models).
- **Peak RAM** is the server's peak RSS. llama.cpp loads without mmap so its RSS is what it holds;
  Gemma 4 E4B's RSS is below its file size (not investigated).
  Llama 3.1 8B's KV cache is larger (no linear-attention layers), so it needs more RAM than its file.
- **Busy cores** is the server's CPU time divided by the wall time of the test (12 = all cores busy).
- **1-bit Bonsai 27B** has its own kernel ([src/b1.rs](src/b1.rs)): the weights stay 1-bit in
  memory (1.125 bits each with the scales, a 3.6 GB `.tl` file), so RAM is near the file size. Each
  input is split into two int8 halves (~11 bits), which matches llama.cpp (KL 0.0001, top-1 100%).
  `CPURUN_B1_SPLIT=0` uses one int8 half instead: decode 23–24 tok/s, but KL 0.004 (top-1 97.9%).
  Before this kernel (weights stored as trits) it ran at 15.4–15.8 tok/s in 6.4 GB.
- Stock llama.cpp cannot read the `PTQ1_0` files (that type is only in PrismML's fork and
  ik_llama.cpp), so it runs PrismML's `Q2_0` file of the same model. Stock llama.cpp here is build
  `489b744` (December 2026); the Qwen3.5 9B numbers above are from it and are faster than the
  PrismML fork used in the quality table.

### Test machine

Every number in this README comes from one machine:

| | |
|---|---|
| Computer | Mac mini (Mac18,5) |
| Chip | Apple M6 |
| CPU cores | 12: 2 super, 4 performance, 6 efficiency |
| CPU features used | NEON `sdot`, `i8mm` (prefill GEMM), SME2 (prefill GEMM on M4 and later) |
| Memory | 24 GB unified memory; cpurun27 uses about 7.4 GB of it |
| GPU | not used by cpurun27 (the GPU engines are shown for comparison only) |
| OS | macOS 27.0 |
| Threads | all 12 unless a test says otherwise |

How speed changes with the number of CPU threads (macOS places the threads; it fills the faster
cores first):

<p align="center"><img src="docs/img/threads.svg" alt="Decode and prompt processing speed of Bonsai 27B against the number of CPU threads, cpurun27 against llama.cpp on the CPU, with the GPU engines as reference lines" width="820"></p>

| CPU threads | 2 | 4 | 6 | 8 | 12 |
|---|---|---|---|---|---|
| cpurun27 decode (tok/s) | 7.3 | 10.3 | 14.1 | 15.5 | 18.0 |
| cpurun27 prompt processing (tok/s) | 30 | 46 | 54 | 57 | 58 |
| llama.cpp CPU decode (tok/s) | 2.0 | 3.3 | 4.2 | 4.9 | 5.8 |

- With **2 threads** cpurun27 already decodes faster than llama.cpp with all 12.
- With **6 threads** (about the fast cores) it decodes as fast as MLX on the GPU.
- Decode keeps rising up to 12 threads: it is limited by compute, not by memory bandwidth, so a
  chip with more cores should be faster still. Prompt processing levels off from about 8 threads.
- ~500-token prompt, 128 tokens generated. Data: [bench/compare/cpurun27-threads.json](bench/compare/cpurun27-threads.json),
  [llama.cpp sweep](bench/compare/llama.cpp-cpu-threads.md).

The same prompt on the CPU only, at 2 to 12 threads, against llama.cpp with all 12:

<p align="center"><img src="docs/img/race-threads.gif" alt="The same prompt answered on the CPU only by cpurun27 at 12, 6, 4 and 2 threads and by llama.cpp at 12 threads, replayed together" width="820"></p>
<p align="center"><sub>Each run alone on the CPU, no GPU, replayed together in real time. All five write the same answer, word for word.<br>cpurun27 with 2 threads (31.8 s) finishes before llama.cpp with 12 (42.4 s).</sub></p>

Speeds vary by up to about ±10% from one run to the next on the same machine (heat, background
work), so treat small differences between the tables and the replays as noise.

## How it works

| | |
|---|---|
| **Ternary kernels for Apple Silicon** | Decode uses a table-lookup kernel (BitNet-style: three weights → one of 14 codes, NEON `tbl` looks up 16 rows at once). Prompt processing uses an int8 SMMLA (i8mm) GEMM. |
| **Weights straight from disk** | The repacked weights are memory-mapped, so they live in the page cache and are not copied into the process. |
| **Hybrid model** | Qwen3.5/3.8: 48 Gated DeltaNet layers + 16 gated attention layers, with PrismML's Hadamard-rotated weights. |
| **Speculative decoding (MTP)** | The model's own next-token head drafts 1–4 tokens and the main model checks them in one batch. Output is identical to plain greedy decoding; code rewrites run up to 1.5x faster. |
| **Long context** | int8 K/V cache (32K tokens by default), split-K decode attention. |
| **Prompt states on disk** | A new chat with the same long system prompt starts 31x faster, a follow-up after other chats 14x faster, also across restarts. |
| **Server** | `/v1/chat/completions` and `/v1/completions`, streaming, tool calls, `reasoning_content`, a thinking budget and `reasoning_effort`. |
| **RAM report** | Every request logs where the memory goes: weights, K/V, recurrent state, MTP, other. |

## Options

```bash
M=models/bonsai-2.5-27b-mtp.gguf
target/release/cpurun27 $M -m gen -t 0 -i "Explain how a CPU cache works."   # one prompt
target/release/cpurun27 $M -m serve -P 8080                                  # server
target/release/cpurun27 $M -m eval                                           # KL vs llama.cpp
```

<details>
<summary>Options and environment variables</summary>

<br>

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
| `CPURUN_PARALLEL=4` | requests served at once (1 = one at a time, queued); ~0.2–0.4 GB more RAM per extra request for 27B |
| `CPURUN_KV=f16` | f16 K/V cache instead of int8 |
| `CPURUN_ATTN_DEC=0` | previous decode attention path |
| `CPURUN_ATTN_SME=0` | prompt attention without SME (NEON only) |
| `CPURUN_B1_SPLIT=0` | 1-bit models: faster int8 input (~+30% decode, KL 0.004 instead of 0.0001) |

</details>

## Development

```bash
git clone https://github.com/RiwRiwara/cpurun27 && cd cpurun27
cargo build --release
bash scripts/get_bonsai.sh     # Bonsai 2.5 27B into models/ (or: target/release/cpurun27 pull 27b)
bash scripts/chat27.sh         # build, serve on :8080 and open the chat page
```

| | |
|---|---|
| `cargo test --release` | unit tests: kernels against reference math, batched = token by token, attention modes |
| `bench/mac_27b.sh` | tokenizer and KL against llama.cpp, generation, server tests (needs `scripts/get_llama_prism.sh`) |
| `bench/mac_spec_server.sh` | speculation on vs off: identical replies, speedup |
| `bench/mac_parallel.sh` | several requests at once: identical replies, total speed, an agent's side request; `-m multi`: forward_multi bit-identical to one sequence at a time; `-m bspeed`: tokens per weight pass |
| `bench/mac_long_decode.sh` | decode speed at a 12K-token context |
| `bench/mac_compare.sh` | same model against llama.cpp on the CPU and the GPU (chart at the top); `ONLY=mlx` for MLX after `bench/mlx/setup.sh` |
| `bench/race/` | the side-by-side recording at the top: `record.py` per engine, then `render.mjs` |
| `bench/mac_eval.sh` | the three setups in [Accuracy](#accuracy-against-a-4-bit-9b) |

What every script in [bench/](bench/README.md) and [scripts/](scripts/README.md) is for: their READMEs.
The full story, step by step with every measurement: [docs/DEVLOG.md](docs/DEVLOG.md).

## Limits

- Fast on 64-bit Arm with NEON (+ i8mm for prompt processing): Apple Silicon, and Linux on Arm,
  checked in a Docker arm64 container on the same Mac (Bonsai 2B: KL 0.0022 against llama.cpp, decode
  122 tok/s). SME2 prompt processing is used on macOS only.
- x86-64 (Linux): an AVX2 version of the decode kernel (`pshufb` table lookups, chosen at run time),
  built for x86-64-v3 (Haswell / Zen and later; see [.cargo/config.toml](.cargo/config.toml) for
  older CPUs). Checked only under emulation on the Mac (Docker amd64): Bonsai 2B KL 0.0021 against
  llama.cpp, decode 47 tok/s instead of 5.8 with the portable code. Not measured on a real x86
  machine yet. No int8 GEMM for prompt processing on x86 (it uses the decode kernel, 8 tokens at a
  time), and the 1-bit kernel runs portable code there.
- Several requests at once: a new request reads its prompt while the others wait, and
  speculation (MTP) runs only while a request is alone ([details](#several-requests-at-once)).
- Prompt processing on the CPU is ~5–6x slower than llama.cpp or MLX on the GPU: a 12K-token prompt takes ~5
  minutes the first time. The prompt cache makes repeats fast.
- Speculation helps most on predictable text (code, reasoning) and little on free-form Thai.

## Acknowledgements

[PrismML](https://huggingface.co/prism-ml) for Ternary Bonsai and their llama.cpp fork (the reference
for correctness), [llama2.c](https://github.com/karpathy/llama2.c) (where this engine started),
[llama.cpp / ggml](https://github.com/ggml-org/llama.cpp), BitNet.cpp / T-MAC (table-lookup kernels).
See [NOTICE](NOTICE).

## License

Apache-2.0. Models are not included; Ternary Bonsai is Apache-2.0 from PrismML.
