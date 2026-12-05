# cpurun27: development log

The engine was built step by step: from a Rust port of llama2.c,
through Qwen3 with Q8/Q4 weights, to the 27B ternary model on the CPU. Every step kept a correctness
test and its measurements. Paths and commands below are updated to the current layout.

Rule: **correct first, then fast.**

Rule: **correct first, then fast.** Every speed-up must still pass the golden test.

## Quick start (on the Mac)

```bash
# 1. Rust (once)
curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh

# 2. models + tokenizer (~500 MB with stories110M)
bash scripts/get_models.sh

# 3. build + run
RUSTFLAGS="-C target-cpu=native" cargo build --release
target/release/cpurun27 models/stories15M.bin -z models/tokenizer.bin -i "Once upon a time"

# 4. golden test: greedy output must equal Karpathy's run.c
bash scripts/compare_llama2c.sh
bash scripts/compare_llama2c.sh models/stories110M.bin

# unit tests
cargo test --release
```

Options: `-q f32|q8|q4` weights, `-a i8|i16|mix` Q8 activations (default mix), `-m gen|check|golden`,
`-t` temperature (0 = greedy), `-p` top-p, `-n` steps, `-i` prompt, `-z` tokenizer, `-s` seed, `-j` threads.
Threads default to all non-efficiency cores (every `hw.perflevelN` tier except the last); `-j` or `RAYON_NUM_THREADS` overrides it.

Every run ends with a time breakdown, measured over the decode phase only, e.g. `decode time/token 4.1 ms | qkv 22% attn 4% wo 7% ffn 55% cls 12%`.

## Measuring

```bash
bash bench/threads.sh                      # thread sweep, median of 3 runs, saved to bench/results-*.md
cargo install samply                       # once
samply record target/release/cpurun27 models/stories110M.bin -z models/tokenizer.bin -t 0 -n 256
```

## Results (Apple M6, 24 GB, stories110M f32, greedy, 256 steps)

Median of 3 runs (`bench/results-20261203-1657.md`):

| threads | decode tok/s | ms/token | ffn share |
|---|---|---|---|
| 1 | 127.9 | 7.80 | 49% |
| 2 | 178.3 | 5.62 | 46% |
| **4** | **241.2** | 4.13 | 47% |
| 6 | 221.3 | 4.50 | 47% |
| **8** | **241.4** | 4.20 | 46% |
| 12 | 205.5 | 4.85 | 46% |

Takeaways:
- 4 threads already hit the ceiling: 440 MB of f32 weights × 241 tok/s ≈ 106 GB/s of weight reads.
- Time per section follows weight size (ffn holds 2× the attention weights and takes ~2× the time) — memory-bound, not compute-bound.
- So more threads or better f32 math won't help much; the next big win is fewer bytes per weight (Q8, then ternary).

Golden test: PASS on stories15M and stories110M.

## Q8

```bash
target/release/cpurun27 models/stories110M.bin -z models/tokenizer.bin -q q8 -i "Once upon a time"
target/release/cpurun27 models/stories110M.bin -z models/tokenizer.bin -m check -n 256 -i "Once upon a time"
bash bench/threads.sh models/stories110M.bin 3 q8
```

First result (Linux VM on the Mac, 4 threads, stories110M, greedy, 256 steps):

| | weights read per token | decode tok/s |
|---|---|---|
| f32 | 438 MB | 195.9 |
| q8 | 123 MB (3.6× less) | 473.2 (2.4× faster) |

Quality (`-m check`, 243 positions): logits cosine mean 0.99992, min 0.99589, top-1 agreement 99.2%.
Greedy text matches f32 for the first 100 tokens.
On the Mac (M6): q8 497.5 tok/s at 4 threads vs f32 241 tok/s; top-1 agreement 100%.

## M1 — Qwen3-0.6B (Hugging Face format)

Pass a model **directory** instead of a `.bin` file; config, weights (bf16 safetensors) and `tokenizer.json` are read from it.

```bash
bash scripts/get_qwen.sh                                   # ~1.5 GB into models/qwen3-0.6b/
target/release/cpurun27 models/qwen3-0.6b -t 0 -n 60 -i "The capital of France is"
target/release/cpurun27 models/qwen3-0.6b -q q8 -t 0 -n 60 -i "The capital of France is"

# golden test against HF transformers (golden.json/.f32 are already in models/qwen3-0.6b/;
# to regenerate: bash scripts/setup_py.sh && .venv/bin/python scripts/golden_qwen.py)
target/release/cpurun27 models/qwen3-0.6b -m golden
target/release/cpurun27 models/qwen3-0.6b -m golden -q q8
```
(zsh: don't paste `# comments` after commands unless `setopt interactive_comments` is on — they become arguments.)

What Qwen3 needed beyond llama2.c: `head_dim` (128) separate from `dim/heads` (64), GQA (16 q heads / 8 kv heads),
QK-norm (RMSNorm per head on q and k before RoPE), "rotate-half" RoPE with theta 1e6, rms eps 1e-6,
bf16 safetensors loading, the HF `tokenizers` crate (151,936 tokens) and multiple stop ids.

Golden result (f32, prompt "The capital of France is", 5 tokens, all 28 layers):
worst layer relative error 2.3e-6, logits relative error 4.6e-6, top-1 5/5, **greedy continuation 32/32 tokens identical to HF → PASS**.

First speed numbers (Linux VM on the Mac, 4 threads):

| | weights | decode tok/s |
|---|---|---|
| f32 | 2384 MB | 48.4 |
| q8 | 670 MB | 127.0 |

### M1.5a — Q8 activation outliers at position 0 (fixed)

**Symptom.** With int8 activations, `-m golden -q q8` failed on **position 0 only** (logits cosine 0.912, wrong top-1);
positions 1–4 were 0.999+.

**Diagnosis** (debug switch `CPURUN_ACT_F32=all` or a list of sites `qkv,wo,w13,w2,cls` keeps those matmul inputs in f32):

| activations kept in f32 | pos 0 cosine | pos 0 top-1 |
|---|---|---|
| none | 0.912 | wrong |
| all | 0.987 | right |
| only `w13` (FFN gate/up input) | 0.985 | right |
| only `qkv` / `wo` / `w2` / `cls` | 0.912 | wrong |

So it is the **input of the FFN gate/up projections** — the post-attention RMSNorm of the residual stream.
Qwen's first token carries "massive activations" (residual values in the thousands); a group of 32 that holds an outlier
loses the precision of its other 31 values at int8. Outlier ratios (group max / mean) didn't separate cleanly enough
for an automatic threshold, so the fix is targeted.

**Fix: `-a mix` (now the default).** int16 activations (`vmovl_s8` + `vmlal_s16` dot, 256× finer steps) for the
gate/up input only, int8 everywhere else.

| `-a` | pos 0 cosine | top-1 | golden | Qwen3 decode tok/s (VM, 4 threads, 3 runs) |
|---|---|---|---|---|
| i8 | 0.912 | 4/5 | FAIL | 118–120 |
| **mix** | **0.986** | **5/5** | **PASS** | 112–116 (−4%) |
| i16 | 0.987 | 5/5 | PASS | 102–108 (−11%) |

**Q8 pass rule.** f32 must still match HF to < 1e-3 relative in every layer. Q8 cannot: int8 *weights* alone move layer
outputs by ~6e-2 relative (measured with all activations in f32), so the Q8 check is about what reaches the user —
every position's logits cosine ≥ 0.98, same top-1 at every position, ≥ 90% of the greedy continuation identical.
The old rule (layer rel < 5e-2) was a guess that int8 weights alone already exceed; the new rule still fails `-a i8`.

### M1.5b — batched prefill

The prompt is now processed in chunks of up to 64 tokens (`Transformer::prefill`): each weight row is loaded once
and dotted with all tokens of the chunk while it is in cache, instead of re-reading every weight for every token.
Attention is causal inside the chunk (token t sees positions ≤ pos0+t). Decode is unchanged (one token at a time).
`CPURUN_SEQ_PREFILL=1` switches back to token-by-token prefill for comparison.

```bash
target/release/cpurun27 models/qwen3-0.6b -m prefill -q q8          # same numbers? how much faster?
target/release/cpurun27 models/stories110M.bin -z models/tokenizer.bin -m prefill
```

Check: batched and token-by-token prefill give **bit-identical** last logits (max |diff| = 0) and the same 16-token
greedy continuation, for f32 and Q8, on both models. Golden tests still pass; llama2.c greedy output is byte-identical.

Prefill speed (Linux VM on the Mac, 4 threads, ~190-token prompt):

| model | sequential | batched | speed-up |
|---|---|---|---|
| stories110M f32 | 225 tok/s | 600 tok/s | 2.7× |
| stories110M q8 | 456 tok/s | 1107 tok/s | 2.4× |
| Qwen3-0.6B f32 | 47 tok/s | 122 tok/s | 2.6× |
| Qwen3-0.6B q8 | 114 tok/s | 224 tok/s | 2.0× |

Why only 2–3×: prefill is no longer memory-bound, it is now **compute-bound** in a simple kernel
(one dot product per weight row × token, no register blocking). Qwen f32 batched ≈ 1.2 GFLOP/token × 122 tok/s ≈ 150 GFLOP/s
on 4 cores — roughly a third of the cores' FMA peak. Next steps for prefill: register-blocked micro-kernels
(several rows × several tokens per inner loop), `sdot` for Q8, or Apple Accelerate `cblas_sgemm` (AMX) for f32.

### M2b — `sdot` kernel for Q8

`sdot` (ARMv8.2 dot product, `vdotq_s32`) multiplies 16 int8 pairs into 4 int32 lanes in one instruction; the old kernel
needed `vmull_s8` + `vpadalq_s16` per 8 pairs. Four groups are reduced together (`vpaddq_s32`) and their scales applied
with one f32x4 FMA. Picked at runtime when the CPU reports `dotprod` (all Apple M chips); `CPURUN_NO_SDOT=1` forces the old kernel.
Used by both decode and batched prefill for int8 activations; the int16 path (`-a mix` gate/up input) is unchanged.

Correctness: unit test vs the reference kernel (9 and 32 groups per row), golden f32/q8 PASS, prefill check still bit-identical.

Qwen3-0.6B q8 (Linux VM on the Mac, 4 threads):

| | old kernel | `sdot` | change |
|---|---|---|---|
| decode, `-a mix` (default) | 113–115 tok/s | 118–119 tok/s | +4% |
| decode, `-a i8` | 117 tok/s | 124 tok/s | +6% |
| batched prefill, `-a mix` | 213 tok/s | 259 tok/s | +22% |
| batched prefill, `-a i8` | 235 tok/s | 375 tok/s | **+60%** |

- Decode barely moves: it is memory-bound, so a faster dot product mostly waits on memory anyway.
- Prefill is compute-bound, so it gains — fully with int8 activations, less with `mix`, because the gate/up
  matmuls (2/3 of the FFN weights) still run the int16 kernel (`vmovl_s8` + `vmlal_s16`).
### M2c — int16 activations on `sdot` (two int8 planes)

An int16 activation v (now quantized to ±32639 = 127·256+127) is stored as two int8 planes,
v = 256·hi + lo with hi = floor((v+128)/256) ∈ [−127, 127] and lo ∈ [−128, 127]. The dot product becomes
256·dot(w, hi) + dot(w, lo): four `sdot`s per 32 values plus a shift, instead of eight widening multiply-adds.
Integer-exact (unit test checks 256·hi + lo == v for every value and the row result against the old kernel).

Qwen3-0.6B q8, `-a mix` (default), Linux VM on the Mac, 4 threads:

| | old int16 kernel | M2b (`sdot` for int8 only) | M2c (`sdot` for int16 too) |
|---|---|---|---|
| decode | 114–115 tok/s | 118–119 tok/s | **125 tok/s** (= `-a i8` speed) |
| batched prefill | 222 tok/s | 259 tok/s | **323 tok/s** |

So `mix` now costs almost nothing over plain int8 and keeps its accuracy.

### Golden test, teacher-forced (why the Q8 rule changed again)

After M2c, `-a mix` fell to "free greedy 5/32" while its logits were as good as before. The cause was a genuine
near-tie in HF itself: after "…Paris. The capital of", HF scores " Italy" 16.641 and " France" 16.617
(probabilities 16.9% vs 16.5%). Any tiny numeric change can flip it, and in a free-running comparison one flip
changes every token after it.

`scripts/golden_qwen.py` now also writes `golden_full.f32`: HF's logits at all 36 positions of prompt + continuation,
teacher-forced (HF's own tokens are fed in). `-m golden` feeds the same tokens and classifies each position:
same top-1 / **near-tie flip** (HF's own gap < 0.1 logit) / **wrong**. Q8 passes with min logits cosine ≥ 0.98 and
**zero wrong** positions. f32 still has to match free-running greedy 32/32 as well.

| run | same | near-tie | wrong | min cosine | result |
|---|---|---|---|---|---|
| f32 | 36 | 0 | 0 | 1.0000 | PASS |
| q8 mix (`sdot`) | 35 | 1 (Italy/France) | 0 | 0.9858 | PASS |
| q8 i16 | 36 | 0 | 0 | 0.9872 | PASS |
| q8 i8 | 35 | 0 | **1** (pos 0, HF gap 0.416) | 0.9119 | FAIL |

The rule still catches the real int8 bug. Regenerating the golden data needs ~4 GB free RAM for HF.

### M2d — Q4 weights (`-q q4`)

4-bit weights, groups of 32 with one f32 scale (0.625 bytes/weight vs 1.125 for Q8). Byte j of a group holds values
j and j+16 as nibbles (q+8), so NEON unpacks a group into two int8x16 halves (`vandq`/`vshrq` + `vsubq`) and the
same `sdot` kernels run on it, with int8 or int16-plane activations. The scale is chosen per group by a small
clipping search plus a least-squares refit. The output classifier stays Q8 in Q4 mode.
Weights are now stored per layer (`Stack`), so each layer/tensor can have its own format.
Experiment switches: `CPURUN_Q4_KEEP=w1,w2,...` (tensors kept at Q8), `CPURUN_Q4_KEEP_LAYERS=0-3` (layers kept at Q8).

Correctness: unit tests for packing (error within bounds), NEON vs scalar rows (int8 and int16 activations),
Q4 matmul vs f32; batched prefill still bit-identical to token-by-token.

**Result on Qwen3-0.6B: not worth it.** (Linux VM, 4 threads, teacher-forced golden over 36 positions)

| recipe | weights | decode | quality | golden |
|---|---|---|---|---|
| q8 (mix act) | 670 MB | 127 tok/s | 35 same + 1 near-tie, 0 wrong, min cos 0.986 | PASS |
| q4 everywhere (cls q8) | 450 MB | 141–146 tok/s | 33 same, **3 wrong**, pos 0 cos **0.21** | FAIL |
| q4, `w2,wv` kept q8 | 509 MB | 138–139 tok/s | 33 same, 2 wrong, min cos 0.62 | FAIL |
| q4, `w1,w2,w3,wv` kept q8 | 597 MB | 133 tok/s | 36 same, 0 wrong, min cos 0.983 | PASS |

- Error is spread over the FFN weights of every layer (keeping only layers 0–3 at Q8 does not fix it; layer 2,
  where the first token's massive activation is created, helps most but not enough). The only passing recipe keeps
  all FFN weights at Q8, which saves 11% and gains 5% — pointless.
- Even all-Q4 gains only ~12%: at this size the 151,936 × 1024 classifier/embedding (175 MB at Q8) is a large
  share of the weights, and the run is no longer purely memory-bound (activation quantization, attention, thread
  sync take a fixed share). stories110M behaves the same way: q4 81 MB / 616 tok/s vs q8 123 MB / 556 tok/s (+11%).
- Small models are known to quantize badly to 4 bits; Q4 is meant for multi-GB models, where weights dominate
  and decode is memory-bound. Next: load sharded safetensors and judge Q4 on Qwen3-1.7B / 4B, and if needed improve
  the quantizer (asymmetric min/scale, or using the full −8..7 range).

### M2e — light loading, sharded safetensors, Qwen3-1.7B

- **Sharded models:** `model.safetensors.index.json` is read and every shard is opened (`scripts/get_hf.sh <org/repo> <dir>`).
- **No f32 copy of the model:** each matmul tensor is read from the file with `pread` in 8 MB pieces and quantized
  piece by piece (`Linear::from_bf16_reader`); weights are stored per layer.
- **Embedding stays bf16 in an mmap**; one row is widened to f32 per token (saves vocab × dim × 4 bytes).
- **Peak RSS** (`getrusage`) is printed after every run.

Linux VM on the Mac, 4 threads, "The capital of Thailand is", 50 tokens:

| model | format | weights | peak RSS before → after | load | decode |
|---|---|---|---|---|---|
| Qwen3-0.6B | q8 | 670 MB | 1952 → **788 MB** | 0.86 s | 128 tok/s |
| Qwen3-0.6B | q4 | 450 MB | 1737 → **573 MB** | 1.5 s | 155 tok/s |
| Qwen3-1.7B | q8 | 1936 MB | — → **2024 MB** | 4.3 s | 55 tok/s |
| Qwen3-1.7B | q4 | 1231 MB | — → **1336 MB** | 4.1 s | 70 tok/s (+28% vs q8) |

Q4 pays off more on the bigger model (+28% vs +12% on 0.6B), as expected; its accuracy on 1.7B still has to be checked
against HF (golden data for 1.7B needs ~8 GB RAM for HF in f32, so it is generated on the Mac by `bench/mac_run.sh`).

#### Qwen3-1.7B on the Mac (M6, 4 threads) — Q4 verdict

| | weights | peak RSS | load | decode | golden (teacher-forced, 36 pos) |
|---|---|---|---|---|---|
| f32 | — | — | — | — | 36 same, rel 2.8e-6, greedy 32/32 — PASS |
| **q8 mix** | 1936 MB | 2.17 GB | 0.7 s | **56.7 tok/s** | 35 same + 1 near-tie, 0 wrong, min cos 0.994 — **PASS** |
| q4 | 1231 MB | 1.46 GB | 2.9 s | 66.4 tok/s (+17%) | 30 same, **5 wrong**, pos 0 cos 0.06 — FAIL |

Recipes tried (accuracy only, so run in a Linux VM): keeping `w2`, layers 0–3, `w1,w3`, attention, or even all FFN
weights at Q8 still leaves 1–3 wrong positions; a full −8..7 range quantizer helped 1.7B by one position but made
0.6B worse, so it was reverted. **Decision: q8 stays the default; Q4 is not used until a better 4-bit format
(sub-block scales/mins, outlier columns, or calibration) passes golden.** Speed now comes from lossless methods.

### M2f — speculative decoding (`-d <draft> -k <n>`, `-m spec`)

The draft model (Qwen3-0.6B) guesses `k` tokens one by one; the target checks all of them in one batched pass
(`Transformer::verify`: `forward_batch` + one batched classifier matmul for every row) and keeps the longest prefix
it agrees with plus one token of its own. Greedy only (`-t 0`). `-m spec` generates the same number of tokens both
ways and requires **identical tokens** (it does: 128/128 for k = 1, 2, 3, 4).

First numbers (1.7B q8 target, 0.6B q8 draft, Linux VM on the M6, 4 threads, 128 tokens):

| k | accepted | tok/round | plain | speculative |
|---|---|---|---|---|
| 1 | 79% | 1.79 | 54.6 tok/s | 46.9 tok/s (0.86x) |
| 2 | 70% | 2.40 | 54.3 | 46.3 (0.85x) |
| 4 | 54% | 3.17 | 53.6 | 38.4 (0.72x) |

**Slower, for two measured reasons:**
- The draft is not cheap enough: 0.6B costs ~7.3 ms/token vs 17.5 ms for 1.7B (0.42x), because the 151,936-row
  classifier is a big part of the small model.
- Verify is not nearly free on the CPU: each extra token in the batch adds ~6 ms (2 tokens = 1.3x a single
  forward, 3 tokens = 1.7x). The batched matmul becomes compute-bound quickly.

Expected to pay off when the target is much bigger than the draft (4B/8B: draft ≈ 0.15–0.2x), or once verify is
cheap (Metal, or a fused multi-token CPU kernel). The code stays, off by default.

#### On the Mac, with Qwen3-4B (M6, 4 threads, 200 tokens)

| model q8 | weights | RSS | decode | batched prefill | golden |
|---|---|---|---|---|---|
| 0.6B | 670 MB | 0.87 GB | 129 tok/s | 344 tok/s | PASS (36/36) |
| 1.7B | 1.94 GB | 2.17 GB | 57.5 tok/s | 121 tok/s | PASS (35 + 1 near-tie) |
| 4B | 4.53 GB | 4.86 GB | 26.1 tok/s | 47 tok/s | FAIL by a hair: 34 + 1 near-tie + 1 flip where HF's own gap is 0.117 (min cos 0.987) |

4B f32 matches HF (rel 7.6e-6, greedy 32/32); 4B q4 fails like the smaller ones (3 wrong, pos 0 cos 0.23).

| target ← 0.6B draft | k | accepted | tok/round | speed-up |
|---|---|---|---|---|
| 1.7B | 1 / 2 / 4 | 70% / 62% / 45% | 1.70 / 2.25 / 2.81 | 0.80x / 0.71x / 0.58x |
| 4B | 1 / 2 / 4 | 91% / 90% / 82% | 1.91 / 2.79 / 4.30 | 1.04x / 1.06x / 1.04x |

Tokens identical in every run. With the 4B target the draft is cheap (22% of the time) and right 90% of the time,
yet verify takes 78%: checking 3 tokens costs ~2x one decode step. The batched matmul is compute-bound: ~7.4 ms of
int8 work per 1.7B token (~14 int8 MACs/cycle/core, far below what the NEON units can do), and 90% of batched
prefill time is in the matmuls.

A multi-token kernel (each weight vector loaded once for up to 4 tokens, per-token math unchanged, so results stay
bit-identical — unit test `multi_token_rows_bit_identical`) gives only +6% prefill: loads are not the bottleneck.
The CPU has `i8mm` (SMMLA: a 2x8 by 8x2 int8 block, 32 MACs per instruction, twice `sdot`), which suits batched
matmuls; Metal is the other route. Either is needed before speculative decoding pays off.

### M2h — `i8mm` (SMMLA) for batched matmuls

`smmla` multiplies a 2x8 int8 block by an 8x2 block (32 multiply-adds per instruction). Batched Q8 matmuls now
take two weight rows x two tokens per call (`rows2x2_mmla`, int8 and int16-plane activations; inline asm because
`vmmlaq_s32` is not stable Rust yet). Each group's int32 sum is exact and the float steps match the single-token
kernel, so results are **bit-identical** (unit test + prefill check). `CPURUN_NO_MMLA=1` turns it off.

Qwen3-1.7B q8, Linux VM on the M6, 4 threads:

| | before | `smmla` |
|---|---|---|
| batched prefill (191 tok) | 128 tok/s | **150 tok/s** (+17%) |
| verify 1 / 2 / 3 / 4 / 6 tokens (`CPURUN_VBENCH=1 -m spec`) | 17.9 / 22.8 / 27.2 / 34.6 / 49.9 ms | 17.9 / 22.1 / 28.4 / 34.3 / 49.9 ms |
| one decode step | 17.7 ms | 17.8 ms |

Small batches do not get faster: every extra token still adds ~5–7 ms, so speculative decoding stays below 1x on
1.7B (0.87–0.90x). Decode itself is at the memory roof already: 1.94 GB of weights every 17.5 ms ≈ 110 GB/s.
So on this CPU the remaining ways to decode faster are fewer bytes per token (a 4-bit format that passes golden)
or a much cheaper verify (GPU).

### M2i — Q4 that keeps the model's quality: importance matrix + outlier channels + Q8 for `wv`/`w2`

Why plain Q4 failed: at the first token (and wherever massive activations appear) a few input channels are
hundreds to millions of times larger than the median (measured: `w2` input of layer 2 has one channel 1.6e8x the
median). Q4 error on the weights that meet those channels swamps everything else.

1. **Importance matrix** (`-m calib`): run built-in calibration text (chat turns, English, Thai, code, notes;
   1,187 tokens, different from the golden prompt) through the Q8 model and record the mean x² of every input
   channel of every matmul → `<model>/imatrix.bin`. Q4 scales minimise the importance-weighted error
   (11 scales × least-squares refit per group).
2. **Outlier channels**: the 16 most important input channels of each Q4 matrix are kept exact in f32 and zeroed
   in the Q4 part (+2.5% size). This alone fixes position 0 (cosine 0.34 → 0.99).
3. **Recipe like llama.cpp Q4_K_M**: `wv` and `w2` stay Q8 (`CPURUN_Q4_KEEP=none` for Q4 everywhere).

Kernel: Q4 nibbles are used unsigned and the +8 offset is removed once per group as 8·Σx (precomputed when the
activations are quantized), exact in int32 — Q4 decode got faster (1.7B pure Q4: 62 → 68 tok/s in the VM).
Outlier channels are gathered once per matmul. Single-token, batched and speculative paths stay bit-identical.

Qwen3-1.7B, teacher-forced vs HF over 36 positions (Linux VM; KL = mean KL(HF‖ours) per token, nats):

| recipe | weights | decode (VM) | wrong | min cos | KL mean |
|---|---|---|---|---|---|
| q8 | 1936 MB | 53.9 tok/s | 0 | 0.994 | 0.0017 |
| old q4 | 1231 MB | 62 tok/s | 4 | 0.09 | 0.095 |
| q4 + imatrix | 1231 MB | | 3 | 0.34 | 0.065 |
| q4 + imatrix + 16 outliers | 1268 MB | 68.0 tok/s | 1 | 0.963 | 0.021 |
| **default q4** (+ `wv`,`w2` Q8) | **1468 MB** | **62.5 tok/s (+16%)** | 0–1 (gap 0.114) | 0.987 | **0.012** |

Qwen3-0.6B default q4: 0 wrong, min cos 0.983, KL 0.035 (PASS). For reference, llama.cpp reports KL around
0.03–0.06 for Q4_K_M on small models. The one remaining "wrong" on 1.7B is a position where HF itself is
nearly undecided (gap 0.114 vs the 0.1 near-tie line) — the 36-position test is too small to tell such
cases from real damage; a larger KL-based eval is the next quality gate.
Load is slower (Q4 quantizes at load: ~7 s for 1.7B in the VM) → quantized file cache.

### M2j — larger quality eval (`-m eval`) and Q4 cache

**Eval.** `scripts/eval_qwen.py` runs HF float32 over six documents (chat in English and Thai, prose in both,
code, arithmetic; ~1k tokens, different from the golden prompt and the calibration text) and stores, per
position, HF's top-64 logits and logsumexp (`golden_eval.bin`, small). `-m eval` feeds the same tokens and
reports KL(HF‖ours) (top-64 + one tail bucket: a tight lower bound of the full KL), its p99/max, and top-1
agreement (a flip where HF's own top-2 gap is < 0.1 counts as agreement). Thresholds, fixed before seeing
results and following common practice (llama.cpp: KL ~0.001 for Q8_0, ~0.03–0.06 for Q4_K_M):

| fmt | mean KL | top-1 agreement |
|---|---|---|
| f32 | ≤ 1e-4 | 100% |
| q8 | ≤ 0.01 | ≥ 97% |
| q4 | ≤ 0.05 | ≥ 90% |

The 36-position golden test stays (exact layer checks, f32 correctness), but one near-tie decides it, as
4B q8 shows (fails the same way with int16 activations, so it is weight rounding at a 0.117 gap).

**Q4 cache.** Q4 loading quantizes with the importance-weighted search (1.7B: ~5 s on the Mac, 17 s in the VM).
The result is written once to `<model>/q4.cache` (key: recipe env vars, outlier count, imatrix and
safetensors size+mtime; any change rebuilds; written to a temp file and renamed) and read back afterwards:
1.7B load 17 s → **0.87 s** (VM), identical output. `CPURUN_NO_CACHE=1` skips it.

#### Eval results on the Mac (780 positions, 6 docs)

| model | q8 KL / top-1 | q4 KL / top-1 | q4 vs q8: RAM, decode |
|---|---|---|---|
| 0.6B | 0.0021 / 99.1% PASS | 0.062 / 91.4% FAIL | 0.72 vs 0.87 GB, 135 vs 129 tok/s |
| 1.7B | 0.0029 / 99.4% PASS | 0.064 / 93.2% FAIL | 1.69 vs 2.17 GB, 63.5 vs 56 tok/s |
| **4B** | 0.0018 / 99.5% PASS | **0.039 / 94.2% PASS** | **3.48 vs 4.86 GB, 30.4 vs 26.0 tok/s**, load 0.3 s (cache) |

f32 eval on 0.6B: KL 0.00000, 100% — the eval itself is right. The larger eval is harsher than the 36-position
golden (1.7B q4: 0.012 there, 0.064 here; Thai and code are harder). Bigger models quantize better, as expected.
Decision: q8 for 0.6B/1.7B, **q4 for 4B**. Next for small-model Q4: more calibration text (1.2k tokens is small).

## M5 — 27B ternary (Bonsai, Qwen3.5/3.8 hybrid) on CPU — in progress

Goal: a 27B model in 8 GB RAM, CPU only, fast. Model: PrismML Ternary Bonsai 27B (`qwen35` GGUF, PTQ1_0
ternary at 1.75 bits/weight, 5.95 GB). Ideas borrowed from openset-llm (27B ternary on 8 GB x86 CPUs) and
the PrismML llama.cpp fork (reference implementation), re-implemented in Rust:

- `src/gguf.rs`: GGUF v3 reader (metadata, tensor table; weights stay in the mmap).
- `src/qwen35.rs`:
  - PTQ1_0 decode (5 trits per byte, 128 values + f16 scale per 28 bytes) and a NEON `sdot` kernel that
    decodes trits in registers (×3ⁿ, ×3 >> 8) against int8 activations; unit test vs an encoder ported
    from ggml-quants.c and vs plain f32 math.
  - PrismML Hadamard folding: folded weights take x' = H₁₀₂₄(s ⊙ x) (normalized Sylvester WHT per 1024
    block, explicit sign vectors per width; GDN `ssm_out` input permuted tiled→grouped first); token
    embedding rows are latent: h = s ⊙ (H z). FWHT unit test vs the explicit matrix.
  - Layers: 48 Gated DeltaNet (conv1d k=4 + SiLU, l2-norm q/k, decay = exp(a·softplus(α+dt)),
    β = σ(b), delta rule on a 128×128 state per value head, gated RMSNorm with SiLU(z)) and 16 gated full
    attention layers (q+gate interleaved per head, q/k RMSNorm, RoPE on 64 of 256 dims, θ = 1e7,
    output × σ(gate)); SwiGLU FFN 17408.
**First result on the Mac (M6, 4 threads): correct on the first run.** Against llama.cpp (CPU) over 230
positions: KL 0.00006, top-1 100% (230/230); greedy answer identical token for token ("The capital of
Thailand is Bangkok."). Decode 4.4 tok/s, peak RSS 6.0 GB (weights 5.94 GB, mmap). The ternary kernel is
compute-bound (trit decoding), far from the memory roof (5.94 GB at ~110 GB/s ≈ 18 tok/s).

Kernel v2: trits from two byte compares (u = [q≥86] + [q≥171]) instead of widening multiplies, and the
−1 offset taken out once per group as Σx (exact integers).

Mac, after kernel v2: 4 threads 4.84 tok/s (+10%); threads 2/6/8/10/12 → 2.8/6.6/7.3/7.8/**8.2 tok/s**;
ternary matmuls are 91–96% of the time. Kernel micro-benchmark (`cargo test --release kernel_speed --
--ignored --nocapture`): ~46 G weights/s per core whether the data fits in cache or not, i.e. ~11 cycles
per 128-weight block — the core's SIMD throughput, not memory. A v3 with fewer instructions (two blocks per
step, per-128 activations, hardware f16; `CPURUN_PTQ_V3=1`) is no faster, so instruction tweaks are done.
Real gains need fewer SIMD ops per weight: a table-lookup kernel (BitNet-style TL: `tbl` looks up
precomputed partial sums of 3 activations for 16 rows at once), or decoding once for several tokens
(prefill, speculative verify with the MTP head).

**TL kernel (`src/tl.rs`).** Three ternary weights = one of 27 combinations = sign + one of 14 codes. Per
activation triple a table of the 14 partial sums and their negations; `vqtbl2q_u8` looks up 16 rows at once
with index = code | 16·sign. Weights are repacked once into `<model>.tl` (6.0 GB, built in ~37 s, mmap'd;
layout per 16 rows × 128 values: 22×16 B code nibbles, 6×16 B sign bits, 16 f16 scales). Two variants:
- int8 tables (default, `CPURUN_TL=8`): activations quantized to ±42 so sums of three fit in int8; one lookup
  per triple and a widening add.
- int16 tables (`CPURUN_TL=16`): exact int8 activations, two lookups (low/high bytes) + byte interleave.
`CPURUN_TL=0` uses the PTQ1_0 kernel straight from the GGUF. Unit tests: both TL kernels equal the PTQ1_0
reference on the original bytes. Micro-benchmark (VM, 4 threads, 4096×5120): PTQ1_0 v3 ~146, TL16 ~200,
**TL8 ~275 G weights/s (1.9×)**.

Mac (12 threads, 2-doc eval vs llama.cpp):

| kernel | KL | top-1 | decode |
|---|---|---|---|
| PTQ1_0 v2 (`CPURUN_TL=0`) | 0.00006 | 100% | 7.95 tok/s |
| TL int16 | 0.00010 | 100% | 10.1 tok/s |
| **TL int8 (default)** | 0.00079 | 100% (5 near-ties) | **10.9–11.1 tok/s**, RSS 6.4 GB |

TL8 scales well (4 threads: 8.6 tok/s vs 4.8 for v2); "rest" grew to ~10% of the time. Next: fewer
fork-joins per token — matrices on the same input (w1+w3, q/k/v, qkv+z) share one rotation, one table
build and one parallel dispatch; tables are built serially (cheap); tiny GDN α/β matmuls run serially.

Fused dispatch on the Mac: **12.5 tok/s** (10 threads), same KL. Decode now reads the 6 GB at ~87 GB/s
during matmuls — close to the CPU memory roof; 6 vs 12 threads barely differ.

**Batched forward + MTP speculative decoding.**
- `tl::matmul_tok`: several tokens per weight load (indices decoded once, looked up in every token's
  tables); bit-identical to one token at a time (unit test for 1..6 tokens).
- `forward_batch(tokens, pos0, defer, all_logits)`: batched layers; DeltaNet conv + delta rule run
  sequentially in time. With `defer` the recurrent states are not touched (per-head scratch copies) and the
  layer inputs are kept; `commit(n)` replays the first n tokens into the real states — so a speculative
  verify can keep only the accepted prefix without snapshots of the 150 MB of states. `prefill` uses
  chunks of 8. `-m batch` checks: batched prefill, deferred verify logits and commit-then-continue are
  bit-identical to token-by-token (PASS in the VM; prefill 13× faster there).
- MTP head (`-d models/bonsai-27b.mtp.gguf`, Unsloth's Qwen3.8-27B sidecar, Q4_K/Q6_K → Q8, 425 MB):
  e = embed(t+1), x = eh_proj([enorm(e); hnorm(h_t)]), one gated-attention block with its own KV,
  shared_head_norm, then the main (ternary, rotated) output head. Q4_K/Q6_K dequant checked equal to
  gguf-py. Loop: draft k tokens with the MTP chain → verify [a, d1..dk] in one deferred batch → accept the
  matching prefix + 1 → commit → MTP K/V catch-up on the accepted positions with the true hidden states.
  `-m spec` compares with plain greedy (identical tokens required; PASS in the VM, 2/2 drafts accepted).

Mac results (batched + MTP): batched prefill **25 tok/s (17×)**, all bit-identity checks PASS, plain
decode 13.0 tok/s, KL unchanged. MTP: k=1 66% accepted, 1.04×; k=2 57%, 1.03×; k=3 41%, 0.85× — tokens
always identical. Verify is 90%+ of the time: checking 2 tokens costs ~1.45× one. Kernel micro-benchmark
(8192×5120): 1/2/3/4 tokens per weight load = 0.13/0.18/0.24/0.30 ms — each extra token adds ~42%, because
the single-token kernel is compute-bound too (≈14 SIMD ops per 96 weights; lookups+adds are ~6 of them, per
token). So on this CPU speculative decoding has little room: decode is limited by table-lookup throughput,
not by memory. Hoisting table loads out of the group loop changed nothing (kept).

**Usable as a chatbot.** Tokenizer built from the GGUF's own vocabulary and merges (byte-level BPE with
the "qwen35" pre-tokenizer regex, NFC, control tokens as specials; assembled as tokenizer.json in memory,
~0.2 s): identical ids to llama.cpp on all 6 eval documents (Thai, English, code) and the chat prompt.
`-m gen -i "text"` wraps text in the chat template; `-m serve` on a .gguf serves the OpenAI-compatible API
(`scripts/chat27.sh`). The prefix cache only continues when the cached tokens are a strict prefix of the new
prompt (recurrent state cannot rewind); otherwise the prompt is processed from the start (25 tok/s).

- `tools/llama_ref.cpp`: reference logits from the PrismML llama.cpp build (same `RIWEVAL1` format as the
  HF eval), `bench/mac_27b.sh` builds it, makes `<model>.eval.bin` and runs `-m eval` / `-m gen`.

### M5b — 27B as a chat server: cache, long context, thinking, tools

- **Multi-turn cache.** The server keeps the token sequence and, after each prefill, a snapshot of the
  recurrent (DeltaNet conv + state) memory (`Qwen35::snapshot/restore`). A follow-up turn whose prompt
  extends the last one only prefills the new tokens; `usage.prompt_tokens_details.cached_tokens` says
  how many were reused. Past assistant turns get the empty `<think>` block the template adds, so the
  history tokens match what was generated.
- **int8 K/V cache (default since M5e; `CPURUN_KV=f16` for the old one), `-c <ctx>` default 32768.**
  One f32 scale per 64 values: 34 KB per token instead of 64 KB, ~1.1 GB at a full 32k context, and
  only the part of the context in use takes memory. Mac, 2026-12-04: eval KL 0.00072 (f16: 0.00073),
  top-1 99.6%; decode 14.3 tok/s either way; a 12,330-token prompt (past the old 8192 limit) recalled
  the code buried in its middle, prefill 34.8 tok/s (355 s), peak RSS 6.8 GB. Before that:
- **f16 K/V cache, `-c <ctx>` (default 8192).** The 16 full-attention layers store K/V as f16
  (FCVTN/FCVTL): 64 KB per token, 0.5 GB at 8192. Recurrent layers need no K/V at all.
- **Chat template = the GGUF's own Jinja**, re-implemented and checked byte for byte against Jinja on
  4 cases (system, history, thinking on/off, tools, tool calls, tool results): `-m template -i <json>`.
- **Thinking** (`enable_thinking: true`): `reasoning_content` and `content` come back separately, also
  when streaming (reasoning deltas first).
- **Tool calls** (`tools: [...]`): the model's `<tool_call><function=…><parameter=…>` blocks are parsed
  into OpenAI `tool_calls` (`finish_reason: "tool_calls"`), and `role: "tool"` results go back in as
  `<tool_response>`. With tools, streaming sends the reply when it is complete.
- **Less serial work per matmul.** Rotation + quantization + lookup tables of the input were serial
  scalar code (~2.2 M input values per token). The tables are now built with NEON (3 multiply-adds per
  triple instead of 14×3 scalar ops), and inputs ≥ 8192 values are prepared on all cores
  (`CPURUN_PREP_PAR`). Bit-identical to the old path (test `prep_tl8_matches_serial_path`).

Mac (M6, 12 threads), 2026-12-03:

| check | result |
|---|---|
| eval with f16 K/V (2 docs, 230 pos) | KL 0.00069, top-1 100% — PASS (f32 K/V was 0.00079) |
| decode, `CPURUN_PREP_PAR` never / 8192 / always | 13.6 / **14.5** / 13.8 tok/s (was 13.0 before NEON tables) |
| multi-turn | turn 2: 38 of 66 prompt tokens from cache, remembers the name |
| thinking | reasoning 379 chars, answer "No … 17 × 23" |
| tool call (Thai question) | `get_weather{"city":"Chiang Mai","unit":"celsius"}`, then answers from the tool result (346 tokens cached) |
| long context | code buried in 4323 tokens recalled; prefill 24 tok/s (183 s) |
| server RSS | 6.4 GB with ctx 8192 |

Test: `bash bench/mac_27b.sh` runs `scripts/test_server.py` (cache reuse, thinking, tool call round
trip, streaming, recall of a code buried in ~3000 tokens) and the `CPURUN_PREP_PAR` comparison.

### M5c — prefill 2.5x: SMMLA GEMM for ternary weights (`src/tlmm.rs`)

The TL kernel (decode) is cheap per token but its work grows with every token, so batching 8 tokens
gave prefill only ~1.7x over decode. For prefill, each 16-row x 128-value weight block is now
decoded once (NEON: 3 table lookups per triple + 16x16 byte transposes) and multiplied with all
tokens of the step by SMMLA (int8 2x8·8x2, 32 MACs per instruction) in 8-row x 8-token register
tiles; activations are int8 with 127 levels per 128 values (TL uses 42), so it is also more exact.
Prefill steps are 128 tokens (`CPURUN_PREFILL_T`; `CPURUN_GEMM=0` = old path). Also for long prompts:
attention in prefill as small matrix products (4 queries x 4 rows score tiles, 4 queries x 16 dims
output tiles, K/V rows converted from f16 once per task; `CPURUN_ATTN=0` = old per-head loop), and the
DeltaNet delta rule in two passes over the state instead of four.

Mac (M6, 12 threads), 2026-12-04:

| | before | now |
|---|---|---|
| prefill, 734-token prompt | 16.9 tok/s (43 s) | **42 tok/s (17.5 s)** |
| prefill, ~3.6-4.3k-token prompt | 24 tok/s (4323 tok, 183 s) | **36.5 tok/s (3622 tok, 99 s)** |
| eval, batched path (KL / top-1) | 0.00069 / 100% (TL) | **0.00010 / 100%** |
| eval, token by token (decode path) | 0.00069 / 100% | 0.00073 / 100% |
| attention, 128 tokens at pos ~3500 (one layer) | 58 ms | 20 ms |
| GEMM 17408x5120, 128 tokens | — | 8.0 ms (1430 GMAC/s) |

Prefill is now ~80% ternary matmuls; the GEMM runs at ~40% of the SMMLA peak measured on one core
(303 GMAC/s), so that is where the next gain is (per-block scale epilogue, decode share).

### M5d — vs PrismML llama.cpp on the same Mac (M6, 24 GB, same GGUF), 2026-12-04

| | prefill (~512 tok) | decode | peak RAM |
|---|---|---|---|
| llama.cpp, GPU (Metal, `-ngl 99`) | 230 tok/s | 17.3 tok/s | 5.5 GB |
| llama.cpp, CPU only (`-ngl 0`, 12 threads) | 27.3 tok/s | 3.0 tok/s | 6.4 GB |
| **cpurun27, CPU only** | **~42 tok/s** (warm; 10.5 when the `.tl` file had been evicted) | **13.9 tok/s** | 6.1-6.4 GB |

On CPU cpurun27 decodes 4.6x faster and prefills ~1.5x faster than llama.cpp; its decode is 80% of
the Metal GPU's. The GPU still prefills ~5x faster.

### Daily use: private 27B chat on the Mac

1. Once: `bash scripts/move_tl_internal.sh` moves the 6 GB `<model>.tl` to `~/cpurun27-models` on the
   internal SSD (symlink left behind; the old copy stays as `.tl.old` until you delete it).
2. `bash scripts/chat27.sh` starts the server and opens the built-in chat page
   (`http://127.0.0.1:8080/`): streaming, Markdown, "think first" (thinking) toggle, stop button,
   history kept in the browser, speed and cache use under each answer. At start the server reads the
   weight file once in the background (`weights warm: … GB/s` in the log), so the first answer does
   not wait for the disk.
3. Other clients use `http://127.0.0.1:8080/v1` with any API key:
   - Continue (VS Code): `docs/continue-config.yaml` (chat/edit, not autocomplete).
   - Thinking: `enable_thinking: true`, `reasoning_effort` (`low` | `medium` default | `xhigh`; the
     template's own default xhigh made it think 4000+ tokens = 5 min on a CPU) and `thinking_budget`
     (default 2048 tokens; then `</think>` is forced and the model answers; 0 = no limit).
   - Open WebUI: `bash scripts/openwebui.sh` (needs `uv`), with title/tag/follow-up generation turned
     off, because the server answers one request at a time.

### M5f — faster prefill GEMM: scales folded per 1024-value span

The GEMM converted int32 sums to float after every 128-value block (each block has its own f16
scale). Now each block scale is folded into its int8 weights (trit·m, m = round(127·d/D), D = the
row's largest scale in the 1024-value span, error <= 0.4% per block scale) and activations get one
scale per 1024 values, so the int32 sums run over 1024 values before one float step
(`CPURUN_GEMM_EXACT=1` = per-128 scales). Prefill steps are now 256 tokens. Attention Q·K uses SMMLA on
the int8 K cache. Mac (M6, 12 threads), 2026-12-04:

| | before | now |
|---|---|---|
| GEMM 17408x5120, 128 tokens | 1430 GMAC/s | 1601 GMAC/s |
| prefill, ~730-token prompt | 42 tok/s | **50.6 tok/s** (256-token steps) |
| prefill, 12,330-token prompt | 355 s (34.8 tok/s) | **303 s (40.7 tok/s)**, recall OK |
| eval KL, prefill path | 0.00012 (exact) | 0.00015, top-1 100% |

12k-token time split: ternary matmuls 73%, attention 15%, DeltaNet 8%, rest 4%.

### M5g — decode: spinning worker pool + software prefetch

`bench/mac_probe.sh` on the M6: DRAM read 163 GB/s; the decode (TL) kernel runs at ~151-171 GB/s
of weights when they are in cache but 68-124 GB/s when streamed from DRAM (as in real decode); a
rayon fork-join after 50 us of serial work costs ~38 us (idle threads go to sleep), and decode does
~450 of them per token. Two changes, both bit-identical:
- `src/spin.rs`: a small pool whose workers spin while work keeps coming (park after 2 ms idle) and
  take tasks one index at a time (P/E cores balance themselves); used for the decode-sized parallel
  loops (TL matmuls, attention heads, DeltaNet heads, conv, α/β). Fork-join 38.7 us -> 1.5 us.
  `CPURUN_SPIN=0` = rayon. Decode 14.6 -> 15.1 tok/s.
- Software prefetch one 480-byte block ahead per weight stream in the TL kernel (`CPURUN_PF`, default
  1): streamed 124 -> 133 GB/s, decode ~15.4-15.6 tok/s.

Decode now reads ~6 GB of weights per token at ~95-105 GB/s effective; the practical ceiling on this
machine is ~17-18 tok/s.

### Benchmark + eval against other servers (`eval/compare.py`, `bench/mac_compare.sh`)

One script measures any OpenAI-compatible server the same way (thinking off, temperature 0):
speed (first-token time and prefill tok/s at ~0.5k/2k/8k-token prompts, decode tok/s), GSM8K math,
MMLU (23 subjects), Thai O-NET exam (typhoon-ai/thai_exam, 5 choices), and 8 tool-calling cases
(English + Thai). Question sets are pinned in `eval/data/`. `bench/mac_compare.sh` runs it against
cpurun27, llama.cpp with Metal and llama.cpp CPU-only on the same GGUF and writes
`bench/compare/summary.md` (`QUICK=1` for fewer questions, `ONLY="cpurun gpu"` for a subset).

### M5h — prompt states on disk (agent sessions, several conversations)

The DeltaNet layers cannot rewind, so the in-memory cache only helps when the new prompt continues
the last one. Now the server also writes prompt states to disk (`~/.cpurun27/state/<model>/`):
K/V rows + recurrent state after (1) the system message, (2) the start of the last turn and (3) the
whole prompt, for prompts of 1024+ tokens. A request continues from the longest saved state that its
prompt starts with: a new conversation with the same long system prompt and tool list, a follow-up
after other conversations ran in between, a re-sent prompt with a changed last message, or any of
these after a restart. Up to 8 states / 8 GB, least recently used dropped first (`CPURUN_STATE=0` off,
`CPURUN_STATE_DIR`, `CPURUN_STATE_SLOTS`, `CPURUN_STATE_GB`, `CPURUN_STATE_MIN`). A state is ~157 MB + 35 KB per
token (int8 K/V). The prompt-end state is written after the reply has been sent. Test:
`bench/mac_state.sh`. Mac, 2026-12-04, agent-style prompt of ~3.7k tokens (system + 14 tools):
cold 95.8 s; new conversation with the same system prompt 3.1 s (3672 of 3694 tokens from disk,
31x); follow-up of the first conversation after another one ran 6.8 s (14x); after a server restart
3.3 s. A 285 MB state is written in ~0.07 s and read in 0.02-0.06 s.

### M5i — speculative decoding with the MTP head, revisited

Batches below 16 tokens (`SMALL_BATCH`) now run exactly the single-token paths (TL kernel, per-head
attention, spinning pool for the element-wise work); before, 4+ token verify batches took prefill
paths (rayon wake-ups, grouped attention with int8 Q), which made them slow and not bit-exact.
Mac (M6), `bench/mac_spec.sh`, all outputs identical to plain greedy:

| | plain | k=1 | k=2 | k=3 | k=4 |
|---|---|---|---|---|---|
| verify cost (x one token) | 1.00 | 1.17 | 1.44 | 1.86 | 2.63 |
| story, tok/s (accepted) | 9.6 | 10.5 (57%) | 10.3 (38%) | 8.4 | 6.6 |
| code rewrite, tok/s (accepted) | 10.5 | 15.7 (94%) | 16.6 (86%) | **17.7 (88%), 1.68x** | 14.6 |

One MTP draft step costs 0.09x a token. Now: adaptive k (default, `-k 0`): each round picks the k with the most
expected tokens per unit of time from a decaying estimate of the acceptance rate and the measured
verify costs (`CPURUN_SPEC_COST`). In the server (`-d <mtp.gguf>`, on by default in `chat27.sh`,
`MTP=0` off) temperature-0 requests use it, including thinking with a budget (rounds never run
past the budget, so the reply is exactly the plain one); `CPURUN_SPEC=0` off. Test:
`bench/mac_spec_server.sh`. (Plain decode was ~10 tok/s in these runs instead of the
usual ~15: the machine was slower that evening, so the ratios are the useful part.)

### M5j — adaptive k fixed, 4-bit MTP head, RAM report, split decode attention (2026-12-04)

- Adaptive k: a neighbour k within 15% of the best gets re-tried after 16 rounds, and per-depth
  acceptance has a 2-round prior (one early miss no longer reads as 0% forever). Code rewrite now runs
  mostly k=2-3 (2.9-3.6 tokens per round, 1.28-1.34x per request); the limit is the verify cost, not k.
- MTP head as Q4 by default (`CPURUN_MTP_Q=q8` for int8): 265 MB instead of 478, same acceptance. Its
  weights are converted in 1M-value pieces (full f32 copies stayed dirty in macOS malloc: 812 MB) and
  its K/V lives in an anonymous mapping (268 MB were resident from the start): anonymous memory after
  loading 1597 -> 578 MB.
- RAM report on server start and after every request (mincore per buffer + process footprint).
- Decode attention over int8 K/V split into 128-position blocks per KV head (one K/V conversion for
  all 6 query heads, registers for the sums, blocks merged in a fixed order, so verify = decode bit
  for bit): 12k context 32.7 -> 16.1 ms/token of attention, decode 8.6-9.0 -> 10.7 tok/s
  (`bench/mac_long_decode.sh`); KL 0.00077, top-1 100%. `CPURUN_ATTN_DEC=0` for the old path.
- `src/spin.rs`: idle workers no longer spin 2 ms after every 50 ms timeout (an idle server used ~0.4 core).

### M5k — Ternary Bonsai 2.5 27B (2026-12-04)

`prism-ml/Ternary-Bonsai-2.5-27B-GGUF`, file `Ternary-Bonsai-2.5-27B-PTQ1_0-mtp.gguf` (same architecture,
format and chat template as Bonsai 2; the MTP head is built in as block 64, Q4_0). Changes: main model
layers = block_count − nextn_predict_layers, Q4_0/Q8_0 dequant, MTP pages released only for its own
tensors (`-d` may name the model file itself). Tokenizer identical to llama.cpp, KL 0.00087, top-1
99.6%, all server tests pass. MTP with the head trained for 2.5: code rewrite 96% accepted, **1.53x**;
thinking 1.19x, story 1.18x, Thai 1.03x; outputs identical to plain greedy.

```bash
target/release/cpurun27 models/bonsai-2.5-27b-mtp.gguf -m serve -d models/bonsai-2.5-27b-mtp.gguf
```

## M3 — OpenAI-compatible server

```bash
target/release/cpurun27 models/qwen3-0.6b -q q8 -m serve -P 8080 -j 4      # -H 0.0.0.0 to listen on the LAN
```

| endpoint | notes |
|---|---|
| `GET /v1/models` | one model, id = directory name (+ `-q8`) |
| `POST /v1/chat/completions` | `messages`, `max_tokens`, `temperature` (default 0.7), `top_p` (0.9), `seed`, `stream`; Qwen chat template; thinking off unless `"enable_thinking": true` (or `chat_template_kwargs.enable_thinking`) |
| `POST /v1/completions` | raw `prompt` (also works for llama2.c `.bin` models) |

Streaming is SSE (`data: {...}` chunks, then `data: [DONE]`); a client that disconnects stops generation.
`usage.prompt_tokens_details.cached_tokens` reports the prefix-cache hit.

```bash
curl -s localhost:8080/v1/chat/completions -H 'content-type: application/json' \
  -d '{"messages":[{"role":"user","content":"What is the capital of Thailand?"}],"temperature":0}'
```

```python
from openai import OpenAI
c = OpenAI(base_url="http://127.0.0.1:8080/v1", api_key="none")
for ch in c.chat.completions.create(model="qwen3-0.6b-q8", messages=[{"role": "user", "content": "Hello"}], stream=True):
    if ch.choices and ch.choices[0].delta.content:
        print(ch.choices[0].delta.content, end="", flush=True)
```

**Design.** One model, one KV cache, requests run one at a time behind a mutex (axum + tokio for HTTP,
generation on a blocking thread, the model itself on the rayon pool).
**Prefix cache:** the server remembers which tokens are in the KV cache; a new request reuses the longest common
prefix and only prefills the rest. In a multi-turn chat the reuse stops at the previous assistant turn, because
the template pre-fills an empty `<think>` block when generating but history is re-sent without it (as Qwen's own template does).

Tested with curl and the official `openai` Python client (non-stream, stream, multi-turn), Linux VM, 4 threads:

```
request: prompt 33 tok (0 reused from cache, 33 prefilled at 291 tok/s) | 7 generated at 113.8 tok/s | stop
request: prompt 27 tok (14 reused from cache, 13 prefilled at 280 tok/s) | 11 generated at 121.4 tok/s | stop
request: prompt 61 tok (20 reused from cache, 41 prefilled at 360 tok/s) | 20 generated at 117.4 tok/s | stop
```

## Layout

| file | what it does |
|---|---|
| `src/main.rs` | CLI, generation loop, tok/s stats, `check` and `golden` modes |
| `src/model.rs` | loads llama2.c `.bin` (mmap, zero-copy) or HF safetensors, and runs the forward pass |
| `src/kernels.rs` | dot / matmul / rmsnorm / softmax — the f32 **reference** kernels |
| `src/quant.rs` | Q8 weights + activations, NEON int8 dot |
| `src/text.rs` | text in/out for both formats (own BPE or HF `tokenizers`) |
| `src/server.rs` | OpenAI-compatible HTTP server, prefix cache |
| `src/tokenizer.rs` | BPE encode / decode for llama2.c `tokenizer.bin` |
| `src/sampler.rs` | greedy, temperature, top-p |
| `src/gguf.rs` | GGUF v3 reader (metadata, tensor table; data stays in the mmap) |
| `src/qwen35.rs` | Bonsai 27B (Qwen3.5/3.8 hybrid): DeltaNet + gated attention, K/V int8, batched/deferred forward, MTP head + speculative decoding, prompt states, RAM report |
| `src/tl.rs` | ternary table-lookup kernel (decode), `.tl` repacked weights |
| `src/tlmm.rs` | ternary SMMLA GEMM (prefill) |
| `src/spin.rs` | spinning worker pool for decode-sized parallel work |
| `src/spec.rs` | speculative decoding with a separate draft model (small Qwen3) |
| `eval/` | `compare.py` (speed + GSM8K/MMLU/Thai O-NET/tools vs other servers), server tests |
| `bench/mac_*.sh` | one Mac benchmark each; logs in `bench/mac/*-latest.log` |
| `scripts/` | model downloads, golden tests (llama2.c, HF transformers) |

## Roadmap

- [x] **M0** — port llama2.c to Rust, f32, rayon-parallel matmul + attention
- [x] **M0.5** — default threads = P-cores, `-j` flag, per-section time breakdown, thread-sweep bench (`bash bench/threads.sh`)
- [x] **M1** — real model: Qwen3-0.6B from safetensors, HF `tokenizers`, golden test vs `transformers` per layer (f32 PASS)
- [x] **M1.5a** — Q8 activation outliers at position 0: int16 activations for the FFN gate/up input (`-a mix`, default)
- [x] **M1.5b** — batched prefill (chunks of 64 tokens), bit-identical to token-by-token, 2–2.7× faster prompt processing
- [ ] **M1.5c** — faster batched kernels (register blocking, `sdot`, or Accelerate/AMX for f32)
- [x] **M2a** — Q8 weights (`-q q8`): int8 groups of 32, quantized at load time, NEON `vmull_s8` + `vpadalq_s16` dot; quality check with `-m check`
- [x] **M2b** — `sdot` (dotprod) kernel: +60% batched prefill with int8 activations, +4–6% decode
- [x] **M2c** — int16 activations as two int8 planes on `sdot`: `mix` as fast as int8; teacher-forced golden test
- [x] **M2d** — Q4 weights + per-layer formats: kernels correct, but no gain worth the quality loss on 0.6B
- [x] **M2e** — sharded safetensors, streaming quantization, bf16 mmap embedding: peak RSS ≈ weights + ~100 MB; Qwen3-1.7B runs
- [x] **M2e2** — golden on 1.7B (Mac): q8 PASS, Q4 FAIL → q8 stays default
- [x] **M2f** — speculative decoding (greedy, exact): 0.6B → 1.7B 0.80x, 0.6B → 4B 1.06x on CPU; verify too expensive
- [x] **M2h** — `i8mm` SMMLA batched matmul: prefill +17%, bit-identical; small-batch verify unchanged
- [x] **M2i** — Q4 with importance matrix + outlier channels + Q8 wv/w2: KL 0.012 (old q4 0.095), +16% decode, −24% RAM
- [x] **M2j** — `-m eval` (KL over ~1k tokens) as quality gate; Q4 cache: load 17 s → 0.9 s
- [ ] quantized file cache (mmap, load in ms); KV cache f16
- [ ] **M2g** — ternary weights
- [x] **M3** — OpenAI-compatible server (axum): chat/completions, SSE streaming, Qwen chat template, prefix cache
- [ ] **M3b** — keep thinking blocks in history for longer cache reuse; several sequences in one batch (multi-user)
- [ ] **M3c** — speculative / MTP decoding with batched verify (reuses `matmul_batch`)
- [ ] **M5** — 27B ternary on CPU: correctness vs llama.cpp, then speed (target ≥ 17 tok/s, 8 GB)
- [ ] **M4** — Metal kernels

## Notes

- Decode reads every weight once per token, so speed ≈ memory bandwidth ÷ model size.
  Beating that needs fewer weight reads per token: smaller weights (quantization) or more tokens per read (batching, speculative decoding).
- stories15M is so small that thread overhead dominates; use stories110M to judge speed-ups.
