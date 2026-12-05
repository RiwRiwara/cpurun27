"""Golden reference for Qwen3 from HF transformers (float32, CPU).

Writes into the model directory:
  golden.json : prompt, token ids, shapes, greedy continuation ids
  golden.f32  : little-endian f32 = hidden[n_layers, T, dim] then logits[T, vocab]
  golden_full.f32 : logits[T + GEN - 1, vocab] for prompt + greedy continuation, teacher-forced
                    (position T-1+k predicts gen_ids[k]); lets a quantized engine be checked
                    position by position without one near-tie flip derailing the rest

hidden[l] is the residual stream after layer l. HF appends the *final-norm*
output as its last hidden state, so hidden[n_layers-1] is already normalized.

Usage: .venv/bin/python scripts/golden_qwen.py [model_dir] [prompt]
"""

import json
import sys

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

model_dir = sys.argv[1] if len(sys.argv) > 1 else "models/qwen3-0.6b"
prompt = sys.argv[2] if len(sys.argv) > 2 else "The capital of France is"
GEN = 32

torch.manual_seed(0)
tok = AutoTokenizer.from_pretrained(model_dir)
model = AutoModelForCausalLM.from_pretrained(
    model_dir, torch_dtype=torch.float32, attn_implementation="eager"
).eval()

ids = tok(prompt, add_special_tokens=False)["input_ids"]
x = torch.tensor([ids])
with torch.no_grad():
    out = model(x, output_hidden_states=True)
    gen_out = model.generate(
        x, max_new_tokens=GEN, do_sample=False, output_logits=True, return_dict_in_generate=True
    )
gen = gen_out.sequences

hs = out.hidden_states  # (n_layers + 1) x [1, T, dim]; [0] = embeddings
n_layers = len(hs) - 1
hidden = torch.stack(hs[1:], dim=0)[:, 0]  # [n_layers, T, dim]
logits = out.logits[0]  # [T, vocab]

base = f"{model_dir}/golden"
with open(base + ".f32", "wb") as f:
    f.write(hidden.numpy().astype("<f4").tobytes())
    f.write(logits.numpy().astype("<f4").tobytes())

gen_ids = gen[0, len(ids):].tolist()
# generate's raw logits at step k are the prediction at position T-1+k, computed on HF's own
# greedy tokens: together with the prompt logits that is the teacher-forced sequence
full_logits = torch.cat([logits[:-1], torch.stack([l[0] for l in gen_out.logits])])  # [T + GEN - 1, vocab]
with open(base + "_full.f32", "wb") as f:
    f.write(full_logits.numpy().astype("<f4").tobytes())
meta = {
    "prompt": prompt,
    "ids": ids,
    "n_layers": n_layers,
    "dim": hidden.shape[-1],
    "vocab": logits.shape[-1],
    "gen_ids": gen_ids,
    "gen_text": tok.decode(gen_ids),
    "full_len": full_logits.shape[0],
}
with open(base + ".json", "w") as f:
    json.dump(meta, f, ensure_ascii=False, indent=1)

print(f"tokens {ids}")
print(f"greedy: {prompt}{meta['gen_text']}")
print(f"saved {base}.json / {base}.f32  (layers={n_layers}, T={len(ids)}, dim={meta['dim']}, vocab={meta['vocab']})")
