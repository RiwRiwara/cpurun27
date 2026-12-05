"""Quality eval reference: HF float32 next-token distributions over ~1k tokens of varied text.

Writes <model_dir>/golden_eval.bin (little-endian):
  b"RIWEVAL1", u32 n_docs, u32 K
  per doc: u32 n, n x u32 token ids, then for each of the n positions:
           f32 logsumexp of HF's logits, K x u32 top-K token ids, K x f32 their logits
`cpurun27 <dir> -m eval -q <fmt>` feeds the same tokens (teacher-forced) and reports KL(HF || ours)
(top-K + tail bucket, a tight lower bound of the full KL) and top-1 agreement.
The text is deliberately different from both the golden prompt and the calibration text.

Usage: .venv/bin/python scripts/eval_qwen.py [model_dir]
"""

import os
import struct
import sys

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

K = 64
# the six documents (English and Thai chat, prose, code, numbers) are shared with tools/llama_ref.cpp
DOCS_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "eval", "data", "eval_docs.txt")
DOCS = open(DOCS_FILE, encoding="utf-8").read().split("\n----8<----\n")

model_dir = sys.argv[1] if len(sys.argv) > 1 else "models/qwen3-0.6b"
tok = AutoTokenizer.from_pretrained(model_dir)
model = AutoModelForCausalLM.from_pretrained(model_dir, torch_dtype=torch.float32, attn_implementation="eager").eval()

out_path = f"{model_dir}/golden_eval.bin"
total = 0
with open(out_path, "wb") as f:
    f.write(b"RIWEVAL1" + struct.pack("<II", len(DOCS), K))
    for doc in DOCS:
        ids = tok(doc, add_special_tokens=False)["input_ids"]
        with torch.no_grad():
            logits = model(torch.tensor([ids])).logits[0].float()  # [n, vocab]
        lse = torch.logsumexp(logits, dim=-1)
        top = torch.topk(logits, K, dim=-1)
        f.write(struct.pack("<I", len(ids)) + struct.pack(f"<{len(ids)}I", *ids))
        for p in range(len(ids)):
            f.write(struct.pack("<f", lse[p].item()))
            f.write(struct.pack(f"<{K}I", *top.indices[p].tolist()))
            f.write(struct.pack(f"<{K}f", *top.values[p].tolist()))
        total += len(ids)
print(f"saved {out_path}: {len(DOCS)} docs, {total} positions, top-{K}")
