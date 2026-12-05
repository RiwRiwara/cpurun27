# Pinned eval questions

Fixed subsets so every backend is asked exactly the same questions (`eval/compare.py`).

| file | source | license |
|---|---|---|
| `gsm8k.jsonl` | [openai/gsm8k](https://huggingface.co/datasets/openai/gsm8k) (first 200 of the test split) | MIT |
| `mmlu.jsonl` | [cais/mmlu](https://huggingface.co/datasets/cais/mmlu) (5 questions from each of the 57 subjects, 285) | MIT |
| `thai_onet.jsonl` | [typhoon-ai/thai_exam](https://huggingface.co/datasets/typhoon-ai/thai_exam) (O-NET test split, all 162, 5 choices) | Apache-2.0 |
| `humaneval.jsonl` | [openai/openai_humaneval](https://huggingface.co/datasets/openai/openai_humaneval) (all 164; the answer is run against the dataset's own tests, pass@1, greedy) | MIT |
| `spec_code.py` | written for this project: the code-rewrite prompt of the speculative decoding test | Apache-2.0 |
| `tool_cases.json` | written for this project: 24 tool-call requests (14 English, 10 Thai, 4 that need no tool) | Apache-2.0 |
| `thai_prompts.json` | written for this project: the Thai prompts the eval and test scripts send | Apache-2.0 |
| `eval_docs.txt`, `calib_docs.txt` | written for this project: texts for the KL check vs llama.cpp and for calibration | Apache-2.0 |

Rebuild the question files with `python3 scripts/build_eval_data.py` (deterministic: same rows every time).
