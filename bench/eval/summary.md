| | bonsai27-cpurun27 | bonsai9-cpurun27 | qwen9-q4km-llamacpp |
|---|---|---|---|
| prefill, prompt #1 (tok, first token s, tok/s) | 520 tok: 10.69 s, 48.7 | 520 tok: 3.24 s, 160.4 | 520 tok: 5.78 s, 89.9 |
| prefill, prompt #2 (tok, first token s, tok/s) | 1960 tok: 41.12 s, 47.7 | 1960 tok: 12.73 s, 153.9 | 1960 tok: 22.79 s, 86.0 |
| prefill, prompt #3 (tok, first token s, tok/s) | 7876 tok: 178.44 s, 44.1 | 7876 tok: 57.25 s, 137.6 | 7876 tok: 99.53 s, 79.1 |
| decode tok/s (shortest prompt) | 15.77 | 38.86 | 13.67 |
| gsm8k accuracy (95% CI) | 94% ±3 (189/200, 4483 s) | 94% ±3 (187/200, 1597 s) | 96% ±3 (191/200, 6698 s) |
| mmlu accuracy (95% CI) | 82% ±4 (234/285, 1046 s) | 70% ±5 (201/285, 291 s) | 81% ±5 (230/285, 443 s) |
| thai accuracy (95% CI) | 58% ±8 (94/162, 845 s) | 44% ±8 (71/162, 198 s) | 60% ±7 (97/162, 416 s) |
| tools accuracy (95% CI) | 100% ±7 (24/24, 385 s) | 96% ±10 (23/24, 128 s) | 96% ±10 (23/24, 80 s) |
| peak RAM | 7498 MB | 2549 MB | 10203 MB |
