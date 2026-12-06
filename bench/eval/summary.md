| | bonsai27-1bit-cpurun27 | bonsai27-cpurun27 | bonsai9-cpurun27 | qwen9-q4km-llamacpp |
|---|---|---|---|---|
| prefill, prompt #1 (tok, first token s, tok/s) | - | 520 tok: 8.64 s, 60.2 | 520 tok: 2.99 s, 174.1 | 520 tok: 5.78 s, 89.9 |
| prefill, prompt #2 (tok, first token s, tok/s) | - | 1960 tok: 35.0 s, 56.0 | 1960 tok: 12.01 s, 163.2 | 1960 tok: 22.79 s, 86.0 |
| prefill, prompt #3 (tok, first token s, tok/s) | - | 7876 tok: 162.85 s, 48.4 | 7876 tok: 58.71 s, 134.1 | 7876 tok: 99.53 s, 79.1 |
| decode tok/s (shortest prompt) | - | 17.36 | 42.87 | 13.67 |
| gsm8k accuracy (95% CI) | 94% ±3 (189/200, 2907 s) | 94% ±3 (189/200, 4483 s) | 94% ±3 (187/200, 1597 s) | 96% ±3 (191/200, 6698 s) |
| mmlu accuracy (95% CI) | 68% ±5 (195/285, 3038 s) | 82% ±4 (234/285, 1046 s) | 70% ±5 (201/285, 291 s) | 81% ±5 (230/285, 443 s) |
| thai accuracy (95% CI) | 29% ±7 (47/162, 641 s) | 58% ±8 (94/162, 845 s) | 44% ±8 (71/162, 198 s) | 60% ±7 (97/162, 416 s) |
| tools accuracy (95% CI) | 92% ±12 (22/24, 274 s) | 100% ±7 (24/24, 385 s) | 96% ±10 (23/24, 128 s) | 96% ±10 (23/24, 80 s) |
| humaneval accuracy (95% CI) | 87% ±5 (142/164, 2365 s) | 92% ±4 (151/164, 2484 s) | 87% ±5 (143/164, 1181 s) | 86% ±5 (141/164, 2623 s) |
| peak RAM | 4302 MB | 7425 MB | 2440 MB | 10203 MB |
