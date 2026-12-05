| | cpurun27-cpu | llama.cpp-cpu | llama.cpp-gpu |
|---|---|---|---|
| prefill, prompt #1 (tok, first token s, tok/s) | 520 tok: 10.0 s, 52.0 | 520 tok: 18.41 s, 28.2 | 520 tok: 2.83 s, 184.0 |
| prefill, prompt #2 (tok, first token s, tok/s) | 1960 tok: 42.66 s, 45.9 | 1960 tok: 70.55 s, 27.8 | 1960 tok: 9.0 s, 217.8 |
| prefill, prompt #3 (tok, first token s, tok/s) | 7876 tok: 171.53 s, 45.9 | - | 7876 tok: 37.21 s, 211.7 |
| decode tok/s (shortest prompt) | 13.75 | 6.22 | 17.79 |
| gsm8k accuracy (95% CI) | 80% ±19 (12/15, 404 s) | - | 80% ±19 (12/15, 294 s) |
| mmlu accuracy (95% CI) | 77% ±15 (23/30, 328 s) | - | 63% ±16 (19/30, 50 s) |
| thai accuracy (95% CI) | 72% ±17 (18/25, 107 s) | - | 72% ±17 (18/25, 36 s) |
| tools accuracy (95% CI) | 100% ±16 (8/8, 102 s) | - | 100% ±16 (8/8, 28 s) |
| peak RAM | 7202 MB | 8045 MB | 7414 MB |
