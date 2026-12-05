| | llama.cpp-cpu | llama.cpp-gpu | cpurun27-cpu |
|---|---|---|---|
| prefill, prompt #1 (tok, first token s, tok/s) | 520 tok: 17.9 s, 29.1 | 520 tok: 2.83 s, 183.6 | 520 tok: 10.52 s, 49.4 |
| prefill, prompt #2 (tok, first token s, tok/s) | 1960 tok: 68.21 s, 28.7 | 1960 tok: 9.17 s, 213.8 | 1960 tok: 42.03 s, 46.6 |
| prefill, prompt #3 (tok, first token s, tok/s) | - | 7876 tok: 37.33 s, 211.0 | 7876 tok: 180.89 s, 43.5 |
| decode tok/s (shortest prompt) | 4.53 | 14.97 | 11.73 |
| gsm8k accuracy | - | 80% (12/15, 294 s) | 80% (12/15, 404 s) |
| mmlu accuracy | - | 63% (19/30, 50 s) | 63% (19/30, 108 s) |
| thai accuracy | - | 72% (18/25, 36 s) | 72% (18/25, 107 s) |
| tools accuracy | - | 100% (8/8, 28 s) | 100% (8/8, 102 s) |
| peak RAM | 8567 MB | 11882 MB | 6720 MB |
