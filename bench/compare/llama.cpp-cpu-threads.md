# llama.cpp (PrismML fork) on the CPU: thread sweep

llama-bench -ngl 0 -t 2,4,6,8,10,12 -p 512 -n 64 -r 2, Bonsai 2.5 27B, Apple M6 (2 super + 4 performance + 6 efficiency cores).

| threads |            test |                  t/s |
| ------: | --------------: | -------------------: |
|       2 |           pp512 |         25.82 ± 0.10 |
|       2 |            tg64 |          2.00 ± 0.05 |
|       4 |           pp512 |         28.52 ± 0.12 |
|       4 |            tg64 |          3.30 ± 0.08 |
|       6 |           pp512 |         27.29 ± 0.52 |
|       6 |            tg64 |          4.15 ± 0.00 |
|       8 |           pp512 |         23.60 ± 1.05 |
|       8 |            tg64 |          4.94 ± 0.01 |
|      10 |           pp512 |         25.80 ± 0.63 |
|      10 |            tg64 |          5.69 ± 0.05 |
|      12 |           pp512 |         25.90 ± 0.36 |
|      12 |            tg64 |          5.84 ± 0.04 |
