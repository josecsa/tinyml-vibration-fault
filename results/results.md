9346 windows of 1024 samples (85 ms at 12 kHz), 10 classes. Model: MLP 64 → 32 → 16 → 10, 2778 parameters, 3242 bytes in int8. Mean ± std over 3 seeds.

| Protocol | Test windows | Float | int8 | int8, noise-trained |
|---|---:|---:|---:|---:|
| Same loads, time split (80/20 per recording) | 1853 | 100.00 % | 100.00 % | 100.00 % |
| Unseen load: train on the other loads, test 0 hp | 2248 | 96.62 ± 0.88 % | 96.56 ± 0.85 % | 98.46 ± 0.53 % |
| Unseen load: train on the other loads, test 1 hp | 2365 | 100.00 % | 100.00 % | 99.94 ± 0.08 % |
| Unseen load: train on the other loads, test 2 hp | 2363 | 100.00 % | 100.00 % | 100.00 % |
| Unseen load: train on the other loads, test 3 hp | 2370 | 99.96 % | 99.96 % | 99.97 % |
| One load only: train 0 hp, test 1 to 3 hp | 7098 | 95.90 ± 0.33 % | 95.81 ± 0.27 % | 96.52 ± 1.24 % |

Robustness to sensor noise (white noise added to the 3 hp test windows; model trained on 0 to 2 hp):

| SNR | int8 | int8, noise-trained |
|---|---:|---:|
| clean | 99.92 % | 99.92 % |
| 20 dB | 46.62 % | 99.92 % |
| 10 dB | 26.88 % | 99.62 % |
| 5 dB | 19.96 % | 98.52 % |
| 0 dB | 19.37 % | 94.35 % |

Cortex-M4F build (`arm-none-eabi-gcc -Os`, engine + model + `main.c`): **14.3 KB flash, 12.6 KB RAM**.
