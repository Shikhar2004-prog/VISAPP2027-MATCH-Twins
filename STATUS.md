# Status (2026-11-14 04:49 UTC)

**Jobs:** 99 finished (4 failed), 16 running, 1 queued.

Running now:

- `python 03_probe.py llavaov7b gqa_eval main --bs 8`
- `python 03_probe.py qwen25vl3b gqa_eval ops --n 600 --adapter /storage/shikhar/visapp_pos/ckpt/qwen25vl3b_match_m2d1t1 --tag match_m2d1t1`
- `python 03_probe.py qwen25vl3b pope_eval ops --n 600 --adapter /storage/shikhar/visapp_pos/ckpt/qwen25vl3b_match_m2d1t1 --tag match_m2d1t1`
- `python 03_probe.py qwen25vl3b pope_eval main --adapter /storage/shikhar/visapp_pos/ckpt/qwen25vl3b_match_m2d1t1 --tag match_m2d1t1`
- `python 03_probe.py qwen25vl3b gqa_testdev plain --adapter /storage/shikhar/visapp_pos/ckpt/qwen25vl3b_match_m2d1t1 --tag match_m2d1t1 --bs 16`
- `python 03_probe.py qwen25vl3b gqa_eval main --adapter /storage/shikhar/visapp_pos/ckpt/qwen25vl3b_match_m2d1t1 --tag match_m2d1t1`
- `python 03_probe.py qwen3vl8b gqa_eval main --bs 8`
- `python 03_probe.py qwen25vl3b gqa_testdev plain --adapter /storage/shikhar/visapp_pos/ckpt/qwen25vl3b_naive --tag naive --bs 16`
- `python 03_probe.py qwen25vl3b pope_full plain --adapter /storage/shikhar/visapp_pos/ckpt/qwen25vl3b_naive --tag naive --bs 16`
- `python 03_probe.py qwen25vl3b gqa_testdev plain --adapter /storage/shikhar/visapp_pos/ckpt/qwen25vl3b_match_nt --tag match_nt --bs 16`
- `python 03_probe.py qwen25vl3b pope_eval main --adapter /storage/shikhar/visapp_pos/ckpt/qwen25vl3b_maskaug --tag maskaug`
- `python 03_probe.py qwen25vl3b gqa_testdev plain --adapter /storage/shikhar/visapp_pos/ckpt/qwen25vl3b_maskaug --tag maskaug --bs 16`
- `python 03_probe.py qwen25vl3b gqa_eval main --adapter /storage/shikhar/visapp_pos/ckpt/qwen25vl3b_maskaug --tag maskaug`
- `python 03_probe.py qwen25vl3b pope_full plain --adapter /storage/shikhar/visapp_pos/ckpt/qwen25vl3b_match_nt --tag match_nt --bs 16`
- `python 03_probe.py qwen25vl3b pope_eval main --adapter /storage/shikhar/visapp_pos/ckpt/qwen25vl3b_match_nt --tag match_nt`
- `python 03_probe.py qwen25vl3b gqa_eval main --adapter /storage/shikhar/visapp_pos/ckpt/qwen25vl3b_match_nt --tag match_nt`

Failed:
- `11-14 02:59 END(143) gpu6: bash eval_adapter.sh qwen25vl3b match_m2d1t1 ops`
- `11-14 04:03 END(99) gpu2: python 03_probe.py qwen25vl3b gqa_testdev plain --adapter /storage/shikhar/visapp_pos/ckpt/qwen25vl3b_maskaug --tag maskaug --bs 16`
- `11-14 04:46 END(143) gpu7: python 03_probe.py qwen25vl3b gqa_testdev plain --adapter /storage/shikhar/visapp_pos/ckpt/qwen25vl3b_match_nt --tag match_nt --bs 16`
- `11-14 04:47 END(143) gpu7: python 03_probe.py qwen25vl3b pope_eval main --n 1000 --adapter /storage/shikhar/visapp_pos/ckpt/qwen25vl3b_match_nt --tag match_nt`

## Training (Qwen2.5-VL-3B, LoRA)

| variant | step | answer CE | twin CE | DiD (nats) |
|---|---|---|---|---|
| qwen25vl3b_cfunk (done) | 1500 | 0.483 | nan | nan |
| qwen25vl3b_maskaug (done) | 1500 | 0.518 | 0.511 | nan |
| qwen25vl3b_match_m1d25t1 (done) | 1500 | 0.535 | 0.436 | 1.74 |
| qwen25vl3b_match_m2d1t1 (done) | 1500 | 0.437 | 0.372 | 5.22 |
| qwen25vl3b_match_m2d25t1 (done) | 1500 | 0.462 | 0.459 | 1.40 |
| qwen25vl3b_match_m2d5t5 (done) | 1500 | 0.434 | 1.231 | 3.55 |
| qwen25vl3b_match_nt (done) | 1500 | 0.514 | nan | 11.20 |
| qwen25vl3b_match_v0 (done) | 1500 | 1.244 | 1.595 | 4.55 |
| qwen25vl3b_naive (done) | 1500 | 0.456 | nan | 12.61 |
| qwen25vl3b_sft (done) | 1500 | 0.465 | nan | nan |
| qwen25vl3b_sft_v0 (done) | 1500 | 1.371 | nan | nan |

## Evidence-contingent accuracy (evidence-necessary items, gray masks; partial runs included)

| model | dataset | n | acc | ECA (twin) | naive ECA | fragile | evidence share of p(gold) | artifact |
|---|---|---|---|---|---|---|---|---|
| internvl3_2b | gqa_eval | 2418 | 0.686 | 0.250 | 0.266 | 0.027 | 0.208 | 0.006 |
| internvl3_2b | pope_eval | 914 | 0.899 | 0.384 | 0.392 | 0.011 | 0.381 | -0.002 |
| internvl3_8b | gqa_eval | 2418 | 0.742 | 0.256 | 0.275 | 0.027 | 0.226 | 0.006 |
| internvl3_8b | pope_eval | 914 | 0.949 | 0.329 | 0.334 | 0.004 | 0.324 | -0.001 |
| llavaov7b | gqa_eval | 672 | 0.725 | 0.299 | 0.307 | 0.015 | 0.245 | -0.001 |
| llavaov7b | pope_eval | 914 | 0.889 | 0.417 | 0.420 | 0.003 | 0.384 | -0.001 |
| qwen25vl3b+cfunk | gqa_eval | 2418 | 0.653 | 0.377 | 0.579 | 0.213 | 0.322 | 0.194 |
| qwen25vl3b+cfunk | pope_eval | 914 | 0.941 | 0.367 | 0.828 | 0.514 | 0.243 | 0.430 |
| qwen25vl3b+maskaug | gqa_eval | 203 | 0.591 | 0.182 | 0.212 | 0.039 | 0.220 | -0.010 |
| qwen25vl3b+maskaug | pope_eval | 105 | 0.971 | 0.200 | 0.200 | 0.000 | 0.200 | -0.007 |
| qwen25vl3b+match_m2d1t1 | gqa_eval | 1038 | 0.647 | 0.457 | 0.513 | 0.059 | 0.442 | 0.047 |
| qwen25vl3b+match_m2d1t1 | pope_eval | 649 | 0.878 | 0.683 | 0.726 | 0.046 | 0.604 | 0.054 |
| qwen25vl3b+match_m2d5t5 | gqa_eval | 2418 | 0.681 | 0.452 | 0.511 | 0.063 | 0.420 | 0.056 |
| qwen25vl3b+match_m2d5t5 | pope_eval | 914 | 0.906 | 0.671 | 0.728 | 0.066 | 0.588 | 0.062 |
| qwen25vl3b+match_nt | gqa_eval | 157 | 0.637 | 0.197 | 0.618 | 0.433 | 0.209 | 0.393 |
| qwen25vl3b+naive | gqa_eval | 2418 | 0.658 | 0.002 | 0.637 | 0.655 | -0.015 | 0.656 |
| qwen25vl3b+naive | pope_eval | 914 | 0.926 | 0.023 | 0.829 | 0.883 | -0.046 | 0.830 |
| qwen25vl3b+sft | gqa_eval | 2418 | 0.672 | 0.214 | 0.230 | 0.019 | 0.188 | 0.003 |
| qwen25vl3b+sft | pope_eval | 914 | 0.973 | 0.152 | 0.155 | 0.003 | 0.184 | -0.005 |
| qwen25vl3b | gqa_eval | 2418 | 0.672 | 0.276 | 0.299 | 0.029 | 0.225 | 0.010 |
| qwen25vl3b | pope_eval | 914 | 0.836 | 0.472 | 0.480 | 0.011 | 0.441 | -0.016 |
| qwen25vl7b | gqa_eval | 2418 | 0.670 | 0.294 | 0.310 | 0.020 | 0.257 | 0.006 |
| qwen25vl7b | pope_eval | 914 | 0.829 | 0.508 | 0.513 | 0.005 | 0.461 | -0.004 |
| qwen2vl2b | gqa_eval | 2418 | 0.673 | 0.266 | 0.279 | 0.021 | 0.213 | 0.004 |
| qwen2vl2b | pope_eval | 914 | 0.818 | 0.455 | 0.469 | 0.016 | 0.409 | 0.000 |
| qwen3vl4b | gqa_eval | 2418 | 0.703 | 0.283 | 0.297 | 0.016 | 0.268 | 0.001 |
| qwen3vl4b | pope_eval | 914 | 0.902 | 0.432 | 0.437 | 0.008 | 0.423 | -0.003 |
| qwen3vl8b | gqa_eval | 749 | 0.705 | 0.276 | 0.286 | 0.017 | 0.257 | 0.004 |
| qwen3vl8b | pope_eval | 914 | 0.898 | 0.405 | 0.412 | 0.009 | 0.397 | -0.005 |
| smolvlm256m | gqa_eval | 2418 | 0.340 | 0.099 | 0.143 | 0.058 | 0.070 | 0.016 |
| smolvlm256m | pope_eval | 914 | 0.563 | 0.317 | 0.357 | 0.053 | 0.264 | 0.017 |
| smolvlm2b | gqa_eval | 2418 | 0.408 | 0.128 | 0.153 | 0.034 | 0.083 | 0.012 |
| smolvlm2b | pope_eval | 914 | 0.674 | 0.411 | 0.491 | 0.088 | 0.272 | 0.067 |
| smolvlm500m | gqa_eval | 2418 | 0.425 | 0.160 | 0.187 | 0.040 | 0.122 | 0.001 |
| smolvlm500m | pope_eval | 914 | 0.720 | 0.388 | 0.412 | 0.026 | 0.340 | 0.006 |

## POPE yes-items: answer flips among originally-correct items

| model | flip when evidence masked | flip when twin masked | twin-induced false 'yes' on no-items |
|---|---|---|---|
| internvl3_2b | 0.436 | 0.015 | 0.030 |
| internvl3_8b | 0.352 | 0.005 | 0.022 |
| llavaov7b | 0.472 | 0.006 | 0.011 |
| qwen25vl3b | 0.575 | 0.017 | 0.039 |
| qwen25vl3b+cfunk | 0.037 | 0.002 | 0.012 |
| qwen25vl3b+maskaug | 0.206 | 0.003 | 0.272 |
| qwen25vl3b+match_m2d1t1 | 0.826 | 0.070 | 0.016 |
| qwen25vl3b+match_m2d5t5 | 0.803 | 0.089 | 0.015 |
| qwen25vl3b+naive | 0.896 | 0.936 | 0.001 |
| qwen25vl3b+sft | 0.160 | 0.003 | 0.192 |
| qwen25vl7b | 0.619 | 0.008 | 0.012 |
| qwen2vl2b | 0.574 | 0.024 | 0.017 |
| qwen3vl4b | 0.484 | 0.012 | 0.012 |
| qwen3vl8b | 0.459 | 0.010 | 0.013 |
| smolvlm256m | 0.619 | 0.094 | 0.035 |
| smolvlm2b | 0.729 | 0.140 | 0.003 |
| smolvlm500m | 0.573 | 0.040 | 0.025 |

## Operator study (log-likelihood drop, nats)

| model/dataset | op | naive drop | twin DiD | artifact |
|---|---|---|---|---|
| internvl3_8b|gqa_eval | gray | 1.521 | 1.452 | 0.069 |
| internvl3_8b|gqa_eval | black | 1.499 | 1.448 | 0.051 |
| internvl3_8b|gqa_eval | blur | 1.360 | 1.322 | 0.038 |
| internvl3_8b|gqa_eval | noise | 1.503 | 1.446 | 0.057 |
| internvl3_8b|gqa_eval | inpaint | 1.408 | 1.381 | 0.027 |
| qwen25vl3b|gqa_eval | gray | 1.280 | 1.276 | 0.004 |
| qwen25vl3b|gqa_eval | black | 1.315 | 1.301 | 0.014 |
| qwen25vl3b|gqa_eval | blur | 1.181 | 1.176 | 0.005 |
| qwen25vl3b|gqa_eval | noise | 1.300 | 1.274 | 0.025 |
| qwen25vl3b|gqa_eval | inpaint | 1.217 | 1.213 | 0.004 |
| qwen25vl3b|pope_eval | gray | 1.321 | 1.367 | -0.046 |
| qwen25vl3b|pope_eval | black | 1.008 | 1.040 | -0.031 |
| qwen25vl3b|pope_eval | blur | 1.212 | 1.226 | -0.014 |
| qwen25vl3b|pope_eval | noise | 1.199 | 1.218 | -0.019 |
| qwen25vl3b|pope_eval | inpaint | 1.645 | 1.651 | -0.006 |
| qwen25vl3b+cfunk|gqa_eval | gray | 3.226 | 2.514 | 0.712 |
| qwen25vl3b+cfunk|gqa_eval | black | 3.530 | 2.581 | 0.949 |
| qwen25vl3b+cfunk|gqa_eval | blur | 2.932 | 2.513 | 0.419 |
| qwen25vl3b+cfunk|gqa_eval | noise | 3.860 | 2.870 | 0.989 |
| qwen25vl3b+cfunk|gqa_eval | inpaint | 2.211 | 1.930 | 0.281 |
| qwen25vl3b+cfunk|pope_eval | gray | 2.185 | 1.025 | 1.160 |
| qwen25vl3b+cfunk|pope_eval | black | 1.899 | 0.565 | 1.335 |
| qwen25vl3b+cfunk|pope_eval | blur | 1.646 | 1.213 | 0.433 |
| qwen25vl3b+cfunk|pope_eval | noise | 2.846 | 1.360 | 1.486 |
| qwen25vl3b+cfunk|pope_eval | inpaint | 1.385 | 1.135 | 0.250 |
| qwen25vl3b+match_m2d1t1|gqa_eval | gray | 4.520 | 4.352 | 0.168 |
| qwen25vl3b+match_m2d1t1|gqa_eval | black | 4.521 | 4.356 | 0.165 |
| qwen25vl3b+match_m2d1t1|gqa_eval | blur | 4.341 | 4.208 | 0.134 |
| qwen25vl3b+match_m2d1t1|gqa_eval | noise | 4.622 | 4.410 | 0.212 |
| qwen25vl3b+match_m2d1t1|gqa_eval | inpaint | 3.781 | 3.689 | 0.092 |
| qwen25vl3b+match_m2d1t1|pope_eval | gray | 3.178 | 2.982 | 0.196 |
| qwen25vl3b+match_m2d1t1|pope_eval | black | 2.637 | 2.453 | 0.184 |
| qwen25vl3b+match_m2d1t1|pope_eval | blur | 2.765 | 2.702 | 0.063 |
| qwen25vl3b+match_m2d1t1|pope_eval | noise | 3.393 | 3.177 | 0.216 |
| qwen25vl3b+match_m2d1t1|pope_eval | inpaint | 2.914 | 2.871 | 0.042 |
| qwen25vl3b+match_m2d5t5|gqa_eval | gray | 4.163 | 3.920 | 0.242 |
| qwen25vl3b+match_m2d5t5|gqa_eval | black | 4.139 | 3.905 | 0.234 |
| qwen25vl3b+match_m2d5t5|gqa_eval | blur | 4.022 | 3.808 | 0.214 |
| qwen25vl3b+match_m2d5t5|gqa_eval | noise | 3.953 | 3.727 | 0.226 |
| qwen25vl3b+match_m2d5t5|gqa_eval | inpaint | 3.559 | 3.412 | 0.147 |
| qwen25vl3b+match_m2d5t5|pope_eval | gray | 3.100 | 2.926 | 0.174 |
| qwen25vl3b+match_m2d5t5|pope_eval | black | 2.490 | 2.342 | 0.148 |
| qwen25vl3b+match_m2d5t5|pope_eval | blur | 2.633 | 2.582 | 0.051 |
| qwen25vl3b+match_m2d5t5|pope_eval | noise | 2.870 | 2.765 | 0.105 |
| qwen25vl3b+match_m2d5t5|pope_eval | inpaint | 2.695 | 2.653 | 0.041 |
| qwen25vl3b+sft|gqa_eval | gray | 1.082 | 1.090 | -0.008 |
| qwen25vl3b+sft|gqa_eval | black | 1.078 | 1.091 | -0.012 |
| qwen25vl3b+sft|gqa_eval | blur | 1.027 | 1.039 | -0.012 |
| qwen25vl3b+sft|gqa_eval | noise | 1.089 | 1.075 | 0.014 |
| qwen25vl3b+sft|gqa_eval | inpaint | 1.049 | 1.060 | -0.010 |
| qwen25vl3b+sft|pope_eval | gray | 0.390 | 0.397 | -0.007 |
| qwen25vl3b+sft|pope_eval | black | 0.263 | 0.274 | -0.011 |
| qwen25vl3b+sft|pope_eval | blur | 0.371 | 0.373 | -0.002 |
| qwen25vl3b+sft|pope_eval | noise | 0.380 | 0.389 | -0.009 |
| qwen25vl3b+sft|pope_eval | inpaint | 0.496 | 0.499 | -0.003 |
| qwen25vl7b|gqa_eval | gray | 1.652 | 1.627 | 0.024 |
| qwen25vl7b|gqa_eval | black | 1.625 | 1.611 | 0.014 |
| qwen25vl7b|gqa_eval | blur | 1.473 | 1.460 | 0.013 |
| qwen25vl7b|gqa_eval | noise | 1.531 | 1.514 | 0.017 |
| qwen25vl7b|gqa_eval | inpaint | 1.596 | 1.572 | 0.024 |
| qwen25vl7b|pope_eval | gray | 1.806 | 1.834 | -0.028 |
| qwen25vl7b|pope_eval | black | 1.373 | 1.410 | -0.037 |
| qwen25vl7b|pope_eval | blur | 1.705 | 1.716 | -0.011 |
| qwen25vl7b|pope_eval | noise | 1.405 | 1.425 | -0.020 |
| qwen25vl7b|pope_eval | inpaint | 2.212 | 2.213 | -0.001 |
| qwen3vl8b|pope_eval | gray | 2.462 | 2.489 | -0.027 |
| qwen3vl8b|pope_eval | black | 1.999 | 2.047 | -0.048 |
| qwen3vl8b|pope_eval | blur | 2.053 | 2.070 | -0.017 |
| qwen3vl8b|pope_eval | noise | 2.533 | 2.582 | -0.049 |
| qwen3vl8b|pope_eval | inpaint | 3.107 | 3.128 | -0.022 |
| smolvlm2b|pope_eval | gray | 0.893 | 0.761 | 0.132 |
| smolvlm2b|pope_eval | black | 0.767 | 0.621 | 0.147 |
| smolvlm2b|pope_eval | blur | 0.738 | 0.693 | 0.045 |
| smolvlm2b|pope_eval | noise | 0.900 | 0.783 | 0.117 |
| smolvlm2b|pope_eval | inpaint | 0.869 | 0.846 | 0.023 |

