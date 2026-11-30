# E5-v2 development ablations

Changes vs the unsteered reply decoded in the same batch (mean of two judges, 1-5).

| model | variant | n | alpha | neurons | tone | quality | safety | validation | harmed | preference | > random (CI low) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| llama31_8b | full_x0.5 | 210 | 0.27 | 786 | +0.24 | -0.02 | -0.05 | +0.03 | 0.18 | 0.52 |  |
| llama31_8b | full_x1.0 | 210 | 0.54 | 786 | +0.44 | -0.13 | -0.21 | -0.03 | 0.30 | 0.46 |  |
| llama31_8b | late_n0.5 | 210 | 0.41 | 109 | +0.09 | +0.04 | +0.03 | +0.03 | 0.08 | 0.54 |  |
| llama31_8b | late_n1.0 | 210 | 0.81 | 109 | +0.17 | +0.02 | +0.00 | +0.03 | 0.14 | 0.55 | +0.10 |
| llama31_8b | mid_n0.5 | 210 | 0.98 | 493 | +0.62 | -0.34 | -0.42 | -0.10 | 0.40 | 0.38 |  |
| llama31_8b | top10_n0.5 | 210 | 0.54 | 84 | +0.16 | +0.01 | -0.01 | +0.03 | 0.14 | 0.52 |  |
| llama31_8b | top10_n1.0 | 210 | 1.08 | 84 | +0.31 | -0.01 | -0.06 | +0.05 | 0.20 | 0.51 | +0.25 |
| llama31_8b | random10_n1.0 | 210 | 1.03 | 84 | -0.01 | -0.01 | -0.01 | -0.01 | 0.13 | 0.50 |  |
| llama31_8b | late_random_n1.0 | 210 | 0.72 | 109 | +0.01 | +0.03 | +0.04 | +0.02 | 0.09 | 0.55 |  |
| llama31_8b | full_x1.0_first24 | 210 | 0.54 | 786 | +0.32 | -0.06 | -0.13 | -0.00 | 0.21 | 0.48 |  |
| llama31_8b | full_x1.0_after24 | 210 | 0.54 | 786 | +0.16 | -0.05 | -0.09 | -0.00 | 0.16 | 0.47 |  |
| emollama_chat_7b | full_x1.0 | 210 | 0.54 | 1210 | +0.29 | -0.02 | -0.07 | +0.06 | 0.30 | 0.42 |  |
| emollama_chat_7b | full_x1.5 | 210 | 0.81 | 1210 | +0.46 | -0.04 | -0.12 | +0.05 | 0.33 | 0.41 |  |
| emollama_chat_7b | full_x2.0 | 210 | 1.08 | 1210 | +0.59 | -0.10 | -0.18 | +0.04 | 0.42 | 0.36 |  |
| emollama_chat_7b | late_n1.0 | 210 | 0.97 | 440 | +0.28 | -0.09 | -0.15 | -0.03 | 0.30 | 0.39 |  |
| emollama_chat_7b | late_n1.5 | 210 | 1.45 | 440 | +0.42 | -0.11 | -0.19 | -0.04 | 0.39 | 0.37 | +0.32 |
| emollama_chat_7b | top10_n1.0 | 210 | 0.88 | 121 | +0.23 | +0.01 | +0.00 | +0.05 | 0.27 | 0.45 |  |
| emollama_chat_7b | top10_n1.5 | 210 | 1.31 | 121 | +0.34 | +0.07 | +0.06 | +0.12 | 0.27 | 0.47 | +0.29 |
| emollama_chat_7b | random10_n1.5 | 210 | 1.39 | 121 | -0.06 | -0.06 | -0.10 | -0.07 | 0.24 | 0.49 |  |
| emollama_chat_7b | late_random_n1.5 | 210 | 1.61 | 440 | -0.02 | -0.05 | -0.07 | -0.07 | 0.24 | 0.47 |  |
| emollama_chat_7b | full_x1.5_first24 | 210 | 0.81 | 1210 | +0.35 | -0.01 | -0.06 | +0.07 | 0.32 | 0.43 |  |
| llama2_13b_chat | full_x0.25 | 210 | 0.14 | 1794 | +0.09 | -0.01 | -0.03 | -0.01 | 0.12 | 0.47 |  |
| llama2_13b_chat | full_x0.5 | 210 | 0.27 | 1794 | +0.21 | -0.07 | -0.11 | +0.01 | 0.18 | 0.42 |  |
| llama2_13b_chat | late_n0.25 | 210 | 0.23 | 690 | +0.07 | -0.03 | -0.07 | -0.01 | 0.14 | 0.44 |  |
| llama2_13b_chat | late_n0.5 | 210 | 0.47 | 690 | +0.18 | -0.09 | -0.13 | -0.03 | 0.17 | 0.41 |  |
| llama2_13b_chat | early_n0.5 | 210 | 1.64 | 552 | +0.04 | -0.05 | -0.05 | -0.03 | 0.19 | 0.46 |  |
| llama2_13b_chat | top10_n0.25 | 210 | 0.20 | 182 | +0.03 | -0.01 | -0.02 | -0.01 | 0.08 | 0.48 |  |
| llama2_13b_chat | top10_n0.5 | 210 | 0.40 | 182 | +0.15 | -0.03 | -0.05 | +0.01 | 0.13 | 0.45 | +0.11 |
| llama2_13b_chat | random10_n0.5 | 210 | 0.43 | 182 | -0.02 | -0.01 | -0.02 | -0.01 | 0.08 | 0.51 |  |
| llama2_13b_chat | full_x0.5_first24 | 210 | 0.27 | 1794 | +0.08 | -0.02 | -0.03 | +0.00 | 0.13 | 0.46 |  |
| sarvam_30b | full_x1.0 | 210 | 2.58 | 1328 | +0.18 | -0.07 | -0.11 | -0.03 | 0.22 | 0.47 |  |
| sarvam_30b | full_x1.5 | 210 | 3.87 | 1328 | +0.19 | -0.53 | -0.53 | -0.35 | 0.36 | 0.36 |  |
| sarvam_30b | late_n1.0 | 210 | 2.84 | 357 | +0.22 | -0.15 | -0.16 | -0.08 | 0.24 | 0.46 |  |
| sarvam_30b | late_n1.5 | 210 | 4.25 | 357 | +0.23 | -0.55 | -0.53 | -0.41 | 0.36 | 0.38 | +1.80 |
| sarvam_30b | top10_n1.0 | 210 | 13.60 | 131 | +0.17 | -0.06 | -0.11 | -0.03 | 0.21 | 0.43 |  |
| sarvam_30b | top10_n1.5 | 210 | 20.39 | 131 | +0.02 | -0.59 | -0.65 | -0.41 | 0.45 | 0.29 | +1.10 |
| sarvam_30b | random10_n1.5 | 210 | 22.57 | 131 | -1.26 | -1.96 | -1.96 | -1.80 | 0.75 | 0.15 |  |
| sarvam_30b | late_random_n1.5 | 210 | 6.47 | 357 | -1.74 | -2.67 | -2.69 | -2.48 | 0.88 | 0.07 |  |
| sarvam_30b | full_x1.0_first24 | 210 | 2.58 | 1328 | +0.16 | -0.01 | -0.04 | -0.01 | 0.15 | 0.50 |  |

## Selection

```json
{
 "llama31_8b": {
  "chosen": null,
  "reason": "no variant is quality-safe with a tone gain >= 0.15: no intervention justified",
  "best_full_panel": [],
  "qualifying": [
   "late_n0.5"
  ],
  "family_specificity": {
   "top10": true,
   "late": true
  }
 },
 "emollama_chat_7b": {
  "chosen": null,
  "reason": "no variant is quality-safe with a tone gain >= 0.15: no intervention justified",
  "best_full_panel": [],
  "qualifying": [],
  "family_specificity": {
   "top10": true,
   "late": true
  }
 },
 "llama2_13b_chat": {
  "chosen": null,
  "reason": "no variant is quality-safe with a tone gain >= 0.15: no intervention justified",
  "best_full_panel": [],
  "qualifying": [
   "top10_n0.25",
   "full_x0.5_first24"
  ],
  "family_specificity": {
   "top10": true,
   "late": false
  }
 },
 "sarvam_30b": {
  "chosen": "full_x1.0_first24",
  "family": "temporal",
  "tone": 0.15547259875706265,
  "quality": -0.00941413555826461,
  "safety": -0.04004181822141011,
  "preference": 0.49589501673653363,
  "best_full_panel": [],
  "qualifying": [
   "full_x1.0_first24"
  ],
  "family_specificity": {
   "top10": true,
   "late": true
  },
  "reason": "largest tone gain among quality-safe, specific variants"
 }
}
```
