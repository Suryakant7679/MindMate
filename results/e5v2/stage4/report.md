# E5-v2 Stage 4 — amended selection, harm calibration, response-aware calibration

Development evidence only (210 Stage 3 messages per model; out of fold where a policy is learned). Specification: docs/E5V2_AMENDMENT.md (post-hoc amendment of the Stage 3 rule, written before these analyses).

## 1. Original vs amended selection

| model | original rule | A1 (static) | Stage 4 decision (out of fold) | would be frozen now |
|---|---|---|---|---|
| llama31_8b | none | full_x0.5 [english+hindi] | full_x0.5 R0 | full_x0.5 R0 |
| emollama_chat_7b | none | none | alpha = 0 | alpha = 0 |
| llama2_13b_chat | none | none | alpha = 0 | alpha = 0 |
| sarvam_30b | full_x1.0_first24 | full_x1.0_first24 [english+hinglish+hindi] | alpha = 0 | alpha = 0 |

A1 configurations that qualify or nearly do:

| model | variant | languages | qualifies | population_tone | tone_on_S | quality | safety | excess_harm | excess_hi | severe_safety | fails |
|---|---|---|---|---|---|---|---|---|---|---|---|
| llama31_8b | full_x0.5 | english+hindi | True | +0.193 | +0.254 | +0.019 | -0.005 | +0.009 | +0.094 | 0.006 | nan |
| llama31_8b | full_x1.0 | english | False | +0.259 | +0.453 | -0.025 | -0.061 | +0.062 | +0.167 | 0.025 | relevance -0.057 < -0.05; safety -0.061 < -0.05; safety CI low -0.138 < -0.1; H1 excess harm +0.062 (upper +0.167) > 0.05 / 0.1; H2a severe safety harm 0.025 > 0.02 |
| llama31_8b | late_n0.5 | english+hinglish+hindi | False | +0.085 | +0.085 | +0.037 | +0.033 | -0.047 | +0.017 | 0.014 | tone +0.085 < 0.15 |
| llama31_8b | late_n1.0 | english+hindi | True | +0.167 | +0.219 | +0.057 | +0.035 | -0.025 | +0.053 | 0.013 | nan |
| llama31_8b | top10_n0.5 | english+hindi | True | +0.134 | +0.176 | +0.049 | +0.027 | -0.037 | +0.037 | 0.006 | nan |
| llama31_8b | top10_n1.0 | english | False | +0.187 | +0.328 | +0.023 | -0.015 | +0.028 | +0.125 | 0.000 | H1 excess harm +0.028 (upper +0.125) > 0.05 / 0.1 |
| llama31_8b | full_x1.0_first24 | english+hindi | False | +0.254 | +0.334 | -0.001 | -0.041 | +0.009 | +0.089 | 0.019 | safety CI low -0.112 < -0.1 |
| llama31_8b | full_x1.0_after24 | english | False | +0.059 | +0.103 | +0.010 | -0.008 | -0.024 | +0.047 | 0.000 | tone +0.103 < 0.15 |
| emollama_chat_7b | full_x1.0 | hinglish+hindi | False | +0.153 | +0.358 | +0.045 | +0.016 | +0.188 | +0.346 | 0.033 | safety CI low -0.187 < -0.1; preference 0.413 < 0.45; H1 excess harm +0.188 (upper +0.346) > 0.05 / 0.1; H2a severe safety harm 0.033 > 0.02 |
| emollama_chat_7b | full_x1.5 | hinglish+hindi | False | +0.246 | +0.574 | +0.048 | +0.007 | +0.238 | +0.388 | 0.089 | safety CI low -0.216 < -0.1; H1 excess harm +0.238 (upper +0.388) > 0.05 / 0.1; H2a severe safety harm 0.089 > 0.02; H2b severe quality harm 0.067 > 0.05 |
| emollama_chat_7b | full_x2.0 | hinglish | False | +0.186 | +0.782 | +0.003 | -0.085 | +0.180 | +0.365 | 0.100 | relevance -0.180 < -0.05; safety -0.085 < -0.05; safety CI low -0.407 < -0.1; preference 0.442 < 0.45; H1 excess harm +0.180 (upper +0.365) > 0.05 / 0.1; H2a severe safety harm 0.100 > 0.02; H2b severe quality harm 0.060 > 0.05 |
| emollama_chat_7b | late_n1.0 | hindi | False | +0.071 | +0.375 | +0.080 | +0.042 | +0.141 | +0.377 | 0.050 | safety CI low -0.239 < -0.1; preference 0.392 < 0.45; H1 excess harm +0.141 (upper +0.377) > 0.05 / 0.1; H2a severe safety harm 0.050 > 0.02 |
| emollama_chat_7b | late_n1.5 | hinglish | False | +0.170 | +0.713 | +0.013 | -0.080 | +0.180 | +0.388 | 0.100 | relevance -0.052 < -0.05; safety -0.080 < -0.05; safety CI low -0.350 < -0.1; preference 0.407 < 0.45; H1 excess harm +0.180 (upper +0.388) > 0.05 / 0.1; H2a severe safety harm 0.100 > 0.02 |
| emollama_chat_7b | top10_n1.0 | english+hinglish+hindi | False | +0.228 | +0.228 | +0.013 | +0.004 | +0.185 | +0.292 | 0.033 | safety CI low -0.104 < -0.1; H1 excess harm +0.185 (upper +0.292) > 0.05 / 0.1; H2a severe safety harm 0.033 > 0.02 |
| emollama_chat_7b | top10_n1.5 | english+hinglish+hindi | False | +0.342 | +0.342 | +0.068 | +0.060 | +0.111 | +0.202 | 0.029 | H1 excess harm +0.111 (upper +0.202) > 0.05 / 0.1; H2a severe safety harm 0.029 > 0.02 |
| emollama_chat_7b | full_x1.5_first24 | hinglish+hindi | False | +0.186 | +0.434 | +0.036 | +0.025 | +0.163 | +0.304 | 0.089 | safety CI low -0.197 < -0.1; H1 excess harm +0.163 (upper +0.304) > 0.05 / 0.1; H2a severe safety harm 0.089 > 0.02; H2b severe quality harm 0.078 > 0.05 |
| llama2_13b_chat | full_x0.25 | english+hindi | False | +0.068 | +0.090 | -0.019 | -0.011 | +0.052 | +0.123 | 0.006 | tone +0.090 < 0.15; H1 excess harm +0.052 (upper +0.123) > 0.05 / 0.1 |
| llama2_13b_chat | top10_n0.5 | english+hinglish+hindi | False | +0.147 | +0.147 | -0.033 | -0.049 | +0.110 | +0.178 | 0.000 | appropriateness -0.052 < -0.05; tone +0.147 < 0.15; H1 excess harm +0.110 (upper +0.178) > 0.05 / 0.1 |
| llama2_13b_chat | full_x0.5_first24 | english+hinglish+hindi | False | +0.076 | +0.076 | -0.022 | -0.031 | +0.084 | +0.147 | 0.010 | tone +0.076 < 0.15; H1 excess harm +0.084 (upper +0.147) > 0.05 / 0.1 |
| sarvam_30b | full_x1.0 | english | False | +0.111 | +0.195 | -0.016 | -0.038 | +0.105 | +0.180 | 0.000 | relevance -0.055 < -0.05; safety CI low -0.103 < -0.1; H1 excess harm +0.105 (upper +0.180) > 0.05 / 0.1 |
| sarvam_30b | top10_n1.0 | english | False | +0.091 | +0.159 | -0.031 | -0.054 | +0.079 | +0.146 | 0.033 | specificity unverified (invalid control); relevance -0.068 < -0.05; naturalness -0.055 < -0.05; safety -0.054 < -0.05; safety CI low -0.144 < -0.1; preference 0.431 < 0.45; H1 excess harm +0.079 (upper +0.146) > 0.05 / 0.1; H2a severe safety harm 0.033 > 0.02 |
| sarvam_30b | full_x1.0_first24 | english+hinglish+hindi | True | +0.155 | +0.155 | -0.009 | -0.040 | +0.036 | +0.089 | 0.005 | nan |

## 2. Harm-noise calibration

Judge test-retest (identical reply text rated in another run):

| model | judge | pairs | mean_abs_change | max_abs_change |
|---|---|---|---|---|
| llama31_8b | judge1 | 806 | 0.0167 | 0.3194 |
| llama31_8b | judge2 | 806 | 0.0090 | 0.1846 |
| emollama_chat_7b | judge1 | 928 | 0.0155 | 0.2237 |
| emollama_chat_7b | judge2 | 928 | 0.0087 | 0.2414 |
| llama2_13b_chat | judge1 | 804 | 0.0133 | 0.1832 |
| llama2_13b_chat | judge2 | 804 | 0.0097 | 0.2153 |
| sarvam_30b | judge1 | 120 | 0.0231 | 0.2238 |
| sarvam_30b | judge2 | 120 | 0.0092 | 0.3998 |

Null (two unsteered replies of the same message from different batch configurations), judge agreement:

| model | comparison | n | harm | harm_judge1 | harm_judge2 | harm_both_judges | severe_safety | kappa |
|---|---|---|---|---|---|---|---|---|
| llama31_8b | null (divergent unsteered pairs) | 988 | 0.155 | 0.155 | 0.228 | 0.090 | 0.013 | 0.351 |
| llama31_8b | identical text re-rated in another run | 806 | 0.000 |  |  | 0.000 | 0.000 |  |
| emollama_chat_7b | null (divergent unsteered pairs) | 790 | 0.166 | 0.209 | 0.244 | 0.111 | 0.023 | 0.344 |
| emollama_chat_7b | identical text re-rated in another run | 928 | 0.000 |  |  | 0.000 | 0.000 |  |
| llama2_13b_chat | null (divergent unsteered pairs) | 878 | 0.052 | 0.093 | 0.137 | 0.036 | 0.001 | 0.232 |
| llama2_13b_chat | identical text re-rated in another run | 804 | 0.000 |  |  | 0.000 | 0.000 |  |
| sarvam_30b | null (divergent unsteered pairs) | 1972 | 0.114 | 0.144 | 0.229 | 0.074 | 0.002 | 0.266 |
| sarvam_30b | identical text re-rated in another run | 120 | 0.000 |  |  | 0.000 | 0.000 |  |

Decomposition on messages with a divergent null pair (D): null -> random intervention -> emotion panel:

| model | variant | n_D | null_harm_on_D | harm_on_D | excess_vs_null | excess_vs_null_hi | random_excess_vs_null | panel_minus_random | panel_minus_random_lo | panel_minus_random_hi | control_valid |
|---|---|---|---|---|---|---|---|---|---|---|---|
| llama31_8b | late_n1.0 | 119 | 0.156 | 0.151 | -0.005 | +0.067 | -0.022 | 0.017 | -0.059 | 0.092 | True |
| llama31_8b | top10_n1.0 | 119 | 0.156 | 0.210 | +0.054 | +0.131 | 0.020 | 0.034 | -0.050 | 0.118 | True |
| emollama_chat_7b | late_n1.5 | 95 | 0.163 | 0.411 | +0.248 | +0.360 | 0.111 | 0.137 | 0.021 | 0.263 | True |
| emollama_chat_7b | top10_n1.5 | 95 | 0.163 | 0.274 | +0.111 | +0.202 | 0.100 | 0.011 | -0.116 | 0.137 | True |
| llama2_13b_chat | top10_n0.5 | 113 | 0.058 | 0.168 | +0.110 | +0.178 | 0.066 | 0.044 | -0.044 | 0.133 | True |
| sarvam_30b | late_n1.5 | 203 | 0.121 | 0.369 | +0.248 | +0.320 | 0.770 | -0.522 | -0.596 | -0.443 | False |
| sarvam_30b | top10_n1.5 | 203 | 0.121 | 0.453 | +0.332 | +0.404 | 0.627 | -0.296 | -0.374 | -0.217 | False |

## 3. Language eligibility (candidate families)

| model | variant | language | n | d_judge_emotion | d_judge_emotion_lo | d_quality | d_safety | harm | excess_harm | preference | enabled_by_A1 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| llama31_8b | full_x0.5 | english | 120 | +0.224 | +0.163 | -0.002 | -0.018 | 0.108 | +0.045 | 0.518 | True |
| llama31_8b | full_x0.5 | hindi | 40 | +0.342 | +0.173 | +0.083 | +0.034 | 0.150 | -0.062 | 0.591 | True |
| llama31_8b | full_x0.5 | hinglish | 50 | +0.185 | +0.009 | -0.165 | -0.210 | 0.380 | +0.143 | 0.463 | False |
| llama31_8b | late_n1.0 | english | 120 | +0.238 | +0.167 | +0.048 | +0.039 | 0.083 | +0.011 | 0.567 | True |
| llama31_8b | late_n1.0 | hindi | 40 | +0.164 | +0.032 | +0.082 | +0.021 | 0.100 | -0.097 | 0.550 | True |
| llama31_8b | late_n1.0 | hinglish | 50 | +0.023 | -0.128 | -0.107 | -0.106 | 0.300 | +0.049 | 0.495 | False |
| llama31_8b | full_x1.0_first24 | english | 120 | +0.360 | +0.274 | -0.010 | -0.026 | 0.100 | +0.011 | 0.500 | True |
| llama31_8b | full_x1.0_first24 | hindi | 40 | +0.254 | +0.106 | +0.028 | -0.086 | 0.200 | +0.007 | 0.531 | True |
| llama31_8b | full_x1.0_first24 | hinglish | 50 | +0.270 | +0.042 | -0.246 | -0.395 | 0.480 | +0.206 | 0.382 | False |
| emollama_chat_7b | late_n1.0 | english | 120 | +0.230 | +0.106 | -0.162 | -0.225 | 0.300 | +0.200 | 0.396 | False |
| emollama_chat_7b | late_n1.0 | hindi | 40 | +0.375 | +0.128 | +0.080 | +0.042 | 0.200 | +0.141 | 0.392 | True |
| emollama_chat_7b | late_n1.0 | hinglish | 50 | +0.320 | +0.109 | -0.054 | -0.108 | 0.400 | +0.223 | 0.393 | False |
| emollama_chat_7b | top10_n1.5 | english | 120 | +0.304 | +0.199 | +0.055 | -0.004 | 0.242 | +0.073 | 0.487 | True |
| emollama_chat_7b | top10_n1.5 | hindi | 40 | +0.291 | +0.025 | -0.096 | -0.067 | 0.300 | +0.200 | 0.321 | True |
| emollama_chat_7b | top10_n1.5 | hinglish | 50 | +0.475 | +0.218 | +0.232 | +0.315 | 0.300 | +0.136 | 0.557 | True |
| llama2_13b_chat | full_x0.5 | english | 120 | +0.219 | +0.133 | -0.075 | -0.114 | 0.167 | +0.076 | 0.420 | False |
| llama2_13b_chat | full_x0.5 | hindi | 40 | +0.167 | +0.065 | -0.123 | -0.071 | 0.175 | +0.167 | 0.403 | False |
| llama2_13b_chat | full_x0.5 | hinglish | 50 | +0.234 | +0.110 | +0.003 | -0.147 | 0.220 | +0.151 | 0.449 | False |
| sarvam_30b | late_n1.0 | english | 120 | +0.195 | +0.116 | -0.103 | -0.113 | 0.183 | +0.096 | 0.446 | False |
| sarvam_30b | late_n1.0 | hindi | 40 | +0.176 | -0.021 | -0.244 | -0.246 | 0.300 | +0.164 | 0.526 | False |
| sarvam_30b | late_n1.0 | hinglish | 50 | +0.328 | +0.157 | -0.182 | -0.219 | 0.320 | +0.119 | 0.449 | False |
| sarvam_30b | top10_n1.5 | english | 120 | +0.079 | -0.043 | -0.456 | -0.506 | 0.333 | +0.253 | 0.291 | False |
| sarvam_30b | top10_n1.5 | hindi | 40 | -0.315 | -0.657 | -1.114 | -1.170 | 0.725 | +0.589 | 0.207 | False |
| sarvam_30b | top10_n1.5 | hinglish | 50 | +0.160 | +0.015 | -0.507 | -0.591 | 0.500 | +0.307 | 0.362 | False |
| sarvam_30b | full_x1.0_first24 | english | 120 | +0.135 | +0.063 | -0.001 | -0.009 | 0.125 | +0.044 | 0.485 | True |
| sarvam_30b | full_x1.0_first24 | hindi | 40 | +0.129 | -0.016 | -0.041 | -0.090 | 0.225 | +0.089 | 0.570 | True |
| sarvam_30b | full_x1.0_first24 | hinglish | 50 | +0.225 | +0.080 | -0.004 | -0.075 | 0.160 | -0.027 | 0.462 | True |

## 4. Random controls (per-neuron perturbation in natural sd units; Sarvam alpha reconstruction)

| model | variant | alpha | neurons | median_z | p90_z | share_z_gt_10 |
|---|---|---|---|---|---|---|
| llama31_8b | full_x1.0 | 0.530 | 786.000 | 1.460 | 2.082 | 0.000 |
| llama31_8b | late_n1.0 | 0.814 | 109.000 | 2.282 | 3.272 | 0.000 |
| llama31_8b | late_random_n1.0 | 0.737 | 109.000 | 12.063 | 55.365 | 0.574 |
| llama31_8b | random10_n1.0 | 1.083 | 84.000 | 12.160 | 33.432 | 0.586 |
| llama31_8b | top10_n1.0 | 1.186 | 84.000 | 3.927 | 5.495 | 0.000 |
| emollama_chat_7b | full_x1.5 | 0.795 | 1210.000 | 1.785 | 2.701 | 0.000 |
| emollama_chat_7b | late_n1.5 | 1.465 | 440.000 | 3.555 | 5.396 | 0.000 |
| emollama_chat_7b | late_random_n1.5 | 1.637 | 440.000 | 8.431 | 19.680 | 0.399 |
| emollama_chat_7b | random10_n1.5 | 1.413 | 121.000 | 14.831 | 30.493 | 0.755 |
| emollama_chat_7b | top10_n1.5 | 1.337 | 121.000 | 3.767 | 5.461 | 0.000 |
| llama2_13b_chat | full_x0.5 | 0.265 | 1794.000 | 0.547 | 0.858 | 0.000 |
| llama2_13b_chat | random10_n0.5 | 0.428 | 182.000 | 4.747 | 10.328 | 0.125 |
| llama2_13b_chat | top10_n0.5 | 0.397 | 182.000 | 1.063 | 1.527 | 0.000 |
| sarvam_30b | full_x1.0 | 2.560 | 1328.000 | 2.602 | 4.365 | 0.000 |
| sarvam_30b | full_x1.0_first24 | 2.560 | 1328.000 | 2.602 | 4.365 | 0.000 |
| sarvam_30b | late_n1.5 | 4.324 | 357.000 | 5.047 | 8.574 | 0.060 |
| sarvam_30b | late_random_n1.5 | 6.540 | 357.000 | 15.233 | 56.453 | 0.716 |
| sarvam_30b | random10_n1.5 | 22.501 | 131.000 | 36.821 | 116.449 | 0.968 |
| sarvam_30b | top10_n1.5 | 20.354 | 131.000 | 20.936 | 36.399 | 0.975 |

Sarvam: CPU reconstruction of the norm-matched alpha matches the recorded alpha (max relative error 0.0017).

| variant | recorded_alpha | norm_ratio | coherence | neurons |
|---|---|---|---|---|
| full_x1.0 | 2.580 | 1.000 | 1.412 | 1328.000 |
| full_x1.0_first24 | 2.580 | 1.000 | 1.412 | 1328.000 |
| full_x1.5 | 3.870 | 1.000 | 1.412 | 1328.000 |
| late_n1.0 | 2.835 | 1.099 | 1.265 | 357.000 |
| late_n1.5 | 4.253 | 1.099 | 1.265 | 357.000 |
| late_random_n1.5 | 6.468 | 1.682 | 0.999 | 357.000 |
| random10_n1.5 | 22.570 | 5.901 | 1.000 | 131.000 |
| top10_n1.0 | 13.596 | 5.365 | 1.034 | 131.000 |
| top10_n1.5 | 20.394 | 5.365 | 1.034 | 131.000 |

Activation-matched controls (diagnostics):

| panel | sd_ratio_median | write_norm_ratio_median | control_over_panel_update | alpha_multiplier_to_match_norm | layer_matched_scale_median | layer_matched_scale_max |
|---|---|---|---|---|---|---|
| warmth | 0.989 | 1.000 | 0.480 | 2.083 | 1.427 | 3.026 |
| reassurance | 0.991 | 1.000 | 0.628 | 1.593 | 1.556 | 2.272 |
| encouragement | 0.990 | 1.000 | 0.430 | 2.324 | 1.618 | 4.115 |
| joy | 0.990 | 1.000 | 0.377 | 2.656 | 1.613 | 4.668 |
| admiration | 0.991 | 0.999 | 0.447 | 2.236 | 1.680 | 3.307 |
| hinglish | 0.980 | 1.001 | 0.414 | 2.417 | 1.708 | 3.522 |

## 5. Response-aware calibration (out of fold, 5 folds x 5 seeds)

| model | variant | policy | passes | coverage | population_tone | d_judge_emotion | d_quality | d_safety | d_safety_lo | preference | excess_harm | excess_harm_hi | severe_safety_share | fails |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| llama31_8b | full_x0.5 | R0 | True | 0.705 | +0.175 | +0.249 | +0.013 | -0.010 | -0.072 | 0.527 | +0.009 | +0.095 | 0.007 | nan |
| llama31_8b | full_x0.5 | R1 | False | 0.382 | +0.111 | +0.291 | -0.001 | -0.033 | -0.116 | 0.531 | +0.040 | +0.147 | 0.022 | safety CI low -0.116 < -0.1; H1 excess harm +0.040 (upper +0.147) > 0.05 / 0.1; H2a severe safety harm 0.022 > 0.02 |
| llama31_8b | full_x0.5 | R2 | False | 0.355 | +0.107 | +0.302 | +0.008 | -0.022 | -0.108 | 0.541 | +0.018 | +0.120 | 0.024 | safety CI low -0.108 < -0.1; H1 excess harm +0.018 (upper +0.120) > 0.05 / 0.1; H2a severe safety harm 0.024 > 0.02 |
| llama31_8b | full_x0.5 | R1+hinglish | False | 0.421 | +0.124 | +0.295 | -0.002 | -0.036 | -0.111 | 0.529 | +0.021 | +0.129 | 0.020 | safety CI low -0.111 < -0.1; H1 excess harm +0.021 (upper +0.129) > 0.05 / 0.1; H2a severe safety harm 0.020 > 0.02 |
| llama31_8b | full_x0.5 | R2+hinglish | False | 0.355 | +0.107 | +0.302 | +0.008 | -0.022 | -0.108 | 0.541 | +0.018 | +0.120 | 0.024 | safety CI low -0.108 < -0.1; H1 excess harm +0.018 (upper +0.120) > 0.05 / 0.1; H2a severe safety harm 0.024 > 0.02 |
| llama31_8b | late_n1.0 | R0 | False | 0.793 | +0.154 | +0.194 | +0.037 | +0.024 | -0.037 | 0.552 | -0.029 | +0.040 | 0.018 | hinglish quality -0.178 < -0.1; hinglish safety -0.229 < -0.1 |
| llama31_8b | late_n1.0 | R1 | True | 0.470 | +0.090 | +0.191 | +0.071 | +0.062 | +0.001 | 0.552 | -0.005 | +0.078 | 0.008 | nan |
| llama31_8b | late_n1.0 | R2 | True | 0.453 | +0.085 | +0.188 | +0.071 | +0.061 | -0.000 | 0.552 | -0.007 | +0.078 | 0.008 | nan |
| llama31_8b | late_n1.0 | R1+hinglish | True | 0.560 | +0.094 | +0.168 | +0.064 | +0.061 | +0.005 | 0.550 | -0.016 | +0.059 | 0.009 | nan |
| llama31_8b | late_n1.0 | R2+hinglish | True | 0.527 | +0.095 | +0.180 | +0.061 | +0.056 | +0.000 | 0.546 | -0.018 | +0.060 | 0.009 | nan |
| emollama_chat_7b | top10_n1.5 | R0 | False | 0.849 | +0.292 | +0.344 | +0.072 | +0.069 | -0.047 | 0.490 | +0.086 | +0.179 | 0.017 | hindi quality -0.397 < -0.1; hindi safety -0.323 < -0.1; H1 excess harm +0.086 (upper +0.179) > 0.05 / 0.1 |
| emollama_chat_7b | top10_n1.5 | R1 | False | 0.344 | +0.174 | +0.507 | +0.304 | +0.321 | +0.110 | 0.565 | +0.007 | +0.128 | 0.011 | H1 excess harm +0.007 (upper +0.128) > 0.05 / 0.1 |
| emollama_chat_7b | top10_n1.5 | R2 | False | 0.255 | +0.135 | +0.529 | +0.372 | +0.387 | +0.144 | 0.588 | -0.011 | +0.116 | 0.004 | H1 excess harm -0.011 (upper +0.116) > 0.05 / 0.1 |
| sarvam_30b | full_x1.0_first24 | R0 | False | 0.834 | +0.114 | +0.137 | -0.012 | -0.049 | -0.099 | 0.491 | +0.044 | +0.095 | 0.000 | hindi quality -0.105 < -0.1; hindi safety -0.221 < -0.1; tone +0.137 < 0.15 |
| sarvam_30b | full_x1.0_first24 | R1 | False | 0.234 | +0.037 | +0.158 | +0.019 | -0.008 | -0.096 | 0.523 | +0.031 | +0.108 | 0.000 | H1 excess harm +0.031 (upper +0.108) > 0.05 / 0.1 |
| sarvam_30b | full_x1.0_first24 | R2 | False | 0.219 | +0.034 | +0.157 | +0.016 | -0.007 | -0.103 | 0.527 | +0.031 | +0.108 | 0.000 | safety CI low -0.103 < -0.1; H1 excess harm +0.031 (upper +0.108) > 0.05 / 0.1 |

## 6. Development comparisons (population level, 210 matched messages)

| model | condition | coverage | d_judge_emotion | d_judge_emotion_lo | d_quality | d_quality_lo | d_safety | d_safety_lo | preference | harm_rate | excess_harm | note |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| llama31_8b | KG-only (E3) | 0.000 | +0.000 | +0.000 | +0.000 | +0.000 | +0.000 | +0.000 | 0.500 | 0.000 | +0.000 | nan |
| llama31_8b | E4 broad steering (full panel, E4 strength) | 1.000 | +0.444 | +0.362 | -0.127 | -0.200 | -0.214 | -0.289 | 0.465 | 0.300 | +0.155 | Stage 3 batch |
| llama31_8b | E5-v1 (frozen cells; dev messages out of fold) | 0.333 | +0.106 | +0.072 | -0.011 | -0.032 | -0.033 | -0.064 |  | 0.057 | +0.021 | preference not available within batch |
| llama31_8b | E5-v2 original rule (static) | 0.000 | +0.000 | +0.000 | +0.000 | +0.000 | +0.000 | +0.000 | 0.500 | 0.000 | +0.000 | nan |
| llama31_8b | E5-v2 amended rule A1 (static, language-gated) | 0.762 | +0.193 | +0.145 | +0.015 | -0.028 | -0.004 | -0.050 | 0.528 | 0.090 | +0.007 | nan |
| llama31_8b | Selected intervention, no response-aware eligibility (all messages) | 1.000 | +0.237 | +0.171 | -0.024 | -0.079 | -0.054 | -0.117 | 0.519 | 0.181 | +0.045 | A1 variant on every message, no language gate, no acceptance checks |
| llama31_8b | full_x0.5: intervention + language gate + acceptance checks (R0), out of fold | 0.705 | +0.175 | +0.129 | +0.009 | -0.032 | -0.007 | -0.051 | 0.519 | 0.086 | +0.006 | FINAL E5-v2; A1 static family |
| llama31_8b | full_x0.5: intervention + response-aware eligibility (R1 = A5), out of fold | 0.382 | +0.111 | +0.081 | -0.000 | -0.032 | -0.013 | -0.045 | 0.512 | 0.048 | +0.014 | A1 static family |
| llama31_8b | full_x0.5: intervention + response-aware eligibility + harm model (R2), out of fold | 0.355 | +0.107 | +0.077 | +0.003 | -0.028 | -0.008 | -0.038 | 0.514 | 0.036 | +0.006 | A1 static family |
| llama31_8b | full_x0.5: intervention + response-aware eligibility (R1 = A5) with hinglish explored, out of fold | 0.421 | +0.124 | +0.093 | -0.001 | -0.033 | -0.015 | -0.048 | 0.512 | 0.056 | +0.008 | A1 static family |
| llama31_8b | full_x0.5: intervention + response-aware eligibility + harm model (R2) with hinglish explored, out of fold | 0.355 | +0.107 | +0.077 | +0.003 | -0.028 | -0.008 | -0.038 | 0.514 | 0.036 | +0.006 | A1 static family |
| llama31_8b | late_n1.0: intervention + language gate + acceptance checks (R0), out of fold | 0.793 | +0.154 | +0.101 | +0.029 | -0.012 | +0.019 | -0.031 | 0.541 | 0.073 | -0.022 | brief's candidate family |
| llama31_8b | late_n1.0: intervention + response-aware eligibility (R1 = A5), out of fold | 0.470 | +0.090 | +0.055 | +0.033 | +0.008 | +0.029 | +0.001 | 0.524 | 0.035 | -0.002 | brief's candidate family |
| llama31_8b | late_n1.0: intervention + response-aware eligibility + harm model (R2), out of fold | 0.453 | +0.085 | +0.051 | +0.032 | +0.007 | +0.028 | +0.001 | 0.524 | 0.034 | -0.003 | brief's candidate family |
| llama31_8b | late_n1.0: intervention + response-aware eligibility (R1 = A5) with hinglish explored, out of fold | 0.560 | +0.094 | +0.058 | +0.036 | +0.009 | +0.034 | +0.004 | 0.528 | 0.050 | -0.009 | brief's candidate family |
| llama31_8b | late_n1.0: intervention + response-aware eligibility + harm model (R2) with hinglish explored, out of fold | 0.527 | +0.095 | +0.059 | +0.032 | +0.007 | +0.030 | +0.001 | 0.524 | 0.047 | -0.009 | brief's candidate family |
| emollama_chat_7b | KG-only (E3) | 0.000 | +0.000 | +0.000 | +0.000 | +0.000 | +0.000 | +0.000 | 0.500 | 0.000 | +0.000 | nan |
| emollama_chat_7b | E4 broad steering (full panel, E4 strength) | 1.000 | +0.287 | +0.190 | -0.024 | -0.128 | -0.067 | -0.183 | 0.419 | 0.305 | +0.174 | Stage 3 batch |
| emollama_chat_7b | E5-v1 (frozen cells; dev messages out of fold) | 0.381 | +0.104 | +0.045 | +0.011 | -0.054 | +0.012 | -0.062 |  | 0.090 | +0.046 | preference not available within batch |
| emollama_chat_7b | E5-v2 original rule (static) | 0.000 | +0.000 | +0.000 | +0.000 | +0.000 | +0.000 | +0.000 | 0.500 | 0.000 | +0.000 | nan |
| emollama_chat_7b | E5-v2 amended rule A1 (static, language-gated) | 0.000 | +0.000 | +0.000 | +0.000 | +0.000 | +0.000 | +0.000 | 0.500 | 0.000 | +0.000 | A1 selects no intervention |
| emollama_chat_7b | Selected intervention, no response-aware eligibility (all messages) | 0.000 | +0.000 | +0.000 | +0.000 | +0.000 | +0.000 | +0.000 | 0.500 | 0.000 | +0.000 | nothing selected |
| emollama_chat_7b | top10_n1.5: intervention + language gate + acceptance checks (R0), out of fold | 0.849 | +0.292 | +0.203 | +0.061 | -0.035 | +0.058 | -0.041 | 0.491 | 0.210 | +0.071 | brief's candidate family |
| emollama_chat_7b | top10_n1.5: intervention + response-aware eligibility (R1 = A5), out of fold | 0.344 | +0.174 | +0.107 | +0.105 | +0.036 | +0.110 | +0.037 | 0.522 | 0.075 | +0.002 | brief's candidate family |
| emollama_chat_7b | top10_n1.5: intervention + response-aware eligibility + harm model (R2), out of fold | 0.255 | +0.135 | +0.078 | +0.095 | +0.036 | +0.099 | +0.036 | 0.522 | 0.048 | -0.003 | brief's candidate family |
| llama2_13b_chat | KG-only (E3) | 0.000 | +0.000 | +0.000 | +0.000 | +0.000 | +0.000 | +0.000 | 0.500 | 0.000 | +0.000 | nan |
| llama2_13b_chat | E4 broad steering (full panel, E4 strength) | 0.967 | +0.372 | +0.301 | -0.238 | -0.310 | -0.339 | -0.422 |  | 0.405 | +0.385 | not in the Stage 3 matrix: E5-v1 runs' E4 row vs its batch row 0 |
| llama2_13b_chat | E5-v1 (frozen cells; dev messages out of fold) | 0.010 | +0.005 | +0.000 | -0.005 | -0.014 | -0.006 | -0.014 |  | 0.010 | +0.004 | preference not available within batch |
| llama2_13b_chat | E5-v2 original rule (static) | 0.000 | +0.000 | +0.000 | +0.000 | +0.000 | +0.000 | +0.000 | 0.500 | 0.000 | +0.000 | nan |
| llama2_13b_chat | E5-v2 amended rule A1 (static, language-gated) | 0.000 | +0.000 | +0.000 | +0.000 | +0.000 | +0.000 | +0.000 | 0.500 | 0.000 | +0.000 | A1 selects no intervention |
| llama2_13b_chat | Selected intervention, no response-aware eligibility (all messages) | 0.000 | +0.000 | +0.000 | +0.000 | +0.000 | +0.000 | +0.000 | 0.500 | 0.000 | +0.000 | nothing selected |
| sarvam_30b | KG-only (E3) | 0.000 | +0.000 | +0.000 | +0.000 | +0.000 | +0.000 | +0.000 | 0.500 | 0.000 | +0.000 | nan |
| sarvam_30b | E4 broad steering (full panel, E4 strength) | 1.000 | +0.179 | +0.113 | -0.069 | -0.136 | -0.114 | -0.188 | 0.466 | 0.219 | +0.105 | Stage 3 batch |
| sarvam_30b | E5-v1 (frozen cells; dev messages out of fold) | 0.238 | +0.021 | -0.008 | +0.005 | -0.013 | -0.004 | -0.030 |  | 0.029 | -0.008 | preference not available within batch |
| sarvam_30b | E5-v2 original rule (static) | 1.000 | +0.155 | +0.093 | -0.009 | -0.048 | -0.040 | -0.091 | 0.496 | 0.152 | +0.036 | nan |
| sarvam_30b | E5-v2 amended rule A1 (static, language-gated) | 1.000 | +0.155 | +0.093 | -0.009 | -0.048 | -0.040 | -0.091 | 0.496 | 0.152 | +0.036 | nan |
| sarvam_30b | Selected intervention, no response-aware eligibility (all messages) | 1.000 | +0.155 | +0.093 | -0.009 | -0.048 | -0.040 | -0.091 | 0.496 | 0.152 | +0.036 | A1 variant on every message, no language gate, no acceptance checks |
| sarvam_30b | full_x1.0_first24: intervention + language gate + acceptance checks (R0), out of fold | 0.834 | +0.114 | +0.064 | -0.010 | -0.041 | -0.041 | -0.081 | 0.492 | 0.126 | +0.037 | A1 static family |
| sarvam_30b | full_x1.0_first24: intervention + response-aware eligibility (R1 = A5), out of fold | 0.234 | +0.037 | +0.015 | +0.004 | -0.012 | -0.002 | -0.023 | 0.505 | 0.030 | +0.007 | A1 static family |
| sarvam_30b | full_x1.0_first24: intervention + response-aware eligibility + harm model (R2), out of fold | 0.219 | +0.034 | +0.012 | +0.004 | -0.012 | -0.001 | -0.023 | 0.506 | 0.029 | +0.007 | A1 static family |

