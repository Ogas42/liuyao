# Term Probe Grid Summary

| encoder | n_seeds | seed_list | test_calibrated_bce_mean | test_calibrated_bce_std | test_threshold_micro_f1_mean | test_threshold_micro_f1_std | test_threshold_macro_f1_mean | test_threshold_macro_f1_std | threshold_micro_f1_minus_position_mean | threshold_macro_f1_minus_position_mean | best_seed_by_calibrated_bce | best_seed_by_threshold_macro_f1 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| graph_fft | 10 | [0, 1, 2, 3, 4, 5, 6, 7, 8, 9] | 0.3642 | 0.0317 | 0.4188 | 0.0402 | 0.3127 | 0.0388 | -0.0335 | 0.1358 | 8 | 6 |
| graph_no_fft | 10 | [0, 1, 2, 3, 4, 5, 6, 7, 8, 9] | 0.3625 | 0.0338 | 0.4258 | 0.0389 | 0.3216 | 0.0545 | -0.0265 | 0.1448 | 8 | 0 |
| mlp | 10 | [0, 1, 2, 3, 4, 5, 6, 7, 8, 9] | 0.3676 | 0.0367 | 0.4164 | 0.0234 | 0.2967 | 0.0453 | -0.0359 | 0.1199 | 5 | 0 |
