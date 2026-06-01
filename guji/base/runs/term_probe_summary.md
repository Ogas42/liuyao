# Term Probe Run Summary

| run | text_types | encoder | best_epoch | test_calibrated_bce | calibrated_bce_minus_mean | calibrated_bce_minus_position | test_threshold_micro_f1 | threshold_micro_f1_minus_mean | threshold_micro_f1_minus_position | test_threshold_macro_f1 | threshold_macro_f1_minus_mean | threshold_macro_f1_minus_position |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| term_probe_quick | all | graph_fft | 35 | 0.4818 | 0.0191 | 0.0587 | 0.4940 | 0.1743 | 0.0462 | 0.3253 | 0.2705 | 0.1324 |
| term_probe_graph_no_fft_quick | all | graph_no_fft | 75 | 0.4579 | -0.0048 | 0.0348 | 0.4891 | 0.1694 | 0.0413 | 0.3382 | 0.2835 | 0.1453 |
| term_probe_mlp_quick | all | mlp | 14 | 0.4565 | -0.0061 | 0.0335 | 0.4833 | 0.1636 | 0.0355 | 0.3639 | 0.3092 | 0.1711 |
| term_probe_yao_quick | yao_ci | graph_fft | 75 | 0.6333 | 0.1728 | 0.1780 | 0.3968 | 0.0805 | 0.0600 | 0.2163 | 0.1603 | 0.1346 |
