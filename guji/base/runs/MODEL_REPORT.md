# Zhouyi/Liuyao Model Report

Date: 2026-06-01

## Current Runtime Status

PyTorch/CUDA is available again after Smart App Control was disabled:

```text
torch: 2.9.1+cu126
cuda available: true
cuda runtime: 12.6
gpu: NVIDIA GeForce RTX 4060 Laptop GPU
```

Both runtime backends pass self-check:

```powershell
python self_check_model.py --backend numpy
python self_check_model.py --backend torch --device auto
```

Current result for both:

```json
{
  "required_files_present": true,
  "checkpoint_counts_ok": true,
  "strict_rule_count": 891,
  "dynamic_edge_count": 384,
  "strict_rule_count_ok": true,
  "dynamic_edge_count_ok": true,
  "oof_threshold_count": 16,
  "oof_thresholds_ok": true,
  "smoke_main_ok": true,
  "smoke_dynamics_ok": true,
  "all_ok": true
}
```

Default imports remain torch-free, so the model can still run if Windows blocks PyTorch again:

```text
import liuyao_model, predict_liuyao, predict_liuyao_ensemble -> torch imported: false
```

Default active/vote decisions now use out-of-fold ensemble thresholds:

```text
runs/ensemble_thresholds/cv_best_oof_thresholds.json
OOF samples: 357
OOF BCE: 0.3550
OOF micro F1: 0.4584
OOF macro F1: 0.3494
```

## Recommended Inference Commands

Use the unified interface.

Safe default backend:

```powershell
python liuyao_model.py --mode main --hexagram-name 乾 --moving-position 1 --top-n 6
python liuyao_model.py --mode dynamics --hexagram-name 乾 --moving-position 1 --top-n 6
```

These commands report `"threshold_source": "override"` when the OOF threshold file is present.

GPU/PyTorch backend:

```powershell
python liuyao_model.py --mode main --hexagram-name 乾 --moving-position 1 --top-n 6 --backend torch --device auto
python liuyao_model.py --mode dynamics --hexagram-name 乾 --moving-position 1 --top-n 6 --backend torch --device auto
```

Held-out evidence inspection:

```powershell
python liuyao_model.py --mode cv_best --hexagram-name 乾 --moving-position 1 --top-n 6 --backend torch --device auto
```

Single checkpoint inspection:

```powershell
python predict_liuyao.py --hexagram-name 乾 --moving-position 1 --top-n 6
```

## Current Usable Model

The most usable deployment model is the 10-seed `graph_no_fft` final ensemble selected from the best held-out configuration:

```text
runs/term_probe_final_dyn_sweep_e260/graph_no_fft_s*/best_term_probe.pt
```

It is trained on the full corpus for deployment. Its in-sample metrics are useful only as a sanity check, not generalization evidence:

```text
calibrated BCE: 0.1122
threshold micro F1: 0.9131
threshold macro F1: 0.9424
```

## Held-Out Evidence

10-seed held-out grid:

```text
runs/term_probe_grid_all_e200/summary_by_encoder.md
```

| encoder | calibrated BCE mean | threshold micro F1 mean | threshold macro F1 mean |
| --- | ---: | ---: | ---: |
| graph_no_fft | 0.3625 | 0.4258 | 0.3216 |
| graph_fft | 0.3642 | 0.4188 | 0.3127 |
| mlp | 0.3676 | 0.4164 | 0.2967 |

Conclusion: `graph_no_fft` remains the default. FFT is implemented and tested, but current evidence does not support making it the main model.

Latest held-out comparison:

```text
runs/term_probe_grid_dyn_sweep_e260/summary_by_encoder.md
```

| model | calibrated BCE mean | threshold micro F1 mean | threshold macro F1 mean |
| --- | ---: | ---: | ---: |
| old main graph_no_fft | 0.3625 | 0.4258 | 0.3216 |
| strict early-stop graph_no_fft | 0.3625 | 0.4260 | 0.3223 |
| old dynamics graph_no_fft | 0.3621 | 0.4221 | 0.3158 |
| new dynamics sweep graph_no_fft | 0.3619 | 0.4312 | 0.3246 |

The new dynamics sweep is the current default because it improves calibrated BCE, threshold micro F1, threshold macro F1, and transition target-line F1 in the held-out evidence.

Out-of-fold ensemble thresholding further improves active-term selection on the selected held-out checkpoints:

| threshold source | OOF / held-out micro F1 | OOF / held-out macro F1 |
| --- | ---: | ---: |
| per-seed validation thresholds | 0.4312 | 0.3246 |
| ensemble OOF thresholds | 0.4584 | 0.3494 |

## Dynamics Data Assets

Plus-corpus transition rules:

```text
processed_plus/transition_rules.jsonl
processed_plus/transition_rules_strict.jsonl
```

Counts:

```text
wide transition rules: 2492
strict transition rules: 891
```

Explicit 64-hexagram single-line transition graph:

```text
processed/dynamic_edges.jsonl
```

Counts:

```text
single-line transition edges: 384
yang_to_yin: 192
yin_to_yang: 192
lower/middle/upper stages: 128 each
```

## Research Question Status

1. Text judgment semantics and hexagram structure have a learnable association. Evidence: `graph_no_fft` beats MLP over 10 seeds and threshold macro F1 beats the position baseline by +0.1448 mean.
2. Yao positions show stable semantic staging. Evidence: position-wise analysis shows position 3 is highest on adverse terms and position 5 is highest on auspicious terms.
3. Moving-line operations can be represented as semantic state transitions. Evidence: `processed/dynamic_edges.jsonl`, transition analysis, and improved target-line F1. The new held-out dynamics sweep has target-line micro F1 0.4430 versus 0.4000 for the regularized no-line-prior run.
4. Sub-hexagrams and full hexagrams show a hierarchical relation. Evidence: centered cosine for full vs lower/upper composition is far above random. The new held-out dynamics sweep is 0.8622 vs random 0.1638.

## Not Yet Production-Ready

High-dimensional crossmodal SAE remains exploratory:

```text
runs/crossmodal_sae_fixed_sparse_seed0/metrics.json
test_code_cosine_minus_mean: +0.0044
test_code_mse_minus_mean: +0.0937
test_active_recall_minus_mean: -0.0022
```

Use SAE for interpretation experiments, not as the production predictor yet.

## Next Quality Push

The current bottleneck is not GPU runtime anymore. The next meaningful gains should come from stronger labels and thresholding:

1. Clean and type the plus corpus more aggressively, then add supervised auxiliary labels only when the rule extractor confidence is high.
2. Fit ensemble-level thresholds from out-of-fold predictions rather than per-seed validation thresholds.
3. Revisit SAE with grouped semantic targets instead of high-dimensional residual targets.
