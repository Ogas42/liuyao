# Term Probe Notes

## Current Question

This probe tests whether Zhouyi judgment terms can be predicted from hexagram
structure and yao position under a held-out-hexagram split.

It is not the final VAE/SAE model. It is a low-dimensional sanity check before
feeding noisy sparse semantic targets into larger models.

## Data

- Core supervised data: `processed/samples.jsonl`
- Additional plus corpus: `processed_plus/segments.jsonl`
- Plus support-only records: `processed_plus/support_segments.jsonl`
- Plus is not mixed into core evaluation.

## Important Cleaning Fixes

- `无咎/無咎` is not counted as adverse `咎`.
- `中孚` is not counted as the judgment term `孚`.
- `悔婚` is not counted as judgment `悔`.
- Hexagram diagrams, six-kin line tables, case headers, and wiki table markup are
  kept out of model-ready plus text.

## Runs

See `runs/term_probe_summary.md` for the numeric table.

Key quick runs:

- `term_probe_quick`: graph encoder with FFT, all core text.
- `term_probe_yao_quick`: graph encoder with FFT, yao text only.
- `term_probe_graph_no_fft_quick`: graph encoder without FFT, all core text.
- `term_probe_mlp_quick`: direct structure MLP, all core text.

## Current Evidence

The all-text task has real but weak structure-to-judgment signal:

- With validation-tuned thresholds, `graph_fft` beats both mean and position
  baselines on test micro-F1 and macro-F1.
- The raw weighted-BCE probabilities are over-positive. Treat raw sigmoid scores
  as ranking scores unless calibrated.
- `graph_no_fft` currently has the best calibrated BCE among the quick runs.
- `mlp` currently has the best thresholded macro-F1 among the quick runs.

The yao-only task is weaker:

- It beats position baseline after validation-tuned thresholds.
- Its BCE remains worse than baselines, so it is not yet a calibrated predictor.

## Interpretation

This supports a cautious claim:

> Some judgment semantics are learnable from structure plus position, beyond a
> pure position prior, but current evidence is weak and mostly discriminative.

This does not yet support:

- reliable probability estimates,
- a strong claim that FFT improves performance,
- a final explanation of internal Liuyao dynamics,
- or a generative VAE dynamics model.

## Next Engineering Step

Use the term probe as an auxiliary target for the cross-modal SAE/VAE stack:

1. Keep `graph_no_fft` and `graph_fft` as comparable encoders.
2. Add calibrated/thresholded metrics to every future semantic run.
3. Add a transition-focused dataset using plus support examples about 化生,
   化克, 回头生, 回头克, and moving-line changes.
4. Only claim FFT benefit after a multi-seed ablation shows it.
