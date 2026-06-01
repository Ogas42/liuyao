from __future__ import annotations

import argparse
import glob
import json
from pathlib import Path
from typing import Any

import numpy as np

from predict_liuyao_numpy import ensemble_predict, key_to_bits, load_numpy_model, load_torch_checkpoint_without_torch
from train_term_probe import TermProbeDataset, build_raw_labels, raw_term_names


def load_paths(patterns: list[str]) -> list[Path]:
    paths: list[Path] = []
    for pattern in patterns:
        paths.extend(Path(path) for path in glob.glob(pattern))
    paths = sorted(set(paths))
    if not paths:
        raise FileNotFoundError(f"no checkpoints matched: {patterns}")
    return paths


def preferred_terms(term_labels: dict[str, str]) -> list[dict[str, str]]:
    preferred = [
        "ji",
        "xiong",
        "hui",
        "lin",
        "wu_jiu",
        "jiu_any",
        "li",
        "bu_li",
        "zhen",
        "li_zhen",
        "li_strict",
        "fu",
        "zheng",
        "heng",
        "auspicious",
        "adverse",
    ]
    ordered_ids = [term_id for term_id in preferred if term_id in term_labels]
    ordered_ids.extend(sorted(term_id for term_id in term_labels if term_id not in set(ordered_ids)))
    return [{"id": term_id, "label": term_labels[term_id]} for term_id in ordered_ids]


def _threshold_stats(probs: np.ndarray, target: np.ndarray, cutoff: float) -> dict[str, float]:
    pred = probs >= cutoff
    truth = target.astype(bool)
    tp = float(np.logical_and(pred, truth).sum())
    fp = float(np.logical_and(pred, np.logical_not(truth)).sum())
    fn = float(np.logical_and(np.logical_not(pred), truth).sum())
    precision = tp / max(1.0, tp + fp)
    recall = tp / max(1.0, tp + fn)
    f1 = 2.0 * precision * recall / max(1e-8, precision + recall)
    return {"threshold": float(cutoff), "precision": precision, "recall": recall, "f1": f1}


def fit_threshold(probs: np.ndarray, target: np.ndarray, profile: str = "f1") -> dict[str, float]:
    grid = np.linspace(0.05, 0.95, 181)
    best = {"threshold": 0.5, "precision": 0.0, "recall": 0.0, "f1": -1.0}
    for cutoff in grid:
        current = _threshold_stats(probs, target, float(cutoff))
        if profile == "f1":
            score = current["f1"]
            best_score = best["f1"]
        elif profile == "balanced":
            score = min(current["precision"], current["recall"])
            best_score = min(best["precision"], best["recall"])
        elif profile == "precision":
            beta_sq = 0.25
            score = (1.0 + beta_sq) * current["precision"] * current["recall"] / max(
                1e-8, beta_sq * current["precision"] + current["recall"]
            )
            best_score = (1.0 + beta_sq) * best["precision"] * best["recall"] / max(
                1e-8, beta_sq * best["precision"] + best["recall"]
            )
        else:
            raise ValueError(f"unknown threshold profile: {profile}")

        better = score > best_score
        if np.isclose(score, best_score):
            if profile == "precision":
                better = current["precision"] > best["precision"] or (
                    np.isclose(current["precision"], best["precision"]) and current["f1"] > best["f1"]
                )
            else:
                better = current["f1"] > best["f1"] or (
                    np.isclose(current["f1"], best["f1"])
                    and abs(current["threshold"] - 0.5) < abs(best["threshold"] - 0.5)
                )
        if better:
            best = current
    return best


def prf_matrix(probs: np.ndarray, target: np.ndarray, thresholds: np.ndarray) -> dict[str, float]:
    pred = probs >= thresholds.reshape(1, -1)
    truth = target.astype(bool)
    tp = np.logical_and(pred, truth).sum(axis=0).astype(np.float64)
    fp = np.logical_and(pred, np.logical_not(truth)).sum(axis=0).astype(np.float64)
    fn = np.logical_and(np.logical_not(pred), truth).sum(axis=0).astype(np.float64)
    precision = tp / np.maximum(1.0, tp + fp)
    recall = tp / np.maximum(1.0, tp + fn)
    f1 = 2 * precision * recall / np.maximum(1e-8, precision + recall)
    micro_tp = float(tp.sum())
    micro_fp = float(fp.sum())
    micro_fn = float(fn.sum())
    micro_precision = micro_tp / max(1.0, micro_tp + micro_fp)
    micro_recall = micro_tp / max(1.0, micro_tp + micro_fn)
    micro_f1 = 2 * micro_precision * micro_recall / max(1e-8, micro_precision + micro_recall)
    return {
        "micro_precision": micro_precision,
        "micro_recall": micro_recall,
        "micro_f1": micro_f1,
        "macro_f1": float(f1.mean()),
    }


def bce(probs: np.ndarray, target: np.ndarray) -> float:
    clipped = np.clip(probs, 1e-6, 1 - 1e-6)
    return float(-(target * np.log(clipped) + (1 - target) * np.log(1 - clipped)).mean())


def main() -> None:
    parser = argparse.ArgumentParser(description="Fit ensemble-level out-of-fold thresholds from held-out CV checkpoints.")
    parser.add_argument(
        "--checkpoint-glob",
        action="append",
        default=["runs/term_probe_grid_dyn_sweep_e260/graph_no_fft_s*/best_term_probe.pt"],
    )
    parser.add_argument("--samples", type=Path, default=Path("processed/samples.jsonl"))
    parser.add_argument("--output", type=Path, default=Path("runs/ensemble_thresholds/cv_best_oof_thresholds.json"))
    args = parser.parse_args()

    paths = load_paths(args.checkpoint_glob)
    dataset = TermProbeDataset(args.samples)
    base_terms = raw_term_names()
    label_by_id = {term["id"]: term["label"] for term in base_terms}
    raw_label_by_sample = np.asarray([build_raw_labels(row["text"]) for row in dataset.rows], dtype=np.float32)
    raw_index_by_id = {term["id"]: index for index, term in enumerate(base_terms)}

    models = []
    term_labels: dict[str, str] = {}
    test_indices_by_model: list[set[int]] = []
    for path in paths:
        model = load_numpy_model(path)
        term_map = {term["id"]: index for index, term in enumerate(model.term_names)}
        for term in model.term_names:
            term_labels.setdefault(term["id"], label_by_id.get(term["id"], term["label"]))
        checkpoint = load_torch_checkpoint_without_torch(path)
        test_indices_by_model.append(set(int(index) for index in checkpoint["splits"]["test"]))
        models.append((model, term_map, str(path)))

    union_terms = preferred_terms(term_labels)
    term_ids = [term["id"] for term in union_terms]
    rows: list[np.ndarray] = []
    targets: list[np.ndarray] = []
    sample_ids: list[str] = []
    model_counts: list[np.ndarray] = []

    for sample_index, row in enumerate(dataset.rows):
        eligible = [models[index] for index, test_indices in enumerate(test_indices_by_model) if sample_index in test_indices]
        if not eligible:
            continue
        key = str(row["hexagram_key"])
        moving = int(row["moving_position"])
        position_class = moving + 1 if moving >= 0 else 0
        pred = ensemble_predict(eligible, union_terms, key, position_class)
        rows.append(pred["prob"])
        model_counts.append(pred["model_count"])
        targets.append(np.asarray([raw_label_by_sample[sample_index, raw_index_by_id[term_id]] for term_id in term_ids], dtype=np.float32))
        sample_ids.append(str(row["sample_id"]))

    probs = np.stack(rows)
    target = np.stack(targets)
    counts = np.stack(model_counts)

    profile_names = ["f1", "balanced", "precision"]
    profile_thresholds: dict[str, list[float]] = {profile: [] for profile in profile_names}
    profile_terms: dict[str, list[dict[str, Any]]] = {profile: [] for profile in profile_names}
    per_term: list[dict[str, Any]] = []
    for index, term in enumerate(union_terms):
        mask = counts[:, index] > 0
        fits = {profile: fit_threshold(probs[mask, index], target[mask, index], profile) for profile in profile_names}
        fit = fits["f1"]
        for profile in profile_names:
            profile_thresholds[profile].append(fits[profile]["threshold"])
            profile_terms[profile].append(
                {
                    **term,
                    "threshold": round(fits[profile]["threshold"], 4),
                    "precision": round(fits[profile]["precision"], 4),
                    "recall": round(fits[profile]["recall"], 4),
                    "f1": round(fits[profile]["f1"], 4),
                    "samples": int(mask.sum()),
                    "positives": int(target[mask, index].sum()),
                    "mean_model_count": round(float(counts[mask, index].mean()), 4),
                }
            )
        per_term.append(
            {
                **term,
                "threshold": round(fit["threshold"], 4),
                "precision": round(fit["precision"], 4),
                "recall": round(fit["recall"], 4),
                "f1": round(fit["f1"], 4),
                "samples": int(mask.sum()),
                "positives": int(target[mask, index].sum()),
                "mean_model_count": round(float(counts[mask, index].mean()), 4),
            }
        )

    profile_arrays = {profile: np.asarray(values, dtype=np.float32) for profile, values in profile_thresholds.items()}
    threshold_array = profile_arrays["f1"]
    metrics = {
        "bce": round(bce(probs, target), 6),
        **{key: round(value, 6) for key, value in prf_matrix(probs, target, threshold_array).items()},
    }
    profile_metrics = {
        profile: {
            "bce": round(bce(probs, target), 6),
            **{key: round(value, 6) for key, value in prf_matrix(probs, target, profile_arrays[profile]).items()},
        }
        for profile in profile_names
    }
    result = {
        "source": {
            "checkpoint_globs": args.checkpoint_glob,
            "checkpoints": [str(path) for path in paths],
            "samples": str(args.samples),
            "oof_samples": len(sample_ids),
        },
        "metrics": metrics,
        "terms": per_term,
        "thresholds_by_id": {term["id"]: float(threshold_array[index]) for index, term in enumerate(union_terms)},
        "profiles": {
            profile: {
                "metrics": profile_metrics[profile],
                "terms": profile_terms[profile],
                "thresholds_by_id": {
                    term["id"]: float(profile_arrays[profile][index]) for index, term in enumerate(union_terms)
                },
            }
            for profile in profile_names
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(args.output), "metrics": metrics, "oof_samples": len(sample_ids)}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
