from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def load_samples(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def mean_pool(last_hidden_state, attention_mask):
    import torch

    mask = attention_mask.unsqueeze(-1).expand(last_hidden_state.size()).float()
    summed = (last_hidden_state * mask).sum(dim=1)
    counts = mask.sum(dim=1).clamp(min=1e-9)
    return summed / counts


def main() -> None:
    parser = argparse.ArgumentParser(description="Build semantic embedding tensors for preprocessed Zhouyi samples.")
    parser.add_argument("--samples", type=Path, default=Path("processed/samples.jsonl"))
    parser.add_argument("--output", type=Path, default=Path("processed/semantic_embeddings.npz"))
    parser.add_argument("--model", default="ethanyt/guwenbert-base")
    parser.add_argument(
        "--representation",
        choices=["last_hidden", "hidden_layer"],
        default="last_hidden",
        help="Frozen LM representation to export. hidden_layer uses outputs.hidden_states[layer].",
    )
    parser.add_argument("--hidden-layer", type=int, default=-1, help="Layer index used when --representation hidden_layer.")
    parser.add_argument("--pooling", choices=["cls", "mean"], default="mean")
    parser.add_argument("--pca-dim", type=int, default=64)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--max-length", type=int, default=128)
    args = parser.parse_args()

    try:
        import torch
        from transformers import AutoModel, AutoTokenizer
    except Exception as exc:
        raise SystemExit(
            "Missing embedding dependencies. Install torch and transformers before running this script."
        ) from exc

    samples = load_samples(args.samples)
    texts = [sample["text"] for sample in samples]
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModel.from_pretrained(args.model)
    model.eval()

    vectors = []
    with torch.no_grad():
        for start in range(0, len(texts), args.batch_size):
            batch_texts = texts[start : start + args.batch_size]
            encoded = tokenizer(
                batch_texts,
                padding=True,
                truncation=True,
                max_length=args.max_length,
                return_tensors="pt",
            )
            outputs = model(**encoded, output_hidden_states=args.representation == "hidden_layer")
            if args.representation == "hidden_layer":
                hidden_states = outputs.hidden_states
                layer = args.hidden_layer
                if layer < 0:
                    layer = len(hidden_states) + layer
                if layer < 0 or layer >= len(hidden_states):
                    raise ValueError(f"hidden layer {args.hidden_layer} is outside available range 0..{len(hidden_states) - 1}")
                token_states = hidden_states[layer]
            else:
                token_states = outputs.last_hidden_state
            if args.pooling == "cls":
                pooled = token_states[:, 0, :]
            else:
                pooled = mean_pool(token_states, encoded["attention_mask"])
            vectors.append(pooled.cpu().numpy())

    embeddings = np.concatenate(vectors, axis=0).astype("float32")
    if args.pca_dim and args.pca_dim < embeddings.shape[1]:
        try:
            from sklearn.decomposition import PCA
        except Exception as exc:
            raise SystemExit("Missing sklearn; install scikit-learn or set --pca-dim 0.") from exc
        embeddings = PCA(n_components=args.pca_dim, random_state=0).fit_transform(embeddings).astype("float32")

    structure = np.asarray([sample["structure"] for sample in samples], dtype="float32")
    moving_onehot = np.asarray([sample["moving_onehot"] for sample in samples], dtype="float32")
    moving_position = np.asarray([sample["moving_position"] for sample in samples], dtype="int64")
    yao_value = np.asarray([sample["yao_value"] for sample in samples], dtype="int64")
    sample_id = np.asarray([sample["sample_id"] for sample in samples])
    text_type = np.asarray([sample["text_type"] for sample in samples])

    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.output,
        embeddings=embeddings,
        structure=structure,
        moving_onehot=moving_onehot,
        moving_position=moving_position,
        yao_value=yao_value,
        sample_id=sample_id,
        text_type=text_type,
        representation=np.asarray(args.representation),
        hidden_layer=np.asarray(args.hidden_layer, dtype="int64"),
        pooling=np.asarray(args.pooling),
        model_name=np.asarray(args.model),
    )
    print(f"samples={len(samples)}")
    print(f"embedding_shape={embeddings.shape}")
    print(f"output={args.output.resolve()}")


if __name__ == "__main__":
    main()
