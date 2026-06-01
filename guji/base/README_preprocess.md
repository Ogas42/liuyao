# Zhouyi preprocessing

This folder contains the character normalization, structural alignment, embedding, and PyTorch dataset entry points for `周易.txt`.

## 1. Normalize and align structure

```powershell
python preprocess_yijing.py --input 周易.txt --output-dir processed
```

Outputs:

- `processed/hexagrams.json`: keyed by the bottom-to-top six-line binary key.
- `processed/hexagrams_by_order.json`: the same records in King Wen order.
- `processed/samples.jsonl`: one sample for each gua ci and each regular yao ci.
- `processed/warnings.txt`: parse and consistency warnings.

The default punctuation mode keeps only Chinese characters plus `，` and `。`.
For pure Hanzi text, use:

```powershell
python preprocess_yijing.py --punctuation han_only
```

## 2. Build semantic embeddings

```powershell
python embed_yijing.py --model ethanyt/guwenbert-base --pooling mean --pca-dim 64
```

This requires `torch`, `transformers`, `numpy`, and `scikit-learn` when PCA is enabled.
The output is `processed/semantic_embeddings.npz`.

## 3. Use the DataLoader

```python
from yijing_dataset import create_dataloader

loader = create_dataloader("processed/semantic_embeddings.npz", batch_size=16, shuffle=True)
batch = next(iter(loader))
structure = batch["structure"]
semantics = batch["semantics"]
```
