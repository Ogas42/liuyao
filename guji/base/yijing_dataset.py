from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset


def bits_to_key(bits: torch.Tensor | np.ndarray) -> str:
    values = bits.detach().cpu().numpy() if isinstance(bits, torch.Tensor) else bits
    return "".join(str(int(round(float(bit)))) for bit in values)


def sample_order(sample_id: str) -> int:
    match = re.match(r"^(\d+)_", sample_id)
    if match is None:
        return -1
    return int(match.group(1))


class YijingVAEDataset(Dataset):
    def __init__(self, embedding_path: str | Path, include_moving_position: bool = True) -> None:
        data = np.load(embedding_path, allow_pickle=True)
        self.embeddings = torch.tensor(data["embeddings"], dtype=torch.float32)
        self.structure_bits = torch.tensor(data["structure"], dtype=torch.float32)
        self.moving_onehot = torch.tensor(data["moving_onehot"], dtype=torch.float32)
        self.moving_position = torch.tensor(data["moving_position"], dtype=torch.long)
        self.yao_value = torch.tensor(data["yao_value"], dtype=torch.long)
        self.sample_id = data["sample_id"]
        self.text_type = data["text_type"] if "text_type" in data.files else np.asarray([""] * len(self.sample_id))
        self.hexagram_order = torch.tensor([sample_order(str(item)) for item in self.sample_id], dtype=torch.long)
        self.include_moving_position = include_moving_position

    def __len__(self) -> int:
        return int(self.embeddings.shape[0])

    def __getitem__(self, index: int) -> dict[str, torch.Tensor | str]:
        structure_bits = self.structure_bits[index]
        structure = structure_bits
        if self.include_moving_position:
            structure = torch.cat([structure, self.moving_onehot[index]], dim=0)
        moving_position = self.moving_position[index]
        position_class = moving_position + 1
        if moving_position < 0:
            position_class = torch.tensor(0, dtype=torch.long)
        return {
            "index": torch.tensor(index, dtype=torch.long),
            "structure_bits": structure_bits,
            "position_class": position_class,
            "moving_position": moving_position,
            "moving_onehot": self.moving_onehot[index],
            "yao_value": self.yao_value[index],
            "hexagram_order": self.hexagram_order[index],
            "hexagram_key": bits_to_key(structure_bits),
            "text_type": str(self.text_type[index]),
            "input_a_structure": structure,
            "input_b_semantics": self.embeddings[index],
            "structure": structure,
            "semantics": self.embeddings[index],
            "sample_id": str(self.sample_id[index]),
        }


def create_dataloader(
    embedding_path: str | Path,
    batch_size: int = 16,
    shuffle: bool = True,
    include_moving_position: bool = True,
) -> DataLoader:
    dataset = YijingVAEDataset(embedding_path, include_moving_position=include_moving_position)
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle)
