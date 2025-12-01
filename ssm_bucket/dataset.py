"""
PyTorch dataset wrappers for SSM bucket training.

Expected input artefact (produced by `preprocess_segments.py`):
    - `.npz` file with arrays:
        * signals: float32 array of shape (N, window_length)
        * labels: int64 array of shape (N,)
        * read_ids: numpy object array of shape (N,) for traceability
        * event_ranges: int64 array of shape (N, 2) storing start/end sample indices
    - metadata JSON file with preprocessing configuration (optional but recommended)
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterable, Optional, Sequence

import numpy as np
import torch
from torch.utils.data import Dataset, Subset, random_split


@dataclass(frozen=True)
class SegmentDatasetConfig:
    """Configuration for reproducible dataset splits."""

    dataset_path: Path
    train_fraction: float = 0.8
    val_fraction: float = 0.1
    seed: int = 42

    def __post_init__(self) -> None:
        if not (0.0 < self.train_fraction < 1.0):
            raise ValueError("train_fraction must be in (0, 1)")
        if not (0.0 <= self.val_fraction < 1.0):
            raise ValueError("val_fraction must be in [0, 1)")
        if self.train_fraction + self.val_fraction >= 1.0:
            raise ValueError("train_fraction + val_fraction must be < 1.0")


class SegmentWindowDataset(Dataset[tuple[torch.Tensor, torch.Tensor]]):
    """
    Dataset of normalized signal windows with hashed bucket labels.

    Returns:
        signal_tensor: (window_length,) float32 tensor
        label_tensor: (1,) long tensor
    """

    def __init__(self, npz_path: Path, transform: Optional[Callable[[torch.Tensor], torch.Tensor]] = None):
        self.npz_path = Path(npz_path)
        if not self.npz_path.is_file():
            raise FileNotFoundError(f"Dataset file not found: {self.npz_path}")

        # read_ids/event metadata are stored as Python objects, so we must allow pickles.
        data = np.load(self.npz_path, allow_pickle=True)
        required_keys = {"signals", "labels", "read_ids", "event_ranges"}
        missing = required_keys - set(data.files)
        if missing:
            raise KeyError(f"Dataset missing required arrays: {sorted(missing)}")

        self.signals = data["signals"].astype(np.float32)
        self.labels = data["labels"].astype(np.int64)
        self.read_ids = data["read_ids"]
        self.event_ranges = data["event_ranges"].astype(np.int64)
        self.transform = transform
        self.splits = self._load_splits()

        if self.signals.ndim != 2:
            raise ValueError(f"signals array must be 2-D, got shape {self.signals.shape}")
        if self.labels.ndim != 1 or self.labels.shape[0] != self.signals.shape[0]:
            raise ValueError("labels array must be 1-D with same length as signals")
        if self.event_ranges.shape != (self.signals.shape[0], 2):
            raise ValueError("event_ranges must be shaped (N, 2)")

    def __len__(self) -> int:
        return self.signals.shape[0]

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        signal = torch.from_numpy(self.signals[idx])
        label = torch.tensor(self.labels[idx], dtype=torch.long)
        if self.transform is not None:
            signal = self.transform(signal)
        return signal, label

    def window_length(self) -> int:
        return int(self.signals.shape[1])

    def num_classes(self) -> int:
        return int(self.labels.max() + 1)

    def _load_splits(self) -> Optional[dict[str, list[int]]]:
        split_path = self.npz_path.with_name("splits.json")
        if split_path.is_file():
            with split_path.open() as fh:
                splits = json.load(fh)
            return {k: sorted(map(int, v)) for k, v in splits.items()}
        return None

    def split(self, config: SegmentDatasetConfig) -> tuple[Dataset, Dataset, Dataset]:
        """
        Create deterministic train/validation/test splits.
        """
        if self.splits is not None:
            return (
                Subset(self, self.splits.get("train", [])),
                Subset(self, self.splits.get("val", [])),
                Subset(self, self.splits.get("test", [])),
            )
        num_samples = len(self)
        gen = torch.Generator().manual_seed(config.seed)
        train_len = int(num_samples * config.train_fraction)
        val_len = int(num_samples * config.val_fraction)
        test_len = num_samples - train_len - val_len
        splits = random_split(self, [train_len, val_len, test_len], generator=gen)
        return tuple(splits)  # type: ignore[return-value]


def collate_batch(batch: Sequence[tuple[torch.Tensor, torch.Tensor]]) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Stack a batch of (signal, label) pairs into tensors.
    """
    signals, labels = zip(*batch)
    return torch.stack(list(signals), dim=0), torch.stack(list(labels), dim=0)
