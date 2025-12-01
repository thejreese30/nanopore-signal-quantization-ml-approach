#!/usr/bin/env python3
"""
Run inference with a trained SSM bucket model and export predictions.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path, PosixPath

import torch
from torch.serialization import add_safe_globals
from torch.utils.data import DataLoader
from tqdm import tqdm

from .dataset import SegmentWindowDataset, collate_batch
from .model import SSMBucketConfig, SSMBucketModel


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Inference for SSM bucket classifier.")
    parser.add_argument("--dataset", type=Path, required=True, help="Path to segments.npz.")
    parser.add_argument("--checkpoint", type=Path, required=True, help="Checkpoint file produced by train.py.")
    parser.add_argument("--output", type=Path, required=True, help="JSONL file for predictions.")
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--num-workers", type=int, default=2)
    return parser.parse_args()


def load_model(checkpoint_path: Path, num_buckets: int, window_length: int, device: torch.device) -> SSMBucketModel:
    # Allowlist pathlib.PosixPath objects stored in our checkpoints (PyTorch >=2.6 weights_only safeguard).
    add_safe_globals([Path, PosixPath])
    checkpoint = torch.load(checkpoint_path, map_location=device)
    config_dict = checkpoint.get("config")
    if config_dict is None:
        raise KeyError("Checkpoint missing 'config'")
    config = SSMBucketConfig(
        window_length=window_length,
        num_buckets=num_buckets,
        d_model=config_dict.get("d_model", 128),
        num_layers=config_dict.get("num_layers", 4),
        d_state=config_dict.get("d_state", 16),
        d_conv=config_dict.get("d_conv", 4),
        dropout=config_dict.get("dropout", 0.1),
    )
    model = SSMBucketModel(config)
    model.load_state_dict(checkpoint["model_state"])
    model.to(device)
    model.eval()
    return model


def main() -> None:
    args = parse_args()
    dataset = SegmentWindowDataset(npz_path=args.dataset)

    device = torch.device(args.device)
    model = load_model(args.checkpoint, dataset.num_classes(), dataset.window_length(), device)

    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True,
        collate_fn=collate_batch,
    )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w") as out_f:
        index_offset = 0
        with torch.no_grad():
            for signals, labels in tqdm(loader, desc="infer", leave=False):
                signals = signals.to(device)
                logits = model(signals)
                probs = torch.softmax(logits, dim=-1)
                preds = probs.argmax(dim=-1).cpu().tolist()
                probs = probs.cpu().tolist()
                labels = labels.tolist()

                for i, (pred, label, prob_vec) in enumerate(zip(preds, labels, probs)):
                    record = {
                        "segment_index": index_offset + i,
                        "prediction": int(pred),
                        "label": int(label),
                        "probabilities": prob_vec,
                    }
                    out_f.write(json.dumps(record, separators=(",", ":")) + "\n")
                index_offset += len(preds)

    print(f"[INFO] Wrote predictions to {args.output}")


if __name__ == "__main__":
    main()
