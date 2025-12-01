#!/usr/bin/env python3
"""
Train the SSM bucket classifier on preprocessed Remora segments.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path
from typing import Optional

import torch
from torch.utils.data import DataLoader
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from tqdm import tqdm

from .dataset import SegmentDatasetConfig, SegmentWindowDataset, collate_batch
from .model import SSMBucketConfig, SSMBucketModel


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train the SSM bucket classifier.")
    parser.add_argument("--dataset", type=Path, required=True, help="Path to segments.npz produced by preprocessing.")
    parser.add_argument("--output-dir", type=Path, required=True, help="Directory to store checkpoints and logs.")
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-2)
    parser.add_argument("--train-fraction", type=float, default=0.8)
    parser.add_argument("--val-fraction", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--d-model", type=int, default=128)
    parser.add_argument("--num-layers", type=int, default=4)
    parser.add_argument("--d-state", type=int, default=16)
    parser.add_argument("--d-conv", type=int, default=4)
    parser.add_argument("--dropout", type=float, default=0.1)
    return parser.parse_args()


def accuracy(logits: torch.Tensor, labels: torch.Tensor) -> float:
    preds = logits.argmax(dim=-1)
    correct = (preds == labels).sum().item()
    return correct / labels.numel()


def train_one_epoch(
    model: SSMBucketModel,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
) -> tuple[float, float]:
    model.train()
    epoch_loss = 0.0
    epoch_acc = 0.0
    for signals, labels in tqdm(loader, desc="train", leave=False):
        signals = signals.to(device)
        labels = labels.to(device)
        optimizer.zero_grad()
        logits = model(signals)
        loss = torch.nn.functional.cross_entropy(logits, labels)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        epoch_loss += loss.item() * signals.size(0)
        epoch_acc += accuracy(logits.detach(), labels) * signals.size(0)
    total = len(loader.dataset)
    return epoch_loss / total, epoch_acc / total


def evaluate(model: SSMBucketModel, loader: DataLoader, device: torch.device) -> tuple[float, float]:
    model.eval()
    epoch_loss = 0.0
    epoch_acc = 0.0
    with torch.no_grad():
        for signals, labels in tqdm(loader, desc="eval", leave=False):
            signals = signals.to(device)
            labels = labels.to(device)
            logits = model(signals)
            loss = torch.nn.functional.cross_entropy(logits, labels)
            epoch_loss += loss.item() * signals.size(0)
            epoch_acc += accuracy(logits, labels) * signals.size(0)
    total = len(loader.dataset)
    return epoch_loss / total, epoch_acc / total


def main() -> None:
    args = parse_args()
    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    dataset = SegmentWindowDataset(npz_path=args.dataset)
    ds_config = SegmentDatasetConfig(
        dataset_path=args.dataset,
        train_fraction=args.train_fraction,
        val_fraction=args.val_fraction,
        seed=args.seed,
    )
    train_split, val_split, test_split = dataset.split(ds_config)

    train_loader = DataLoader(
        train_split,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=True,
        collate_fn=collate_batch,
    )
    val_loader = DataLoader(
        val_split,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True,
        collate_fn=collate_batch,
    )
    test_loader = DataLoader(
        test_split,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True,
        collate_fn=collate_batch,
    )

    config = SSMBucketConfig(
        window_length=dataset.window_length(),
        num_buckets=dataset.num_classes(),
        d_model=args.d_model,
        num_layers=args.num_layers,
        d_state=args.d_state,
        d_conv=args.d_conv,
        dropout=args.dropout,
    )
    device = torch.device(args.device)
    model = SSMBucketModel(config).to(device)

    optimizer = AdamW(model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)
    scheduler = CosineAnnealingLR(optimizer, T_max=args.epochs)

    history = {
        "train_loss": [],
        "train_accuracy": [],
        "val_loss": [],
        "val_accuracy": [],
    }

    best_val_acc = 0.0
    best_checkpoint: Optional[Path] = None

    for epoch in range(1, args.epochs + 1):
        print(f"[INFO] Epoch {epoch}/{args.epochs}")
        train_loss, train_acc = train_one_epoch(model, train_loader, optimizer, device)
        val_loss, val_acc = evaluate(model, val_loader, device)
        scheduler.step()

        history["train_loss"].append(train_loss)
        history["train_accuracy"].append(train_acc)
        history["val_loss"].append(val_loss)
        history["val_accuracy"].append(val_acc)

        print(
            f"[INFO] Train loss {train_loss:.4f} acc {train_acc:.4f} | "
            f"Val loss {val_loss:.4f} acc {val_acc:.4f}"
        )

        checkpoint_path = output_dir / f"checkpoint_epoch{epoch:03d}.pt"
        torch.save(
            {
                "epoch": epoch,
                "model_state": model.state_dict(),
                "optimizer_state": optimizer.state_dict(),
                "scheduler_state": scheduler.state_dict(),
                "config": asdict(config),
                "args": vars(args),
                "history": history,
            },
            checkpoint_path,
        )
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_checkpoint = checkpoint_path

    test_loss, test_acc = evaluate(model, test_loader, device)
    print(f"[INFO] Test loss {test_loss:.4f} acc {test_acc:.4f}")

    summary = {
        "best_val_accuracy": best_val_acc,
        "best_checkpoint": str(best_checkpoint) if best_checkpoint else None,
        "test_loss": test_loss,
        "test_accuracy": test_acc,
        "history": history,
    }
    with (output_dir / "training_summary.json").open("w") as fh:
        json.dump(summary, fh, indent=2)


if __name__ == "__main__":
    main()

