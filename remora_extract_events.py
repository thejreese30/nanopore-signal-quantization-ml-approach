#!/usr/bin/env python
"""
Extract event-level records from a Remora chunk dataset.

Each output record contains:
    - chunk_index / read_id for bookkeeping
    - base_index within the chunk
    - nucleotide at that position
    - k-mer string (using metadata k-mer context, padded with N on edges)
    - start/end offsets into the chunk signal
    - mean and standard deviation of the event signal
    - the signal samples themselves (as a Python list)

This produces a JSON Lines file that downstream tooling (RawHash quantizer,
neural models, etc.) can consume without re-reading the `.npy` blobs.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Sequence

import numpy as np


def load_metadata(dataset_dir: Path) -> dict:
    meta_path = dataset_dir / "metadata.jsn"
    if not meta_path.is_file():
        raise FileNotFoundError(f"Missing metadata.jsn in {dataset_dir}")
    with meta_path.open() as fh:
        return json.load(fh)


def pad_kmer(seq: str, pos: int, left: int, right: int) -> str:
    total_left = max(0, left - pos)
    total_right = max(0, (pos + right + 1) - len(seq))
    kmer = seq[max(0, pos - left) : pos + right + 1]
    if total_left:
        kmer = "N" * total_left + kmer
    if total_right:
        kmer = kmer + "N" * total_right
    return kmer


def iter_events(
    signals: np.ndarray,
    sequences: Sequence[str],
    seq_lengths: np.ndarray,
    seq_to_sig: np.ndarray,
    read_ids: Sequence[str],
    left: int,
    right: int,
) -> Sequence[dict]:
    for chunk_idx in range(signals.shape[0]):
        seq_len = int(seq_lengths[chunk_idx])
        if seq_len <= 0:
            continue

        seq = sequences[chunk_idx][:seq_len]
        sig = signals[chunk_idx]
        mapping = seq_to_sig[chunk_idx]
        read_id = read_ids[chunk_idx]

        for base_idx in range(seq_len):
            start = int(mapping[base_idx])
            end = int(mapping[base_idx + 1])
            if start < 0 or end <= start:
                continue

            segment = sig[start:end]
            if segment.size == 0:
                continue

            base = seq[base_idx]
            kmer = pad_kmer(seq, base_idx, left, right)
            mean = float(segment.mean())
            std = float(segment.std(ddof=0))

            yield {
                "chunk_index": chunk_idx,
                "read_id": str(read_id),
                "base_index": base_idx,
                "base": base,
                "kmer": kmer,
                "signal_start": start,
                "signal_end": end,
                "signal_mean": mean,
                "signal_std": std,
                "signal_values": segment.astype(float).tolist(),
            }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Flatten a Remora chunk dataset into per-event JSON records."
    )
    parser.add_argument(
        "--dataset",
        required=True,
        type=Path,
        help="Path to the Remora chunk output directory (e.g., remora_out/chunks)",
    )
    parser.add_argument(
        "--output",
        required=True,
        type=Path,
        help="Destination JSONL file for the event records.",
    )
    parser.add_argument(
        "--max-events",
        type=int,
        default=None,
        help="Optional limit on number of events to emit (for quick inspection).",
    )
    args = parser.parse_args()

    dataset_dir = args.dataset
    if not dataset_dir.is_dir():
        raise NotADirectoryError(f"{dataset_dir} is not a directory")

    metadata = load_metadata(dataset_dir)
    left, right = metadata.get("kmer_context_bases", [4, 4])

    signals = np.load(dataset_dir / "signal.npy", mmap_mode="r")
    sequences = np.load(dataset_dir / "sequence.npy", allow_pickle=True)
    seq_lengths = np.load(dataset_dir / "sequence_lengths.npy", mmap_mode="r")
    seq_to_sig = np.load(
        dataset_dir / "sequence_to_signal_mapping.npy", mmap_mode="r"
    )
    read_ids = np.load(dataset_dir / "extra_read_id.npy", allow_pickle=True)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    num_written = 0

    with args.output.open("w") as out_f:
        for event in iter_events(
            signals,
            sequences,
            seq_lengths,
            seq_to_sig,
            read_ids,
            left,
            right,
        ):
            out_f.write(json.dumps(event, separators=(",", ":")) + "\n")
            num_written += 1
            if args.max_events is not None and num_written >= args.max_events:
                break

    print(f"[INFO] Wrote {num_written} events to {args.output}")


if __name__ == "__main__":
    main()
