#!/usr/bin/env python3
"""
Preprocess Remora segmentation events into fixed-length signal windows with
hashed bucket labels for SSM training.

Example usage:
    python -m pipeline.ssm_bucket.preprocess_segments \
        --dataset remora_out/chunks \
        --output-dir work/ssm_segments \
        --bucket-count 1024 \
        --window-length 256
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Dict, Iterator, List, Sequence

import numpy as np

from .hash_utils import BucketStats, hash_kmer_to_bucket


def load_metadata(dataset_dir: Path) -> dict:
    meta_path = dataset_dir / "metadata.jsn"
    if not meta_path.is_file():
        raise FileNotFoundError(f"Missing metadata.jsn in {dataset_dir}")
    with meta_path.open() as fh:
        return json.load(fh)


def iter_events(
    signals: np.ndarray,
    sequences: Sequence[str],
    seq_lengths: np.ndarray,
    seq_to_sig: np.ndarray,
    read_ids: Sequence[str],
    left: int,
    right: int,
) -> Iterator[dict]:
    """
    Iterate over Remora events, mirroring the logic from `remora_extract_events.py`
    but yielding raw arrays to avoid JSON serialization overhead.
    """
    for chunk_idx in range(signals.shape[0]):
        seq_len = int(seq_lengths[chunk_idx])
        if seq_len <= 0:
            continue

        seq = sequences[chunk_idx][:seq_len]
        sig = signals[chunk_idx]
        mapping = seq_to_sig[chunk_idx]
        read_id = str(read_ids[chunk_idx])

        for base_idx in range(seq_len):
            start = int(mapping[base_idx])
            end = int(mapping[base_idx + 1])
            if start < 0 or end <= start:
                continue

            segment = sig[start:end]
            if segment.size == 0:
                continue

            kmer = pad_kmer(seq, base_idx, left, right)

            yield {
                "chunk_index": chunk_idx,
                "read_id": read_id,
                "base_index": base_idx,
                "kmer": kmer,
                "start_sample": start,
                "end_sample": end,
                "signal": segment.astype(np.float32),
            }


def pad_kmer(seq: str, pos: int, left: int, right: int) -> str:
    total_left = max(0, left - pos)
    total_right = max(0, (pos + right + 1) - len(seq))
    kmer = seq[max(0, pos - left) : pos + right + 1]
    if total_left:
        kmer = "N" * total_left + kmer
    if total_right:
        kmer = kmer + "N" * total_right
    return kmer


def resample_segment(segment: np.ndarray, target_length: int) -> np.ndarray:
    """
    Resample a 1-D segment to a fixed length using linear interpolation.
    """
    if target_length <= 0:
        raise ValueError("target_length must be positive")
    if segment.size == target_length:
        return segment

    x = np.linspace(0.0, 1.0, num=segment.size, endpoint=False, dtype=np.float32)
    xp = np.linspace(0.0, 1.0, num=target_length, endpoint=False, dtype=np.float32)
    resampled = np.interp(xp, x, segment).astype(np.float32)
    return resampled


def normalize_signal(signal: np.ndarray) -> tuple[np.ndarray, float, float]:
    mean = float(signal.mean())
    std = float(signal.std(ddof=0))
    if std < 1e-6:
        std = 1e-6
    normalized = (signal - mean) / std #numpy operation
    return normalized.astype(np.float32), mean, std


def preprocess_dataset(
    dataset_dir: Path,
    output_dir: Path,
    bucket_count: int,
    window_length: int,
    max_events: int | None = None,
    jsonl_output: Path | None = None,
) -> Path:
    metadata = load_metadata(dataset_dir)
    left, right = metadata.get("kmer_context_bases", [4, 4])

    signals = np.load(dataset_dir / "signal.npy", mmap_mode="r")
    sequences = np.load(dataset_dir / "sequence.npy", allow_pickle=True)
    seq_lengths = np.load(dataset_dir / "sequence_lengths.npy", mmap_mode="r")
    seq_to_sig = np.load(dataset_dir / "sequence_to_signal_mapping.npy", mmap_mode="r")
    read_ids = np.load(dataset_dir / "extra_read_id.npy", allow_pickle=True)

    windows: list[np.ndarray] = []
    labels: list[int] = []
    read_id_list: list[str] = []
    ranges: list[tuple[int, int]] = []
    event_meta = defaultdict(list)  # type: Dict[str, List[dict]]
    bucket_stats = BucketStats.create(bucket_count)

    for idx, event in enumerate(
        iter_events(signals, sequences, seq_lengths, seq_to_sig, read_ids, left, right)
    ):
        bucket = hash_kmer_to_bucket(event["kmer"], num_buckets=bucket_count)
        resampled = resample_segment(event["signal"], target_length=window_length)
        normalized, _, _ = normalize_signal(resampled)

        windows.append(normalized)
        labels.append(bucket)
        read_id_list.append(event["read_id"])
        ranges.append((event["start_sample"], event["end_sample"]))
        bucket_stats.observe(bucket)

        event_meta[event["read_id"]].append(
            {
                "index": len(labels) - 1,
                "start_sample": int(event["start_sample"]),
                "end_sample": int(event["end_sample"]),
                "bucket": int(bucket),
            }
        )

        if max_events is not None and (idx + 1) >= max_events:
            break

    if not windows:
        raise RuntimeError("No valid events were extracted from the dataset")

    output_dir.mkdir(parents=True, exist_ok=True)
    output_npz = output_dir / "segments.npz"
    np.savez_compressed(
        output_npz,
        signals=np.stack(windows, axis=0).astype(np.float32),
        labels=np.asarray(labels, dtype=np.int64),
        read_ids=np.asarray(read_id_list, dtype=object),
        event_ranges=np.asarray(ranges, dtype=np.int64),
    )

    metadata_out = {
        "bucket_count": bucket_count,
        "window_length": window_length,
        "num_segments": len(windows),
        "bucket_stats": bucket_stats.as_dict(),
        "source_dataset": str(dataset_dir),
        "kmer_context": {"left": left, "right": right},
    }
    with (output_dir / "segments_metadata.json").open("w") as out_meta:
        json.dump(metadata_out, out_meta, indent=2)

    if jsonl_output is not None:
        jsonl_output.parent.mkdir(parents=True, exist_ok=True)
        with jsonl_output.open("w") as fh:
            for read_id, events in event_meta.items():
                events_sorted = sorted(events, key=lambda e: e["start_sample"])
                record = {"read_id": read_id, "events": events_sorted}
                fh.write(json.dumps(record, separators=(",", ":")) + "\n")

    return output_npz


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Preprocess Remora segments for SSM training.")
    parser.add_argument("--dataset", type=Path, required=True, help="Path to Remora chunk dataset directory.")
    parser.add_argument("--output-dir", type=Path, required=True, help="Directory to write processed artefacts.")
    parser.add_argument("--bucket-count", type=int, default=1024, help="Number of hash buckets.")
    parser.add_argument("--window-length", type=int, default=256, help="Resampled window length per segment.")
    parser.add_argument("--max-events", type=int, default=None, help="Optional limit for debugging.")
    parser.add_argument(
        "--jsonl-output",
        type=Path,
        default=None,
        help="Optional JSONL path to store per-read segmentation (start/end/bucket/index).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    dataset_dir = args.dataset
    if not dataset_dir.is_dir():
        raise NotADirectoryError(f"{dataset_dir} is not a directory")

    output_npz = preprocess_dataset(
        dataset_dir=dataset_dir,
        output_dir=args.output_dir,
        bucket_count=args.bucket_count,
        window_length=args.window_length,
        max_events=args.max_events,
        jsonl_output=args.jsonl_output,
    )

    print(f"[INFO] Wrote processed segments to {output_npz}")


if __name__ == "__main__":
    main()
