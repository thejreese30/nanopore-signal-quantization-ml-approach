#!/usr/bin/env python3
"""
Convert a ground-truth JSONL dump (e.g., groundtruth_small.jsonl) into the
segments.npz format used by the SSM training/inference pipeline.

This mirrors the logic from preprocess_segments.py but skips the Remora chunk
parsing step since the events are already flattened in JSON. 


Basically the behavior is to take each event, reample its signal to fixed length, normalize its signal for the model, hash its kmer, then store information in  
segments.npz 
the event information and segment points are written to a separate file for rawhash (eg. segs.jsonl)
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Dict, Iterator, List

import numpy as np

from .hash_utils import BucketStats, hash_kmer_to_bucket
from .preprocess_segments import normalize_signal, resample_segment
from .rawhash_utils import load_rawhash_pore_model, get_rawhash_bucket_for_kmer, PoreModel


def iter_groundtruth_events(jsonl_path: Path) -> Iterator[dict]: #basically just gives each line as a dictionary if everything is properly contained, each line is a kmer
    with jsonl_path.open() as fh:
        for line_num, line in enumerate(fh, start=1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON on line {line_num} of {jsonl_path}: {exc}") from exc

            required = ("read_id", "kmer", "rr_start", "rr_end", "signal")
            missing = [field for field in required if field not in record]
            if missing:
                raise KeyError(f"Line {line_num} missing required fields: {missing}")

            yield record


def preprocess_groundtruth_jsonl(
    jsonl_path: Path,
    output_dir: Path,
    bucket_count: int,
    window_length: int,
    max_events: int | None = None,
    jsonl_output: Path | None = None,
    train_fraction: float = 0.8,
    val_fraction: float = 0.1,
    split_seed: int = 42,
    pore_model_path: Path | None = None,
    pore_k: int = 9,
    use_rawhash_labels: bool = True,
    pod5_path: Path | None = None,
) -> Path:
    # Load POD5 to get full read signals
    if pod5_path is None:
        raise ValueError("--pod5-path is required for exact RawHash matching")

    print(f"[INFO] Loading POD5 file: {pod5_path}")
    try:
        import pod5 as p5
    except ImportError:
        raise ImportError("pod5 library required. Install with: pip install pod5")

    # Load full signals from POD5
    print(f"[INFO] Reading full signals from POD5...")
    pod5_signals: Dict[str, np.ndarray] = {}
    with p5.Reader(pod5_path) as reader:
        for read_record in reader:
            pod5_signals[str(read_record.read_id)] = read_record.signal

    print(f"[INFO] Loaded {len(pod5_signals)} reads from POD5")

    # Collect events from JSONL
    print(f"[INFO] Collecting events from JSONL...")
    read_events: Dict[str, List[dict]] = defaultdict(list)

    for idx, event in enumerate(iter_groundtruth_events(jsonl_path)):
        read_id = str(event["read_id"])
        signal = np.asarray(event["signal"], dtype=np.float32)

        if signal.size == 0:
            continue

        read_events[read_id].append({
            "kmer": str(event["kmer"]),
            "signal": signal,
            "start": int(event["rr_start"]),
            "end": int(event["rr_end"]),
        })

        if max_events is not None and (idx + 1) >= max_events:
            break

    print(f"[INFO] Collected {len(read_events)} reads with {sum(len(evs) for evs in read_events.values())} events")

    # Process each read with C pipeline (exact RawHash match)
    print(f"[INFO] Processing reads with RawHash C pipeline...")
    from .rawhash_utils import process_read_segments_c

    windows: List[np.ndarray] = []
    labels: List[int] = []
    read_id_list: List[str] = []
    ranges: List[tuple[int, int]] = []
    event_meta: Dict[str, List[dict]] = defaultdict(list)
    read_to_indices: Dict[str, List[int]] = defaultdict(list)
    bucket_stats = BucketStats.create(bucket_count)

    for read_id, events in read_events.items():
        if read_id not in pod5_signals:
            print(f"[WARN] Read {read_id} not found in POD5, skipping")
            continue

        full_signal = pod5_signals[read_id]

        # Extract segment boundaries
        starts = np.array([ev["start"] for ev in events], dtype=np.uint32)
        ends = np.array([ev["end"] for ev in events], dtype=np.uint32)

        # Call C function: full signal + segments -> buckets
        buckets = process_read_segments_c(
            full_signal=full_signal,
            segment_starts=starts,
            segment_ends=ends,
            fine_min=-2.0,
            fine_max=2.0,
            fine_range=0.4,
            n_buckets=bucket_count
        )

        # Store results
        for i, event in enumerate(events):
            bucket = int(buckets[i])
            signal = event["signal"]
            start = event["start"]
            end = event["end"]

            # Prepare signal window for ML training
            resampled = resample_segment(signal, target_length=window_length)
            normalized_window, _, _ = normalize_signal(resampled)

            windows.append(normalized_window)
            labels.append(bucket)
            read_id_list.append(read_id)
            ranges.append((start, end))
            bucket_stats.observe(bucket)

            idx_in_dataset = len(labels) - 1
            event_meta[read_id].append({
                "index": idx_in_dataset,
                "start_sample": start,
                "end_sample": end,
                "bucket": int(bucket),
            })
            read_to_indices[read_id].append(idx_in_dataset)

    if not windows:
        raise RuntimeError(f"No valid events extracted from {jsonl_path}")

    output_dir.mkdir(parents=True, exist_ok=True)
    output_npz = output_dir / "segments.npz"
    np.savez_compressed(
        output_npz,
        signals=np.stack(windows, axis=0).astype(np.float32), #array of arrays
        labels=np.asarray(labels, dtype=np.int64),
        read_ids=np.asarray(read_id_list, dtype=object),
        event_ranges=np.asarray(ranges, dtype=np.int64),
    )

    metadata = {
        "bucket_count": bucket_count,
        "window_length": window_length,
        "num_segments": len(windows),
        "bucket_stats": bucket_stats.as_dict(),
        "source_jsonl": str(jsonl_path),
        "train_fraction": train_fraction,
        "val_fraction": val_fraction,
        "split_seed": split_seed,
        "label_type": "per_read_normalized_observed_signal",
        "normalization": "per_read_mean_std",
        "note": "Ground truth = quantize(observed_signal_mean, per_read_normalized) - matches RawHash behavior",
    }
    with (output_dir / "segments_metadata.json").open("w") as fh:
        json.dump(metadata, fh, indent=2)

    splits = assign_read_splits(
        read_to_indices, train_frac=train_fraction, val_frac=val_fraction, seed=split_seed
    )
    with (output_dir / "splits.json").open("w") as split_fh:
        json.dump(splits, split_fh, indent=2)

    if jsonl_output is not None: 
        jsonl_output.parent.mkdir(parents=True, exist_ok=True)
        with jsonl_output.open("w") as fh: #basically for each read, write all events and correspoing info to jsonl. important that start, end are written for rawhash
            for read_id, events in event_meta.items():
                events_sorted = sorted(events, key=lambda e: e["start_sample"])
                record = {"read_id": read_id, "events": events_sorted}
                fh.write(json.dumps(record, separators=(",", ":")) + "\n")

    return output_npz


def assign_read_splits(
    read_to_indices: Dict[str, List[int]],
    train_frac: float = 0.8,
    val_frac: float = 0.1,
    seed: int = 42,
) -> dict: #partitions whole reads into train/val/test splits
    read_ids = sorted(read_to_indices.keys())
    rng = np.random.default_rng(seed)
    rng.shuffle(read_ids)
    num_reads = len(read_ids)
    train_cut = int(num_reads * train_frac)
    val_cut = train_cut + int(num_reads * val_frac)
    splits = {"train": [], "val": [], "test": []}
    for idx, rid in enumerate(read_ids):
        if idx < train_cut:
            splits["train"].extend(read_to_indices[rid])
        elif idx < val_cut:
            splits["val"].extend(read_to_indices[rid])
        else:
            splits["test"].extend(read_to_indices[rid])
    return {k: sorted(v) for k, v in splits.items()}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Preprocess groundtruth JSONL into segments.npz")
    parser.add_argument("--input", type=Path, required=True, help="Path to groundtruth JSONL file.")
    parser.add_argument("--output-dir", type=Path, required=True, help="Directory to write processed artefacts.")
    parser.add_argument("--bucket-count", type=int, default=1024, help="Number of hash buckets.")
    parser.add_argument("--window-length", type=int, default=256, help="Resampled window length per segment.")
    parser.add_argument("--max-events", type=int, default=None, help="Optional limit for debugging.")
    parser.add_argument(
        "--jsonl-output",
        type=Path,
        default=None,
        help="Optional per-read segmentation JSONL path for RawHash integration.",
    )
    parser.add_argument("--train-fraction", type=float, default=0.8)
    parser.add_argument("--val-fraction", type=float, default=0.1)
    parser.add_argument("--split-seed", type=int, default=42)
    parser.add_argument(
        "--pore-model",
        type=Path,
        required=True,
        help="Path to RawHash pore model file (e.g., kmer_models/dna_r10.4.1_e8.2_400bps/9mer_levels_v1.txt).",
    )
    parser.add_argument(
        "--pore-k",
        type=int,
        default=9,
        help="k-mer size for pore model (default 9 for R10.4.1).",
    )
    parser.add_argument(
        "--no-rawhash-labels",
        action="store_true",
        default=False,
        help="Use legacy kmer-hash buckets instead of pore-model-derived buckets.",
    )
    parser.add_argument(
        "--pod5-path",
        type=Path,
        required=True,
        help="Path to POD5 file containing full read signals (required for exact RawHash matching).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    jsonl_path = args.input
    if not jsonl_path.is_file():
        raise FileNotFoundError(f"Input JSONL not found: {jsonl_path}")

    output_npz = preprocess_groundtruth_jsonl(
        jsonl_path=jsonl_path,
        output_dir=args.output_dir,
        bucket_count=args.bucket_count,
        window_length=args.window_length,
        max_events=args.max_events,
        jsonl_output=args.jsonl_output,
        train_fraction=args.train_fraction,
        val_fraction=args.val_fraction,
        split_seed=args.split_seed,
        pore_model_path=args.pore_model,
        pore_k=args.pore_k,
        use_rawhash_labels=not args.no_rawhash_labels,
        pod5_path=args.pod5_path,
    )
    print(f"[INFO] Wrote processed segments to {output_npz}")


if __name__ == "__main__":
    main()
