#!/usr/bin/env python
"""
Run RawHash with Remora segmentation points and compare quantization accuracy
against the SSM/Mamba model predictions.
"""

from __future__ import annotations

import argparse
import json
import shlex
import subprocess
import sys
import tempfile
from collections import Counter
from pathlib import Path
from typing import Dict, Tuple

import numpy as np


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate RawHash vs ML quantization accuracy.")
    parser.add_argument(
        "--segments-npz",
        type=Path,
        default=Path("data_test/segments.npz"),
        help="Path to segments.npz from preprocessing."
    )
    parser.add_argument(
        "--ml-predictions",
        type=Path,
        default=Path("data_test/ml_predictions.npy"),
        help="JSONL predictions from pipeline.ssm_bucket.infer (format: {segment_index, prediction})."
    )
    parser.add_argument(
        "--remora-jsonl",
        type=Path,
        default=Path("data_test/segs.jsonl"),
        help="Per-read segmentation JSONL (from preprocess --jsonl-output)."
    )
    parser.add_argument(
        "--rawhash-exe",
        type=Path,
        default=Path("../bin/rawhash2"),
        help="RawHash executable."
    )
    parser.add_argument(
        "--rawhash-options",
        type=str,
        default="--r10 -p ../extern/kmer_models/dna_r10.4.1_e8.2_400bps/9mer_levels_v1.txt -t 4 -o /dev/null",
        help="Additional RawHash CLI options (quoted string). Do not include --remora-segmentation or --quant-report.",
    )
    parser.add_argument(
        "--rawhash-target",
        type=str,
        default="d9_rawhash.ind",
        help="RawHash target (index or reference)."
    )
    parser.add_argument(
        "--signal-files",
        type=str,
        nargs="+",
        default=["read.pod5"],
        help="Query signal files (FAST5/POD5/SLOW5).",
    )
    parser.add_argument(
        "--quant-output",
        type=Path,
        default=None,
        help="Optional path for RawHash quantization JSONL. Defaults to a temporary file.",
    )
    parser.add_argument(
        "--report-json",
        type=Path,
        default=None,
        help="Optional path to write evaluation metrics as JSON.",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="If set, stream RawHash stdout/stderr to the console.",
    )
    return parser.parse_args()


def load_segments(npz_path: Path) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    data = np.load(npz_path, allow_pickle=True)
    labels = data["labels"].astype(np.int64)
    read_ids = data["read_ids"].astype(str)
    ranges = data["event_ranges"].astype(np.int64)
    return labels, read_ids, ranges


def build_index_map(read_ids: np.ndarray, ranges: np.ndarray) -> Dict[Tuple[str, int, int], int]: #key is the read
    index_map: Dict[Tuple[str, int, int], int] = {}
    for idx, (rid, rng) in enumerate(zip(read_ids, ranges)):
        key = (str(rid), int(rng[0]), int(rng[1]))
        # If duplicates exist we keep the first occurrence.
        index_map.setdefault(key, idx)
    return index_map


def load_ml_predictions(path: Path, num_events: int) -> np.ndarray:
    preds = np.full(num_events, -1, dtype=np.int64)
    with path.open() as fh:
        for line in fh:
            if not line.strip():
                continue
            record = json.loads(line)
            idx = int(record["segment_index"])
            if 0 <= idx < num_events:
                preds[idx] = int(record["prediction"])
    return preds


def load_rawhash_quantized(path: Path, index_map: Dict[Tuple[str, int, int], int], num_events: int) -> np.ndarray:
    preds = np.full(num_events, -1, dtype=np.int64)
    with path.open() as fh:
        for line in fh:
            if not line.strip():
                continue
            record = json.loads(line)
            read_id = record.get("read_id", "")
            events = record.get("events", [])
            for ev in events:
                key = (read_id, int(ev["start_sample"]), int(ev["end_sample"]))
                idx = index_map.get(key)
                if idx is not None:
                    preds[idx] = int(ev["quantized"])
    return preds


def check_and_rebuild_index(args: argparse.Namespace, expected_q: int) -> None:
    """Check if index exists and has correct q parameter. Rebuild if needed."""
    import struct

    index_path = Path(args.rawhash_target)

    # Check if index exists and has correct q
    needs_rebuild = False
    if not index_path.exists():
        print(f"[INFO] Index not found: {index_path}")
        needs_rebuild = True
    else:
        try:
            with open(index_path, 'rb') as f:
                magic = f.read(2)
                if magic != b'RI':
                    print(f"[WARN] Invalid index file format")
                    needs_rebuild = True
                else:
                    params = struct.unpack('7i', f.read(28))
                    index_q = params[3]
                    if index_q != expected_q:
                        print(f"[WARN] Index has q={index_q} but preprocessing used q={expected_q}")
                        needs_rebuild = True
                    else:
                        print(f"[INFO] Index verified: q={index_q}")
        except Exception as e:
            print(f"[WARN] Failed to read index: {e}")
            needs_rebuild = True

    if needs_rebuild:
        print(f"[INFO] Rebuilding index with q={expected_q}...")

        # Find reference file - look for ref.fa in common locations
        ref_candidates = [
            Path("../test/data/d9_ecoli_r1041/ref.fa"),
            Path("ref.fa"),
            Path("../test/data/ref.fa"),
        ]
        ref_path = None
        for candidate in ref_candidates:
            if candidate.exists():
                ref_path = candidate
                break

        if ref_path is None:
            raise FileNotFoundError(
                "Reference FASTA not found. Please specify reference file location or build index manually:\n"
                f"  {args.rawhash_exe} --r10 -q {expected_q} -p <pore_model> -d {index_path} <ref.fa>"
            )

        # Extract pore model path from rawhash_options
        pore_model = None
        options = shlex.split(args.rawhash_options)
        for i, opt in enumerate(options):
            if opt == '-p' and i + 1 < len(options):
                pore_model = options[i + 1]
                break

        if pore_model is None:
            raise ValueError("Pore model path not found in --rawhash-options")

        # Build index
        cmd = [
            str(args.rawhash_exe),
            '--r10',
            '-q', str(expected_q),
            '-p', pore_model,
            '-d', str(index_path),
            str(ref_path)
        ]

        print(f"[CMD] {' '.join(cmd)}")
        result = subprocess.run(cmd, check=False)
        if result.returncode != 0:
            raise RuntimeError(f"Index building failed with exit code {result.returncode}")

        print(f"[INFO] Index built successfully: {index_path}")


def run_rawhash(args: argparse.Namespace, quant_output: Path) -> None:
    cmd = [str(args.rawhash_exe)] #location of rawhash executable
    if args.rawhash_options:
        cmd.extend(shlex.split(args.rawhash_options))
    cmd.extend(
        [
            "--remora-segmentation",
            str(args.remora_jsonl),
            "--quant-report",
            str(quant_output),
            str(args.rawhash_target),
        ] #segmentation points from the groundt truthh and the reference index to map to, here ref index is built by rawhahash
    )
    cmd.extend(args.signal_files) #this is the raw pod5 input

    stdout_dest = None if args.verbose else subprocess.DEVNULL
    stderr_dest = None if args.verbose else subprocess.STDOUT
    result = subprocess.run(cmd, stdout=stdout_dest, stderr=stderr_dest, check=False)
    if result.returncode != 0:
        raise RuntimeError(
            f"RawHash exited with status {result.returncode}. Run with --verbose to inspect output."
        ) 


def compute_accuracy(preds: np.ndarray, labels: np.ndarray) -> Tuple[float, int]:
    mask = preds >= 0
    covered = int(mask.sum())
    if covered == 0:
        return 0.0, covered
    accuracy = float((preds[mask] == labels[mask]).sum()) / covered
    return accuracy, covered


def summarize_distribution(values: np.ndarray, top_k: int = 5) -> Dict[str, int]:
    mask = values >= 0
    if not np.any(mask):
        return {}
    counts = Counter(values[mask].tolist())
    most_common = counts.most_common(top_k)
    return {str(k): v for k, v in most_common}


def main() -> None:
    args = parse_args()

    if not args.remora_jsonl.is_file():
        raise SystemExit(f"Remora segmentation file not found: {args.remora_jsonl}")

    labels, read_ids, ranges = load_segments(args.segments_npz)
    num_events = labels.shape[0]
    index_map = build_index_map(read_ids, ranges)

    ml_preds = load_ml_predictions(args.ml_predictions, num_events)

    # Load metadata to get expected bucket count (to infer q)
    metadata_path = args.segments_npz.parent / "segments_metadata.json"
    if metadata_path.exists():
        with open(metadata_path) as f:
            metadata = json.load(f)
            bucket_count = metadata.get("bucket_count", 64)
            expected_q = int(np.log2(bucket_count))
            print(f"[INFO] Preprocessing used {bucket_count} buckets (q={expected_q})")
    else:
        print("[WARN] Metadata not found, assuming q=6 (64 buckets)")
        expected_q = 6

    # Check and rebuild index if necessary
    check_and_rebuild_index(args, expected_q)

    quant_output = args.quant_output
    temp_file = None
    if quant_output is None:
        temp_file = tempfile.NamedTemporaryFile(prefix="rawhash_quant_", suffix=".jsonl", delete=False)
        quant_output = Path(temp_file.name)
        temp_file.close()

    try:
        run_rawhash(args, quant_output)
    except RuntimeError as exc:
        if temp_file is not None:
            Path(temp_file.name).unlink(missing_ok=True)
        raise SystemExit(str(exc)) from exc

    rawhash_preds = load_rawhash_quantized(quant_output, index_map, num_events)

    ml_accuracy, ml_covered = compute_accuracy(ml_preds, labels)
    rawhash_accuracy, rawhash_covered = compute_accuracy(rawhash_preds, labels)

    overlap_mask = (ml_preds >= 0) & (rawhash_preds >= 0)
    overlap = int(overlap_mask.sum())
    overlap_agreement = 0.0
    if overlap > 0:
        overlap_agreement = float((ml_preds[overlap_mask] == rawhash_preds[overlap_mask]).sum()) / overlap

    metrics = {
        "counts": {
            "total_events": int(num_events),
            "ml_evaluated": ml_covered,
            "rawhash_evaluated": rawhash_covered,
            "ml_rawhash_overlap": overlap,
        },
        "accuracy": {
            "ml": ml_accuracy,
            "rawhash": rawhash_accuracy,
            "agreement_on_overlap": overlap_agreement,
        },
        "distributions": {
            "ml_top_buckets": summarize_distribution(ml_preds),
            "rawhash_top_buckets": summarize_distribution(rawhash_preds),
        },
    }

    if overlap == 0:
        metrics["accuracy"]["agreement_on_overlap"] = None

    if args.report_json:
        args.report_json.parent.mkdir(parents=True, exist_ok=True)
        with args.report_json.open("w") as fh:
            json.dump(metrics, fh, indent=2)

    print("Evaluation Summary")
    print(f"  Total segments            : {metrics['counts']['total_events']}")
    print(f"  ML evaluated segments     : {metrics['counts']['ml_evaluated']} (accuracy={metrics['accuracy']['ml']:.4f})")
    print(
        f"  RawHash evaluated segments: {metrics['counts']['rawhash_evaluated']} (accuracy={metrics['accuracy']['rawhash']:.4f})"
    )
    if overlap > 0:
        print(
            f"  Overlap (ML & RawHash)    : {overlap} (agreement={metrics['accuracy']['agreement_on_overlap']:.4f})"
        )
    else:
        print("  Overlap (ML & RawHash)    : 0 (agreement=N/A)")

    if temp_file is not None:
        Path(temp_file.name).unlink(missing_ok=True)


if __name__ == "__main__":
    if sys.version_info < (3, 9):
        raise SystemExit("Python 3.9 or newer is required.")
    main()
