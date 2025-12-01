#!/usr/bin/env python
"""
Complete ML vs RawHash evaluation pipeline wrapper.

Orchestrates both phases:
- Phase 1: Preprocessing + Training
- Phase 2: Inference + Evaluation

This script delegates to run_phase1.py and run_phase2.py.
"""

import argparse
import subprocess
import sys
from pathlib import Path


def run_phase(phase_script: str, args: list[str]) -> bool:
    """Run a phase script with arguments."""
    cmd = [sys.executable, phase_script] + args
    print(f"\n{'='*60}")
    print(f"Running: {phase_script}")
    print(f"{'='*60}\n")

    result = subprocess.run(cmd, check=False)

    if result.returncode != 0:
        print(f"\n[ERROR] {phase_script} failed with exit code {result.returncode}")
        return False

    print(f"\n[SUCCESS] {phase_script} completed")
    return True


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run complete ML vs RawHash evaluation pipeline (Phase 1 + Phase 2)",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )

    # Input files
    parser.add_argument(
        "--input-jsonl",
        type=Path,
        required=True,
        help="Path to groundtruth JSONL file"
    )
    parser.add_argument(
        "--pod5",
        type=Path,
        required=True,
        help="Path to POD5 file with full read signals"
    )
    parser.add_argument(
        "--reference",
        type=Path,
        default=Path("../test/data/d9_ecoli_r1041/ref.fa"),
        help="Path to reference FASTA for RawHash indexing"
    )
    parser.add_argument(
        "--pore-model",
        type=Path,
        default=Path("../extern/kmer_models/dna_r10.4.1_e8.2_400bps/9mer_levels_v1.txt"),
        help="Path to pore model file"
    )

    # Output paths
    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="Directory for all pipeline outputs (segments, predictions, etc.)"
    )
    parser.add_argument(
        "--model-output",
        type=Path,
        default=Path("best_model.pt"),
        help="Path to save trained model checkpoint"
    )
    parser.add_argument(
        "--metrics-output",
        type=Path,
        default=None,
        help="Optional path to save evaluation metrics JSON"
    )

    # Pipeline parameters
    parser.add_argument(
        "--q",
        type=int,
        default=4,
        help="Quantization bits (bucket_count = 2^q). E.g., q=4 -> 16 buckets"
    )
    parser.add_argument(
        "--window-length",
        type=int,
        default=256,
        help="Fixed-length signal window for ML model"
    )
    parser.add_argument(
        "--max-events",
        type=int,
        default=None,
        help="Maximum events to process (None = all)"
    )
    parser.add_argument(
        "--val-fraction",
        type=float,
        default=0.2,
        help="Validation set fraction"
    )
    parser.add_argument(
        "--train-fraction",
        type=float,
        default=0.6,
        help="Training set fraction"
    )
    parser.add_argument(
        "--split-seed",
        type=int,
        default=42,
        help="Random seed for train/val/test splits"
    )

    # Training hyperparameters
    parser.add_argument(
        "--epochs",
        type=int,
        default=20,
        help="Number of training epochs"
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=32,
        help="Training batch size"
    )
    parser.add_argument(
        "--learning-rate",
        type=float,
        default=3e-4,
        help="Learning rate"
    )
    parser.add_argument(
        "--d-model",
        type=int,
        default=128,
        help="Model hidden dimension"
    )
    parser.add_argument(
        "--num-layers",
        type=int,
        default=4,
        help="Number of Mamba layers"
    )

    # RawHash options
    parser.add_argument(
        "--rawhash-exe",
        type=Path,
        default=Path("../bin/rawhash2"),
        help="Path to RawHash executable"
    )
    parser.add_argument(
        "--threads",
        type=int,
        default=4,
        help="Number of threads for RawHash"
    )

    # Control flags
    parser.add_argument(
        "--skip-preprocessing",
        action="store_true",
        help="Skip preprocessing if outputs exist"
    )
    parser.add_argument(
        "--skip-training",
        action="store_true",
        help="Skip training if model exists"
    )
    parser.add_argument(
        "--skip-inference",
        action="store_true",
        help="Skip inference if predictions exist"
    )

    return parser.parse_args()


def main():
    args = parse_args()

    # Calculate bucket count from q
    bucket_count = 2 ** args.q

    print(f"\n{'='*60}")
    print("ML vs RawHash Evaluation Pipeline")
    print(f"{'='*60}")
    print(f"Configuration:")
    print(f"  q = {args.q} → {bucket_count} buckets")
    print(f"  Input JSONL: {args.input_jsonl}")
    print(f"  POD5: {args.pod5}")
    print(f"  Output directory: {args.output_dir}")
    print(f"  Model output: {args.model_output}")
    if args.metrics_output:
        print(f"  Metrics output: {args.metrics_output}")
    print(f"{'='*60}\n")

    # Validate inputs
    if not args.input_jsonl.exists():
        print(f"[ERROR] Input JSONL not found: {args.input_jsonl}")
        sys.exit(1)
    if not args.pod5.exists():
        print(f"[ERROR] POD5 file not found: {args.pod5}")
        sys.exit(1)
    if not args.pore_model.exists():
        print(f"[ERROR] Pore model not found: {args.pore_model}")
        sys.exit(1)

    # ========================================================================
    # PHASE 1: Preprocessing + Training
    # ========================================================================
    phase1_args = [
        "--input-jsonl", str(args.input_jsonl),
        "--pod5", str(args.pod5),
        "--pore-model", str(args.pore_model),
        "--output-dir", str(args.output_dir),
        "--model-output", str(args.model_output),
        "--q", str(args.q),
        "--window-length", str(args.window_length),
        "--val-fraction", str(args.val_fraction),
        "--train-fraction", str(args.train_fraction),
        "--split-seed", str(args.split_seed),
        "--epochs", str(args.epochs),
        "--batch-size", str(args.batch_size),
        "--learning-rate", str(args.learning_rate),
        "--d-model", str(args.d_model),
        "--num-layers", str(args.num_layers),
    ]

    if args.max_events is not None:
        phase1_args.extend(["--max-events", str(args.max_events)])
    if args.skip_preprocessing:
        phase1_args.append("--skip-preprocessing")
    if args.skip_training:
        phase1_args.append("--skip-training")

    if not run_phase("run_phase1.py", phase1_args):
        sys.exit(1)

    # ========================================================================
    # PHASE 2: Inference + Evaluation
    # ========================================================================
    segments_npz = args.output_dir / "segments.npz"
    segs_jsonl = args.output_dir / "segs.jsonl"
    rawhash_index = args.output_dir / f"rawhash_q{args.q}.ind"

    phase2_args = [
        "--segments-npz", str(segments_npz),
        "--model-checkpoint", str(args.model_output),
        "--remora-jsonl", str(segs_jsonl),
        "--signal-files", str(args.pod5),
        "--reference", str(args.reference),
        "--pore-model", str(args.pore_model),
        "--output-dir", str(args.output_dir),
        "--rawhash-exe", str(args.rawhash_exe),
        "--rawhash-target", str(rawhash_index),
        "--q", str(args.q),
        "--threads", str(args.threads),
        "--batch-size", str(args.batch_size),
    ]

    if args.metrics_output:
        phase2_args.extend(["--metrics-output", str(args.metrics_output)])
    if args.skip_inference:
        phase2_args.append("--skip-inference")

    if not run_phase("run_phase2.py", phase2_args):
        sys.exit(1)

    # ========================================================================
    # Complete
    # ========================================================================
    print(f"\n{'='*60}")
    print("Pipeline Complete!")
    print(f"{'='*60}")
    print(f"Outputs:")
    print(f"  Preprocessed data: {segments_npz}")
    print(f"  Trained model: {args.model_output}")
    print(f"  ML predictions: {args.output_dir / 'ml_predictions.npy'}")
    if args.metrics_output:
        print(f"  Metrics: {args.metrics_output}")
    print(f"{'='*60}\n")


if __name__ == "__main__":
    main()
