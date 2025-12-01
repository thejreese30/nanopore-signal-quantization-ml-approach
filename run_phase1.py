#!/usr/bin/env python
"""
Phase 1: Preprocessing + Training

Runs steps 1-2:
1. Preprocessing (groundtruth + POD5 -> segments.npz)
2. Training (segments.npz -> model.pt)
"""

import argparse
import json
import subprocess
import sys
from pathlib import Path


def run_step(name: str, cmd: list[str], check: bool = True) -> bool:
    """Run a pipeline step with error handling."""
    print(f"\n{'='*60}")
    print(f"STEP: {name}")
    print(f"{'='*60}")
    print(f"Command: {' '.join(str(c) for c in cmd)}\n")

    result = subprocess.run(cmd, check=False)

    if result.returncode != 0:
        print(f"\n[ERROR] {name} failed with exit code {result.returncode}")
        if check:
            sys.exit(1)
        return False

    print(f"\n[SUCCESS] {name} completed")
    return True


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Phase 1: Preprocessing + Training",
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
        help="Directory for preprocessing outputs (segments.npz, segs.jsonl)"
    )
    parser.add_argument(
        "--model-output",
        type=Path,
        default=Path("best_model.pt"),
        help="Path to save trained model checkpoint"
    )

    # Pipeline parameters
    parser.add_argument(
        "--q",
        type=int,
        default=4,
        help="Quantization bits (bucket_count = 2^q)"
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

    return parser.parse_args()


def main():
    args = parse_args()

    # Calculate bucket count from q
    bucket_count = 2 ** args.q

    # Create output directory
    args.output_dir.mkdir(parents=True, exist_ok=True)

    # Define output paths
    segments_npz = args.output_dir / "segments.npz"
    segs_jsonl = args.output_dir / "segs.jsonl"

    print(f"\n{'='*60}")
    print("Phase 1: Preprocessing + Training")
    print(f"{'='*60}")
    print(f"Configuration:")
    print(f"  q = {args.q} → {bucket_count} buckets")
    print(f"  Input JSONL: {args.input_jsonl}")
    print(f"  POD5: {args.pod5}")
    print(f"  Output directory: {args.output_dir}")
    print(f"  Model output: {args.model_output}")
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
    # STEP 1: Preprocessing
    # ========================================================================
    if args.skip_preprocessing and segments_npz.exists():
        print(f"[INFO] Skipping preprocessing (outputs exist)")
    else:
        cmd = [
            sys.executable, "-m", "ssm_bucket.preprocess_groundtruth",
            "--input", str(args.input_jsonl),
            "--output-dir", str(args.output_dir),
            "--bucket-count", str(bucket_count),
            "--window-length", str(args.window_length),
            "--jsonl-output", str(segs_jsonl),
            "--pore-model", str(args.pore_model),
            "--pore-k", "9",
            "--pod5-path", str(args.pod5),
            "--val-fraction", str(args.val_fraction),
            "--train-fraction", str(args.train_fraction),
            "--split-seed", str(args.split_seed),
        ]
        if args.max_events is not None:
            cmd.extend(["--max-events", str(args.max_events)])

        run_step("Preprocessing", cmd)

    # ========================================================================
    # STEP 2: Training
    # ========================================================================
    if args.skip_training and args.model_output.exists():
        print(f"[INFO] Skipping training (model exists)")
    else:
        # Create temporary directory for training outputs
        temp_train_dir = args.output_dir / "training_artifacts"
        temp_train_dir.mkdir(exist_ok=True)

        cmd = [
            sys.executable, "-m", "ssm_bucket.train",
            "--dataset", str(segments_npz),
            "--output-dir", str(temp_train_dir),
            "--epochs", str(args.epochs),
            "--batch-size", str(args.batch_size),
            "--learning-rate", str(args.learning_rate),
            "--d-model", str(args.d_model),
            "--num-layers", str(args.num_layers),
        ]

        run_step("Training", cmd)

        # Read training summary to find checkpoint with lowest validation loss
        summary_path = temp_train_dir / "training_summary.json"
        if not summary_path.exists():
            print(f"[ERROR] Training summary not found at {summary_path}")
            sys.exit(1)

        with open(summary_path) as f:
            summary = json.load(f)
            history = summary.get("history", {})

        val_losses = history.get("val_loss", [])
        if not val_losses:
            print(f"[ERROR] No validation loss history found in summary")
            sys.exit(1)

        # Find epoch with lowest validation loss (epochs are 1-indexed)
        best_epoch = val_losses.index(min(val_losses)) + 1
        min_val_loss = val_losses[best_epoch - 1]

        # Construct checkpoint path
        best_checkpoint_path = temp_train_dir / f"checkpoint_epoch{best_epoch:03d}.pt"
        if not best_checkpoint_path.exists():
            print(f"[ERROR] Best checkpoint not found: {best_checkpoint_path}")
            sys.exit(1)

        # Copy best checkpoint to specified location
        import shutil
        shutil.copy(best_checkpoint_path, args.model_output)
        print(f"[INFO] Best model (epoch={best_epoch}, val_loss={min_val_loss:.4f}) saved to: {args.model_output}")

    print(f"\n{'='*60}")
    print("Phase 1 Complete!")
    print(f"{'='*60}")
    print(f"Outputs:")
    print(f"  Preprocessed data: {segments_npz}")
    print(f"  Segmentation JSONL: {segs_jsonl}")
    print(f"  Trained model: {args.model_output}")
    print(f"{'='*60}\n")


if __name__ == "__main__":
    main()
