#!/usr/bin/env python
"""
Phase 2: Inference + Evaluation

Runs steps 3-4:
3. Inference (model.pt -> predictions.npy)
4. Evaluation (predictions vs RawHash -> accuracy metrics)
"""

import argparse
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
        description="Phase 2: Inference + Evaluation",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )

    # Input files
    parser.add_argument(
        "--segments-npz",
        type=Path,
        required=True,
        help="Path to segments.npz from preprocessing"
    )
    parser.add_argument(
        "--model-checkpoint",
        type=Path,
        required=True,
        help="Path to trained model .pt file"
    )
    parser.add_argument(
        "--remora-jsonl",
        type=Path,
        required=True,
        help="Path to segs.jsonl (segmentation points for RawHash)"
    )
    parser.add_argument(
        "--signal-files",
        type=str,
        nargs="+",
        required=True,
        help="POD5/FAST5/SLOW5 signal files for RawHash"
    )
    parser.add_argument(
        "--reference",
        type=Path,
        default=Path("../test/data/d9_ecoli_r1041/ref.fa"),
        help="Path to reference FASTA (for index building if needed)"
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
        help="Directory for outputs (predictions.npy, optional metrics.json)"
    )
    parser.add_argument(
        "--metrics-output",
        type=Path,
        default=None,
        help="Optional path to save evaluation metrics JSON"
    )

    # RawHash parameters
    parser.add_argument(
        "--rawhash-exe",
        type=Path,
        default=Path("../bin/rawhash2"),
        help="Path to RawHash executable"
    )
    parser.add_argument(
        "--rawhash-target",
        type=str,
        default=None,
        help="RawHash index file (if None, uses output-dir/rawhash_qX.ind)"
    )
    parser.add_argument(
        "--q",
        type=int,
        default=4,
        help="Quantization bits (must match preprocessing)"
    )
    parser.add_argument(
        "--threads",
        type=int,
        default=4,
        help="Number of threads for RawHash"
    )

    # Inference parameters
    parser.add_argument(
        "--batch-size",
        type=int,
        default=32,
        help="Inference batch size"
    )

    # Control flags
    parser.add_argument(
        "--skip-inference",
        action="store_true",
        help="Skip inference if predictions exist"
    )

    return parser.parse_args()


def main():
    args = parse_args()

    # Create output directory
    args.output_dir.mkdir(parents=True, exist_ok=True)

    # Define output paths
    ml_predictions = args.output_dir / "ml_predictions.npy"
    rawhash_index = args.rawhash_target if args.rawhash_target else str(args.output_dir / f"rawhash_q{args.q}.ind")

    print(f"\n{'='*60}")
    print("Phase 2: Inference + Evaluation")
    print(f"{'='*60}")
    print(f"Configuration:")
    print(f"  Segments: {args.segments_npz}")
    print(f"  Model: {args.model_checkpoint}")
    print(f"  Output directory: {args.output_dir}")
    print(f"  RawHash index: {rawhash_index}")
    if args.metrics_output:
        print(f"  Metrics output: {args.metrics_output}")
    print(f"{'='*60}\n")

    # Validate inputs
    if not args.segments_npz.exists():
        print(f"[ERROR] Segments file not found: {args.segments_npz}")
        sys.exit(1)
    if not args.model_checkpoint.exists():
        print(f"[ERROR] Model checkpoint not found: {args.model_checkpoint}")
        sys.exit(1)
    if not args.remora_jsonl.exists():
        print(f"[ERROR] Remora JSONL not found: {args.remora_jsonl}")
        sys.exit(1)
    if not args.rawhash_exe.exists():
        print(f"[ERROR] RawHash executable not found: {args.rawhash_exe}")
        sys.exit(1)
    if not args.pore_model.exists():
        print(f"[ERROR] Pore model not found: {args.pore_model}")
        sys.exit(1)

    # ========================================================================
    # STEP 3: Inference
    # ========================================================================
    if args.skip_inference and ml_predictions.exists():
        print(f"[INFO] Skipping inference (predictions exist)")
    else:
        cmd = [
            sys.executable, "-m", "ssm_bucket.infer",
            "--dataset", str(args.segments_npz),
            "--checkpoint", str(args.model_checkpoint),
            "--output", str(ml_predictions),
            "--batch-size", str(args.batch_size),
        ]

        run_step("Inference", cmd)

    # ========================================================================
    # STEP 4: Evaluation
    # ========================================================================
    cmd = [
        sys.executable, "evaluate_segmentation_accuracy.py",
        "--segments-npz", str(args.segments_npz),
        "--ml-predictions", str(ml_predictions),
        "--remora-jsonl", str(args.remora_jsonl),
        "--rawhash-exe", str(args.rawhash_exe),
        "--rawhash-options", f"--r10 -p {args.pore_model} -q {args.q} -t {args.threads} -o /dev/null",
        "--rawhash-target", str(rawhash_index),
        "--signal-files",
    ]
    cmd.extend(args.signal_files)

    if args.metrics_output:
        cmd.extend(["--report-json", str(args.metrics_output)])

    run_step("Evaluation", cmd)

    print(f"\n{'='*60}")
    print("Phase 2 Complete!")
    print(f"{'='*60}")
    print(f"Outputs:")
    print(f"  ML predictions: {ml_predictions}")
    if args.metrics_output:
        print(f"  Metrics: {args.metrics_output}")
    print(f"{'='*60}\n")


if __name__ == "__main__":
    main()
