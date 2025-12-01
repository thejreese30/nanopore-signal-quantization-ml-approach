#!/usr/bin/env python
"""
Run RawHash indexing and mapping with external segmentation.

This script wraps the RawHash2 commands for easier integration with
the ML evaluation pipeline.
"""

import argparse
import subprocess
import sys
from pathlib import Path


def run_command(cmd: list[str], description: str) -> bool:
    """
    Run a shell command and handle output.

    Args:
        cmd: Command as list of strings
        description: Human-readable description of the command

    Returns:
        True if successful, False otherwise
    """
    print(f"[INFO] {description}")
    print(f"[CMD] {' '.join(cmd)}")

    try:
        result = subprocess.run(
            cmd,
            check=True,
            text=True,
            capture_output=False
        )
        print(f"[SUCCESS] {description} completed")
        return True
    except subprocess.CalledProcessError as e:
        print(f"[ERROR] {description} failed with exit code {e.returncode}", file=sys.stderr)
        return False
    except FileNotFoundError as e:
        print(f"[ERROR] Command not found: {cmd[0]}", file=sys.stderr)
        return False


def main():
    parser = argparse.ArgumentParser(
        description="Run RawHash2 indexing and mapping with external segmentation",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )

    parser.add_argument(
        "--pore-model",
        type=Path,
        default=Path("../extern/kmer_models/dna_r10.4.1_e8.2_400bps/9mer_levels_v1.txt"),
        help="Path to pore model file"
    )
    parser.add_argument(
        "--ref",
        type=Path,
        default=Path("../test/data/d9_ecoli_r1041/ref.fa"),
        help="Path to reference FASTA"
    )
    parser.add_argument(
        "--pod5",
        type=Path,
        default=Path("read.pod5"),
        help="Path to POD5 file or directory"
    )
    parser.add_argument(
        "--segs",
        type=Path,
        default=Path("data_rawhash_labels/segs.jsonl"),
        help="Path to external segmentation JSONL"
    )
    parser.add_argument(
        "--index",
        type=Path,
        default=Path("d9_rawhash.ind"),
        help="Path to output RawHash index"
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("d9_rawhash.paf"),
        help="Path to output PAF file"
    )
    parser.add_argument(
        "--quant",
        type=Path,
        default=Path("data_rawhash_labels/rawhash_quant.jsonl"),
        help="Path to quantization output JSONL"
    )
    parser.add_argument(
        "--threads",
        type=int,
        default=16,
        help="Number of threads"
    )
    parser.add_argument(
        "--preset",
        type=str,
        default="sensitive",
        choices=["viral", "sensitive", "fast", "faster"],
        help="RawHash2 preset"
    )
    parser.add_argument(
        "--skip-index",
        action="store_true",
        help="Skip indexing step (use existing index)"
    )
    parser.add_argument(
        "--rawhash2-bin",
        type=Path,
        default=Path("../bin/rawhash2"),
        help="Path to rawhash2 executable"
    )
    parser.add_argument(
        "--pore-k",
        type=int,
        default=9,
        help="k-mer size for pore model (9 for R10.4.1, 6 for R9.4)"
    )
    parser.add_argument(
        "--r10",
        action="store_true",
        default=True,
        help="Use R10.4.1 parameters (sets k=9 and segmentation params)"
    )
    parser.add_argument(
        "--no-r10",
        action="store_true",
        default=False,
        help="Disable R10 mode (use R9.4 defaults)"
    )

    args = parser.parse_args()

    # Validate rawhash2 executable
    if not args.rawhash2_bin.exists():
        print(f"[ERROR] rawhash2 executable not found: {args.rawhash2_bin}", file=sys.stderr)
        print(f"[HINT] Build rawhash2 first or specify path with --rawhash2-bin", file=sys.stderr)
        sys.exit(1)

    # Validate required input files
    if not args.pore_model.exists():
        print(f"[ERROR] Pore model not found: {args.pore_model}", file=sys.stderr)
        sys.exit(1)

    if not args.ref.exists():
        print(f"[ERROR] Reference FASTA not found: {args.ref}", file=sys.stderr)
        sys.exit(1)

    if not args.pod5.exists():
        print(f"[ERROR] POD5 directory not found: {args.pod5}", file=sys.stderr)
        sys.exit(1)

    if not args.segs.exists():
        print(f"[ERROR] Segmentation file not found: {args.segs}", file=sys.stderr)
        print(f"[HINT] Run preprocess_groundtruth.py first with --jsonl-output", file=sys.stderr)
        sys.exit(1)

    # Create output directories
    args.quant.parent.mkdir(parents=True, exist_ok=True)
    if args.output.parent != Path('.'):
        args.output.parent.mkdir(parents=True, exist_ok=True)

    print("=" * 60)
    print("RawHash2 Evaluation Pipeline")
    print("=" * 60)
    print(f"Pore model:    {args.pore_model}")
    print(f"Reference:     {args.ref}")
    print(f"POD5 files:    {args.pod5}")
    print(f"Segmentation:  {args.segs}")
    print(f"Index:         {args.index}")
    print(f"Output PAF:    {args.output}")
    print(f"Quantization:  {args.quant}")
    print(f"Threads:       {args.threads}")
    print(f"Preset:        {args.preset}")
    print("=" * 60)

    success = True

    # Step 1: Build index (unless skipped)
    if not args.skip_index:
        index_cmd = [
            str(args.rawhash2_bin),
            "-x", args.preset,
            "-t", str(args.threads),
            "-p", str(args.pore_model),
        ]

        # Add R10 flag or manual k specification
        if args.r10 and not args.no_r10:
            index_cmd.append("--r10")
        else:
            index_cmd.extend(["-k", str(args.pore_k)])

        index_cmd.extend([
            "-d", str(args.index),
            str(args.ref)
        ])

        success = run_command(index_cmd, "Building RawHash2 index")
        if not success:
            sys.exit(1)
    else:
        print(f"[INFO] Skipping indexing step, using existing index: {args.index}")
        if not args.index.exists():
            print(f"[ERROR] Index not found: {args.index}", file=sys.stderr)
            sys.exit(1)

    # Step 2: Map with external segmentation
    map_cmd = [
        str(args.rawhash2_bin),
        "-x", args.preset,
        "-t", str(args.threads),
    ]

    # Add R10 flag for mapping as well
    if args.r10 and not args.no_r10:
        map_cmd.append("--r10")

    map_cmd.extend([
        "-o", str(args.output),
        "--remora-segmentation", str(args.segs),
        "--quant-report", str(args.quant),
        str(args.index),
        str(args.pod5)
    ])

    success = run_command(map_cmd, "Mapping with external segmentation")

    if success:
        print("=" * 60)
        print("[SUCCESS] RawHash2 evaluation completed")
        print(f"[OUTPUT] PAF file:       {args.output}")
        print(f"[OUTPUT] Quantization:   {args.quant}")
        print("=" * 60)
    else:
        print("=" * 60)
        print("[ERROR] RawHash2 evaluation failed", file=sys.stderr)
        print("=" * 60)
        sys.exit(1)


if __name__ == "__main__":
    main()
