#!/usr/bin/env python
"""
Compare the start/end sample ranges from the preprocessing JSONL against the
quantization report emitted by RawHash (via --quant-report).

This sanity check ensures the external segmentation that feeds RawHash matches
the raw signal slices recorded in the preprocessing pipeline.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, Iterable, List, Tuple


def load_segments(path: Path) -> Dict[str, List[Tuple[int, int]]]:
    reads: Dict[str, List[Tuple[int, int]]] = {}
    with path.open() as fh:
        for line_num, line in enumerate(fh, start=1):
            if not line.strip():
                continue
            record = json.loads(line)
            read_id = record["read_id"]
            reads[read_id] = [
                (int(event["start_sample"]), int(event["end_sample"])) for event in record.get("events", [])
            ]
    return reads


def load_quant_report(path: Path) -> Dict[str, List[Tuple[int, int]]]:
    reads: Dict[str, List[Tuple[int, int]]] = {}
    with path.open() as fh:
        for line_num, line in enumerate(fh, start=1):
            if not line.strip():
                continue
            record = json.loads(line)
            read_id = record.get("read_id")
            if not read_id:
                raise ValueError(f"Missing read_id in quant report (line {line_num})")
            events = record.get("events", [])
            reads[read_id] = [
                (int(event["start_sample"]), int(event["end_sample"])) for event in events
            ]
    return reads


def compare_segments(
    source: Dict[str, List[Tuple[int, int]]],
    quantized: Dict[str, List[Tuple[int, int]]],
    max_examples: int = 10,
) -> None:
    only_source = sorted(set(source.keys()) - set(quantized.keys()))
    only_quant = sorted(set(quantized.keys()) - set(source.keys()))
    shared = sorted(set(source.keys()) & set(quantized.keys()))

    mismatches: List[str] = []
    total_shared = len(shared)
    exact_matches = 0

    for read_id in shared:
        src_events = source[read_id]
        quant_events = quantized[read_id]
        if len(src_events) != len(quant_events):
            mismatches.append(
                f"{read_id}: count mismatch (source={len(src_events)} vs rawhash={len(quant_events)})"
            )
            continue
        mismatch_positions = [
            idx
            for idx, (src_rng, quant_rng) in enumerate(zip(src_events, quant_events))
            if src_rng != quant_rng
        ]
        if not mismatch_positions:
            exact_matches += 1
        else:
            examples = ", ".join(
                f"{pos}:src{src_events[pos]}!=rh{quant_events[pos]}"
                for pos in mismatch_positions[:3]
            )
            mismatches.append(f"{read_id}: {len(mismatch_positions)} mismatching events ({examples}...)")

    print("Parity Summary")
    print(f"  Reads only in source JSONL     : {len(only_source)}")
    print(f"  Reads only in RawHash quant    : {len(only_quant)}")
    print(f"  Shared reads                   : {total_shared}")
    if total_shared:
        print(f"    Exact start/end matches      : {exact_matches} ({exact_matches/total_shared:.2%})")
        print(f"    Reads with any mismatches    : {total_shared - exact_matches}")
    if only_source:
        print("  Example reads only in source   :", ", ".join(only_source[:max_examples]))
    if only_quant:
        print("  Example reads only in quant    :", ", ".join(only_quant[:max_examples]))
    if mismatches:
        print("  Sample mismatching reads:")
        for msg in mismatches[:max_examples]:
            print("    -", msg)
    else:
        print("  No mismatching reads detected.")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compare segmentation JSONL vs RawHash quant report.")
    parser.add_argument("--segments-jsonl", type=Path, required=True, help="Path to preprocessing segs.jsonl.")
    parser.add_argument("--quant-jsonl", type=Path, required=True, help="Path to RawHash --quant-report JSONL.")
    parser.add_argument("--max-examples", type=int, default=10, help="Max mismatching read examples to print.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    source = load_segments(args.segments_jsonl)
    quantized = load_quant_report(args.quant_jsonl)
    compare_segments(source, quantized, max_examples=args.max_examples)


if __name__ == "__main__":
    main()
