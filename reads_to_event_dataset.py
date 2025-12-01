#!/usr/bin/env python
"""
reads_to_event_dataset.py

Build per-event training examples from per-read JSONL + POD5.

For each read:
  - interpret mv and RR as Dorado move table & raw indices
  - walk events in order
  - for each event, label it with a k-mer centered on the current base index
  - optionally attach raw signal segment from the POD5 file

Output: JSONL, one event per line.

Usage (no signal, just structure + labels):
  python reads_to_event_dataset.py \
      --kmer-size 9 \
      test2_reads.jsonl > test2_events.jsonl

Usage (with signal; requires fn in JSON and pod5 installed):
  python reads_to_event_dataset.py \
      --kmer-size 9 \
      --pod5-root /fs/nexus-scratch/jreese30/gnn/d9_pod5 \
      test2_reads.jsonl > test2_events_with_signal.jsonl
"""

import sys
import os
import json
import math
import argparse

# Try to import pod5 (optional)
try:
    import pod5 as p5
except ImportError:
    p5 = None


def compute_mean_std(signal_segment):
    """Return (mean, std, length) for a 1D iterable of numbers."""
    n = len(signal_segment)
    if n == 0:
        return None, None, 0
    s = 0.0
    for v in signal_segment:
        s += float(v)
    mean = s / n
    var = 0.0
    for v in signal_segment:
        dv = float(v) - mean
        var += dv * dv
    var /= n
    std = math.sqrt(var)
    return mean, std, n


def open_pod5_reader(pod5_path, cache):
    """
    Get a pod5.Reader for pod5_path, caching in dict 'cache'.
    Returns None if pod5 is not available.
    """
    if p5 is None:
        return None
    if pod5_path in cache:
        return cache[pod5_path]
    if not os.path.exists(pod5_path):
        return None
    reader = p5.Reader(pod5_path)
    cache[pod5_path] = reader
    return reader


def get_pod5_signal(reader, read_id):
    """
    Given a pod5.Reader and read_id, return the raw signal array or None.
    """
    if reader is None:
        return None
    try:
        # Reads returns an iterator; selection by read_id
        it = reader.reads(selection=[read_id])
        pod5_read = next(it, None)
        if pod5_read is None:
            return None
        return pod5_read.signal
    except Exception:
        return None


def process_read(rec, k, pod5_root, pod5_readers_cache):
    """
    Yield per-event training examples for a single read record.
    rec: dict with keys read_id, seq, mv, RR, RG, fn (fn optional).
    k: k-mer size (odd).
    pod5_root: base dir for POD5 files or None.
    pod5_readers_cache: dict path->Reader
    """
    read_id = rec["read_id"]
    seq = rec["seq"]
    mv = rec["mv"]
    RR = rec["RR"]
    RG = rec.get("RG")
    fn = rec.get("fn")

    if not isinstance(seq, str):
        return
    if not isinstance(mv, list) or not isinstance(RR, list):
        return
    if len(mv) == 0 or len(RR) == 0:
        return

    # Effective length in case lengths doesn't match perfectly
    n_events = min(len(mv), len(RR))
    if n_events == 0:
        return

    # attach signal
    signal = None
    if pod5_root is not None and fn is not None:
        pod5_path = os.path.join(pod5_root, fn)
        reader = open_pod5_reader(pod5_path, pod5_readers_cache)
        signal = get_pod5_signal(reader, read_id)

    half_k = k // 2
    base_idx = 0
    seq_len = len(seq)

    for e in range(n_events):
        move = mv[e]
        if move is None:
            move = 0
        # Ensure integer
        try:
            move = int(move)
        except Exception:
            move = 0

        # Label event e with current base_idx
        if 0 <= base_idx < seq_len:
            # Only emit if we have full k-mer around this base
            if (base_idx - half_k >= 0) and (base_idx + half_k < seq_len):
                kmer = seq[base_idx - half_k : base_idx + half_k + 1]
                center_base = seq[base_idx]

                rr_start = int(RR[e])
                if e + 1 < len(RR):
                    rr_end = int(RR[e + 1])
                else:
                    # If no next RR fall back to last point or signal length
                    if signal is not None:
                        rr_end = len(signal)
                    else:
                        rr_end = rr_start

                sig_segment = None
                sig_mean = None
                sig_std = None
                sig_len = 0

                if signal is not None:
                    # Clip to valid range
                    start = max(0, min(rr_start, len(signal)))
                    end = max(0, min(rr_end, len(signal)))
                    if end < start:
                        start, end = end, start
                    sig_segment = signal[start:end]
                    sig_mean, sig_std, sig_len = compute_mean_std(sig_segment)

                    # Convert segment to plain Python list of ints for JSON
                    sig_segment = [int(x) for x in sig_segment]

                out = {
                    "read_id": read_id,
                    "fn": fn,
                    "RG": RG,
                    "event_idx": e,
                    "base_idx": base_idx,
                    "kmer": kmer,
                    "center_base": center_base,
                    "rr_start": rr_start,
                    "rr_end": rr_end,
                    "signal": sig_segment,
                    "signal_mean": sig_mean,
                    "signal_std": sig_std,
                    "signal_len": sig_len,
                }

                yield out

        # Update base_idx for the *next* event based on moves
        base_idx += move
        if base_idx >= seq_len:
            # No more bases to label; stop early
            break


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("reads_jsonl", help="Input JSONL from bam_to_jsonl.py")
    ap.add_argument("--kmer-size", type=int, default=9,
                    help="Odd k-mer size (default: 9)")
    ap.add_argument("--pod5-root", default=None,
                    help="Directory containing POD5 files (optional)")
    args = ap.parse_args()

    if args.kmer_size % 2 == 0:
        sys.stderr.write("kmer-size must be odd (e.g. 9)\n")
        sys.exit(1)

    if args.pod5_root is not None and p5 is None:
        sys.stderr.write(
            "pod5 Python package not available, but --pod5-root was given.\n"
            "Install pod5 or omit --pod5-root.\n"
        )
        sys.exit(1)

    pod5_readers_cache = {}

    with open(args.reads_jsonl, "r") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            for ex in process_read(
                rec,
                k=args.kmer_size,
                pod5_root=args.pod5_root,
                pod5_readers_cache=pod5_readers_cache,
            ):
                print(json.dumps(ex))


if __name__ == "__main__":
    main()
