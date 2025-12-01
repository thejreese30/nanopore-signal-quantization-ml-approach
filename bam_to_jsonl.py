#!/usr/bin/env python
"""
bam_to_jsonl.py

Convert a Dorado BAM into a per-read JSONL file with:
  - read_id
  - seq          (read sequence)
  - mv           (move array from mv:B:c)
  - RR           (raw indices from RR:B:S)
  - RG           (read group)
  - fn           (POD5 filename, if present)

Usage:
  python bam_to_jsonl.py input.bam > reads.jsonl
"""

import sys
import json

import pysam #need to be in campolina environment when running this


def to_list(x):
    """
    Ensure x is JSON-serializable list.
    pysam can return array('I'), tuples, etc.
    """
    if x is None:
        return None
    if isinstance(x, (list, tuple)):
        return list(x)
    try:
        # e.g. array('I', ...)
        return list(x)
    except TypeError:
        return [x]


def main():
    if len(sys.argv) != 2:
        sys.stderr.write(f"Usage: {sys.argv[0]} input.bam\n")
        sys.exit(1)

    bam_path = sys.argv[1]
    bam = pysam.AlignmentFile(bam_path, "rb")

    for aln in bam:
        # Skip unmapped reads
        if aln.is_unmapped:
            continue

        # Basic fields
        read_id = aln.query_name # qname = read_id
        seq = aln.query_sequence

        if seq is None:
            continue

        # Required tags for this workflow
        if not aln.has_tag("mv") or not aln.has_tag("RR"):
            continue

        mv = to_list(aln.get_tag("mv"))   # B:c, gets array of moves, each index is number of bases moved at that event
        RR = to_list(aln.get_tag("RR"))   # B:S, get array of raw signal indices for each event 

        # Optional tags
        RG = aln.get_tag("RG") if aln.has_tag("RG") else None
        fn = aln.get_tag("fn") if aln.has_tag("fn") else None

        obj = {
            "read_id": read_id,
            "seq": seq,
            "mv": mv,
            "RR": RR,
            "RG": RG,
            "fn": fn,
        } 

        print(json.dumps(obj))

    bam.close()


if __name__ == "__main__":
    main()
