#!/bin/bash
# Usage:
#   ./bam_to_groundtruth.sh TAGGED_BAM OUTPUT_JSONL

set -euo pipefail

if [ "$#" -ne 2 ]; then
  echo "Usage: $0 TAGGED_BAM OUTPUT_JSONL" >&2
  exit 1
fi

TAGGED_BAM="$1"
OUT_JSONL="$2"

# Activate your conda env (adjust paths/names if needed)
if [ -f "$HOME/conda/miniforge3/etc/profile.d/conda.sh" ]; then
  # shellcheck disable=SC1090
  source "$HOME/conda/miniforge3/etc/profile.d/conda.sh"
fi
conda activate campolina

# Intermediate JSONL of per-read mv/RR/seq
TMP_READS_JSONL=$(mktemp "${OUT_JSONL}.reads.XXXXXX")

echo "[bam_to_groundtruth] Converting BAM -> reads JSONL: $TMP_READS_JSONL" >&2
python bam_to_jsonl.py "$TAGGED_BAM" > "$TMP_READS_JSONL"

echo "[bam_to_groundtruth] Converting reads JSONL -> ground truth: $OUT_JSONL" >&2
python reads_to_event_dataset.py "$TMP_READS_JSONL" > "$OUT_JSONL"

rm -f "$TMP_READS_JSONL"
echo "[bam_to_groundtruth] Done." >&2
