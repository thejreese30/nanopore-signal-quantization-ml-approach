# Segmentation Integration Plan (Groundtruth JSON Source)

## 1. Safeguard Existing Tooling
- Create a dated backup of the current JSONL exporter so we can restore it quickly when needed.  
  `cp pipeline/remora_extract_events.py pipeline/remora_extract_events.py.bak_$(date +%Y%m%d)`
- Note current command-line usage and downstream consumers that rely on per-event JSON so we can keep that interface available.

## 2. Normalize Groundtruth JSON Events
- Our canonical dataset is already flattened into JSON lines (`pipeline/groundtruth_small.jsonl`) with `read_id`, `kmer`, `rr_start`, `rr_end`, and raw `signal` samples, so we skip the Remora chunk readers entirely.
- Use `pipeline/ssm_bucket/preprocess_groundtruth.py` to convert the JSONL into `segments.npz`, metadata, optional per-read segmentation JSONL for RawHash, and deterministic dataset splits.
- Example command (smoke-test friendly via `--max-events`):
  ```
  python -m pipeline.ssm_bucket.preprocess_groundtruth \
    --input pipeline/groundtruth_small.jsonl \
    --output-dir work/groundtruth_segments_small \
    --bucket-count 1024 \
    --window-length 256 \
    --max-events 200000 \
    --jsonl-output work/groundtruth_segments_small/segs.jsonl
  ```
- This script mirrors `preprocess_segments.py` in hashing kmers, resampling each `signal` to a fixed window, normalizing, tracking bucket stats, and writing a per-read segmentation JSONL that RawHash can ingest with `--remora-segmentation`.

## 3. Integrate External Segments into RawHash
- Extend the RawHash CLI with a mode (e.g., `--external-segmentation path/to/read_segments.jsonl`) that bypasses `detect_events` in `src/revent.c` when JSONL is supplied.
- Within that mode:
  - Parse JSONL records lazily, mapping `read_id` to event arrays.
  - Convert each event into the structures currently produced by `detect_events`, preserving ordering and mean values so the downstream sketcher (`ri_sketch` in `src/rmap.cpp:270`) receives the same type of input.
  - Ensure fallback to the C detector when a read is missing in the JSONL or when the flag is absent, so existing workflows continue to function.
- Update documentation (`README.md`) with a short section describing how to generate the JSONL from Remora and pass it into RawHash.

## 4. Quantization Accuracy Evaluation
- **Segment parity check**: run the groundtruth JSONL exporter and native RawHash detection on the same reads; verify counts and `(event_start, event_end)` pairs match to ensure we are consuming the JSON-formatted segments correctly.
- **Quantization fidelity**: capture RawHash’s quantized values (from the stage just before sketching) and compare to the normalized `signal` windows / mean-PA statistics emitted in the groundtruth JSON.
  - Compute MAE, RMSE, and correlation across events.
  - Track the distribution of quantizer bins used in both modes.
- **Alignment regression**: align reads twice—once with RawHash’s built-in segmentation and once with the JSONL-fed segments—and confirm chain scores, seed counts, and final mappings are unchanged within tolerance.
- **Automation**: encapsulate the above checks in a Python script or pytest module that accepts two JSONL paths and RawHash output, producing a short report; add it to `test/` for repeatable validation.

## 5. Operational Notes
- Store the derived `segments.npz` and JSONL files under `work/` (e.g., `work/groundtruth_segments_small/`) or another user-specified directory to avoid polluting source control.
- Keep configuration (e.g., JSONL preview length, tolerance thresholds) in a dedicated section of the Python module so future tuning is straightforward.
- Document the workflow in this plan and update any internal SOPs once the feature is proven stable. Note that future data drops should follow the same groundtruth-JSON → `segments.npz` conversion flow, so we keep both the script and this document up to date.

Key Changes

  - Added full SSM/Mamba training stack under pipeline/ssm_bucket/, including bucket hashing (hash_utils.py:17-56), dataset/loader utilities (dataset.py:19-89), the state-
    space model (model.py:22-146), training loop (train.py:18-168), inference driver (infer.py:18-88), and preprocessing for both Remora arrays and flattened JSONL groundtruth (`preprocess_segments.py:27-197`, `preprocess_groundtruth.py:1-147`).
  - Introduced RawHash CLI support for external Remora segments and quantization export via new flags --remora-segmentation and --quant-report (src/main.cpp:428-519), backed
    by option storage (src/roptions.h:141-144, src/roptions.c:115-117) and a dedicated segment-aware detector (src/revent.c:222-299, src/revent.h:29-51).
  - Wired RawHash’s mapping pipeline to consume the external segment map, skip internal peak finding, and optionally dump quantized buckets per read (src/rmap.cpp:42-205, src/
    rmap.cpp:312-360, src/rmap.cpp:558-603, src/rmap.cpp:876-1014).
  - Added an evaluation harness that runs RawHash with the supplied segmentation, parses its quantization report, and contrasts accuracy against the SSM model predictions
    (pipeline/evaluate_segmentation_accuracy.py:1-195).

  Next Steps

  1. Install the required Python deps (numpy, torch, tqdm, etc.) before running the preprocessing/training scripts.
  2. Convert `pipeline/groundtruth_small.jsonl` (or a larger drop) with `python -m pipeline.ssm_bucket.preprocess_groundtruth ... --jsonl-output segs.jsonl`, train the model (`python -m pipeline.ssm_bucket.train ...`), and generate predictions (`python -m pipeline.ssm_bucket.infer ...`).
  3. Build RawHash, then call the evaluator once you have both the ML predictions and the per-read segmentation JSONL.

### Example Smoke-Test Pipeline (≈200 MB dataset)

```
# 1) Preprocess ~200k JSONL events into work/groundtruth_segments_small/
python -m pipeline.ssm_bucket.preprocess_groundtruth \
  --input pipeline/groundtruth_small.jsonl \
  --output-dir work/groundtruth_segments_small \
  --bucket-count 1024 \
  --window-length 256 \
  --max-events 200000 \
  --jsonl-output work/groundtruth_segments_small/segs.jsonl

# 2) Train the SSM/Mamba classifier for 5 epochs
python -m pipeline.ssm_bucket.train \
  --dataset work/groundtruth_segments_small/segments.npz \
  --output-dir work/groundtruth_segments_small/checkpoints \
  --epochs 5 \
  --batch-size 64 \
  --learning-rate 3e-4 \
  --device cuda  # or cpu

# 3) Run inference with the best checkpoint (adjust the filename if needed)
python -m pipeline.ssm_bucket.infer \
  --dataset work/groundtruth_segments_small/segments.npz \
  --checkpoint work/groundtruth_segments_small/checkpoints/checkpoint_epoch005.pt \
  --output work/groundtruth_segments_small/preds.jsonl \
  --batch-size 256 \
  --device cuda

# 4) Compare RawHash quantization against the ML predictions
python pipeline/evaluate_segmentation_accuracy.py \
  --segments-npz work/groundtruth_segments_small/segments.npz \
  --ml-predictions work/groundtruth_segments_small/preds.jsonl \
  --remora-jsonl work/groundtruth_segments_small/segs.jsonl \
  --rawhash-exe ./rawhash \
  --rawhash-options "<your usual flags>" \
  --rawhash-target reference.idx \
  --signal-files read.pod5
```
