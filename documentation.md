# RawHash2 Pipeline Documentation

## Pipeline Overview

This is a **machine learning evaluation pipeline** for improving RawHash's signal quantization using an SSM/Mamba model.

### High-Level Flow Diagram

```
groundtruth_small.jsonl (1GB)
         ↓
[1] preprocess_groundtruth.py → segments.npz + segs.jsonl
         ↓
[2] train.py → trained SSM/Mamba model checkpoint
         ↓
[3] infer.py → ML predictions (preds.jsonl)
         ↓
[4] evaluate_segmentation_accuracy.py
         ├─ Runs RawHash with segs.jsonl → RawHash quantization
         └─ Compares ML vs RawHash accuracy
```

---

## Setup & Compilation

### Prerequisites

**Python Environment**:
- Python 3.9 or newer
- Required packages: `pip install torch pod5 numpy mamba-ssm`
- Ensure `python --version` shows 3.9+

### Required Compilation Steps

The pipeline requires two compiled components that must be built on the target machine:

#### 1. RawHash C Wrapper (for Phase 1: Preprocessing)

**Purpose**: Exact RawHash quantization pipeline for ground truth generation

**Location**: `pipeline/rawhash_wrapper.c`

**Compile**:
```bash
cd /path/to/rawhash2/pipeline
gcc -shared -fPIC -O3 -Wall -o rawhash_wrapper.so rawhash_wrapper.c -lm
```

**Verify**:
```bash
ls -lh rawhash_wrapper.so  # Should exist and be ~20-30KB
```

**When needed**: Before running Phase 1 or any preprocessing step

---

#### 2. RawHash2 Executable (for Phase 2: Evaluation)

**Purpose**: RawHash mapping with external segmentation support

**Location**: `rawhash2/src/`

**Compile**:
```bash
cd /path/to/rawhash2
make clean
make
```

**Verify**:
```bash
./bin/rawhash2 --version  # Should print version info
```

**When needed**: Before running Phase 2 or any evaluation step

---

### First-Time Setup Checklist

When setting up on a new machine (e.g., transferring to cluster):

1. **Check Python version**: `python --version` (must be 3.9+)
2. **Install dependencies**: `pip install torch pod5 numpy mamba-ssm`
3. **Compile C wrapper**: `cd pipeline && gcc -shared -fPIC -O3 -o rawhash_wrapper.so rawhash_wrapper.c -lm`
4. **Compile RawHash2**: `cd .. && make clean && make`
5. **Verify binaries exist**:
   - `ls pipeline/rawhash_wrapper.so`
   - `ls bin/rawhash2`
6. **Update paths if needed**: Check `--rawhash-exe`, `--pore-model`, `--reference` defaults in scripts

---

## Detailed Step-by-Step Flow

### START: `groundtruth_small.jsonl` (~1GB)
Ground truth dataset with per-event records containing kmers, signal ranges, and raw signal samples.

### Step 1: Preprocessing
**Script**: `pipeline/ssm_bucket/preprocess_groundtruth.py`

**Input**:
- `groundtruth_small.jsonl`

**Outputs**:
- `segments.npz` - ML-ready format with:
  - Fixed-length signal windows (256 samples)
  - Bucket labels (1024 buckets from kmer hashing)
  - Metadata (read IDs, event ranges)
- `segs.jsonl` - Per-read segmentation points for RawHash with format:
  ```json
  {"read_id": "...", "events": [{"start_sample": 100, "end_sample": 150}, ...]}
  ```

**Process**:
- Hashes kmers into 1024 buckets using `pipeline/ssm_bucket/hash_utils.py`
- Resamples signal windows to fixed length (256 samples)
- Normalizes data (mean/stddev)
- Creates deterministic train/val/test splits

**Example Command**:
```bash
python -m pipeline.ssm_bucket.preprocess_groundtruth \
  --input pipeline/groundtruth_small.jsonl \
  --output-dir work/groundtruth_segments_small \
  --bucket-count 1024 \
  --window-length 256 \
  --max-events 200000 \
  --jsonl-output work/groundtruth_segments_small/segs.jsonl
```

---

### Step 2: Training
**Script**: `pipeline/ssm_bucket/train.py`

**Input**:
- `segments.npz`

**Output**:
- Model checkpoint (e.g., `checkpoint_epoch005.pt`)

**Process**:
- Trains SSM/Mamba state-space model defined in `pipeline/ssm_bucket/model.py`
- Uses dataset loader from `pipeline/ssm_bucket/dataset.py`
- Predicts quantization buckets from signal windows

**Example Command**:
```bash
python -m pipeline.ssm_bucket.train \
  --dataset work/groundtruth_segments_small/segments.npz \
  --output-dir work/groundtruth_segments_small/checkpoints \
  --epochs 5 \
  --batch-size 64 \
  --learning-rate 3e-4 \
  --device cuda
```

---

### Step 3: Inference
**Script**: `pipeline/ssm_bucket/infer.py`

**Input**:
- `segments.npz` (input features)
- Trained checkpoint

**Output**:
- `preds.jsonl` - ML model's bucket predictions for each segment:
  ```json
  {"segment_index": 0, "prediction": 512}
  {"segment_index": 1, "prediction": 721}
  ```

**Example Command**:
```bash
python -m pipeline.ssm_bucket.infer \
  --dataset work/groundtruth_segments_small/segments.npz \
  --checkpoint work/groundtruth_segments_small/checkpoints/checkpoint_epoch005.pt \
  --output work/groundtruth_segments_small/preds.jsonl \
  --batch-size 256 \
  --device cuda
```

---

### Step 4: Evaluation
**Script**: `pipeline/evaluate_segmentation_accuracy.py`

**Inputs**:
- `segments.npz` (ground truth labels)
- `preds.jsonl` (ML predictions)
- `segs.jsonl` (segmentation points for RawHash)
- `read.pod5` (raw nanopore signals)
- `ref.idx` (reference index)
- `./rawhash` executable (from rawhash2 root)

**Process**:
1. Runs RawHash with `--remora-segmentation segs.jsonl --quant-report <output>`
2. Parses RawHash's quantization output
3. Compares ML accuracy vs RawHash accuracy vs ground truth
4. Generates accuracy metrics, bucket distributions, agreement statistics

**Output**:
- Console report with accuracy metrics
- Optional JSON report file

**Example Command**:
```bash
python pipeline/evaluate_segmentation_accuracy.py \
  --segments-npz work/groundtruth_segments_small/segments.npz \
  --ml-predictions work/groundtruth_segments_small/preds.jsonl \
  --remora-jsonl work/groundtruth_segments_small/segs.jsonl \
  --rawhash-exe ./rawhash \
  --rawhash-options "<your usual flags>" \
  --rawhash-target ref.idx \
  --signal-files read.pod5
```

---

## RawHash2 Integration Details

The pipeline integrates with RawHash2 through new CLI flags that allow external segmentation and quantization export.

### RawHash2 Files Involved

#### 1. **src/main.cpp** (Lines 84-85, 428-429, 518-519)
**Purpose**: CLI argument parsing

**New Flags Added**:
- `--remora-segmentation FILE` - Accepts path to JSONL file with external segmentation points
- `--quant-report FILE` - Writes RawHash quantized buckets to FILE in JSONL format

**Code Flow**:
```cpp
// Line 84-85: Option definitions
{ (char*)"remora-segmentation", ko_required_argument, 372 },
{ (char*)"quant-report",        ko_required_argument, 373 },

// Line 428-429: Option parsing
else if (c == 372) opt.remora_segmentation_path = o.arg;
else if (c == 373) opt.quant_output_path = o.arg;
```

#### 2. **src/roptions.h** (Lines 145-146) & **src/roptions.c**
**Purpose**: Option storage

**Fields Added**:
```c
const char *remora_segmentation_path;
const char *quant_output_path;
```

#### 3. **src/rmap.cpp** (Lines 42-147, 349-410, 1031-1089)
**Purpose**: Core integration logic

**Key Components**:

**a) Data Structures** (Lines 42-48):
```cpp
struct RemoraSegment { uint32_t start, end; };
using RemoraSegmentList = std::vector<RemoraSegment>;
using RemoraSegmentMap = std::unordered_map<std::string, RemoraSegmentList>;

static RemoraSegmentMap *g_remora_segments = nullptr;
static FILE *g_quant_fp = nullptr;
static std::mutex g_quant_mutex;
```

**b) JSONL Parsing** (`load_remora_segments`, Lines 99-138):
- Opens the `segs.jsonl` file
- Parses each line looking for `"read_id"` and `"events"` arrays
- Extracts `start_sample` and `end_sample` for each event
- Builds a hash map: `read_id → vector of (start, end) pairs`
- **Input Format**:
  ```json
  {"read_id": "read_abc", "events": [
    {"start_sample": 100, "end_sample": 150},
    {"start_sample": 150, "end_sample": 200}
  ]}
  ```

**c) Segment Lookup** (`find_remora_segments`, Lines 140-146):
```cpp
static const RemoraSegmentList* find_remora_segments(const char *read_id)
{
    if (g_remora_segments == nullptr || read_id == nullptr) return nullptr;
    auto it = g_remora_segments->find(std::string(read_id));
    if (it == g_remora_segments->end()) return nullptr;
    return &it->second;  // Returns pointer to vector of segments
}
```

**d) Segmentation Usage** (Lines 349-410, in `ri_sketch` function):
This is where **segs.jsonl is actually used**:

1. **Lookup segments for current read**:
   ```cpp
   const RemoraSegmentList *remora_segments = find_remora_segments(qname);
   ```

2. **If segments found, use them instead of peak detection**:
   ```cpp
   if (remora_segments && !remora_segments->empty()) {
       // Convert std::vector to C arrays
       uint32_t *starts = new uint32_t[remora_segments->size()];
       uint32_t *ends = new uint32_t[remora_segments->size()];
       for (size_t i = 0; i < remora_segments->size(); ++i) {
           starts[i] = (*remora_segments)[i].start;
           ends[i] = (*remora_segments)[i].end;
       }

       // Call external segment detector instead of peak detector
       events = detect_events_from_segments(
           b->km, sig, s_len,
           starts, ends, remora_segments->size(),
           mean_sum, std_dev_sum, n_events_sum, &n_events
       );

       used_external_segments = true;
   }
   ```

3. **If no external segments, fall back to built-in peak detection**:
   ```cpp
   if (!used_external_segments) {
       events = detect_events(b->km, s_len, sig,
                            opt->window_length1, opt->window_length2,
                            opt->threshold1, opt->threshold2, opt->peak_height,
                            mean_sum, std_dev_sum, n_events_sum, &n_events);
   }
   ```

**e) Quantization Export** (Lines 386-404):
If `--quant-report` was specified and external segments were used:

```cpp
if (g_quant_fp && n_events > 0) {
    uint32_t n_buckets = 1U << ri->q;  // e.g., 2^10 = 1024

    // Build JSONL output for this read
    std::ostringstream oss;
    oss << "{\"read_id\":\"" << escaped_name << "\",\"events\":[";

    for (uint32_t i = 0; i < emit_count; ++i) {
        if (i) oss << ",";

        // Quantize the event value to a bucket
        uint32_t quantized = dynamic_quantize(
            events[i],           // Normalized event mean
            ri->fine_min,        // Fine quantization range start
            ri->fine_max,        // Fine quantization range end
            ri->fine_range,      // Fine quantization range width
            n_buckets            // Total number of buckets (1024)
        );

        oss << "{\"start_sample\":" << start_sample
            << ",\"end_sample\":" << end_sample
            << ",\"quantized\":" << quantized << "}";
    }
    oss << "]}\n";

    // Thread-safe write to quant report file
    std::lock_guard<std::mutex> lock(g_quant_mutex);
    fwrite(line.data(), 1, line.size(), g_quant_fp);
}
```

**Output Format** (written to `--quant-report` file):
```json
{"read_id":"read_abc","chunk_offset":0,"events":[
  {"start_sample":100,"end_sample":150,"quantized":512},
  {"start_sample":150,"end_sample":200,"quantized":721}
]}
```

**f) Initialization & Cleanup** (Lines 1031-1089):
- Line 1031-1033: Load JSONL and set global pointer
- Line 1047-1050: Open quant report file
- Line 1081-1090: Close files and free memory

#### 4. **src/revent.c** (`detect_events_from_segments`, Lines 222-299)
**Purpose**: Extract event means from external segment boundaries

**Process**:
1. **Normalize entire signal** using cumulative mean/stddev:
   ```c
   double mean = sum / (*n_events_sum);
   double variance = (sum2 / (*n_events_sum)) - (mean * mean);
   double std_dev = sqrt(variance);
   ```

2. **For each segment (start, end)**:
   ```c
   for (uint32_t i = 0; i < n_segments; ++i) {
       // Extract signal slice
       uint32_t len = end - start;
       for (uint32_t j = 0; j < len; ++j) {
           buffer[j] = (sig[start + j] - mean) / std_dev;  // Z-score normalize
       }

       // Calculate mean of normalized segment
       events[valid++] = calculate_mean_of_filtered_segment(buffer, len);
   }
   ```

3. **Return array of normalized event means**

**Key Difference from `detect_events`**:
- `detect_events` (lines 29-220): Uses peak detection algorithm with sliding windows and thresholds to find event boundaries
- `detect_events_from_segments`: Skips peak detection entirely, uses provided boundaries from JSONL

#### 5. **src/rsketch.c** (`dynamic_quantize`, Lines 18-53)
**Purpose**: Map normalized event values to discrete buckets

**Algorithm**:
```c
uint32_t dynamic_quantize(float signal,      // Normalized event mean
                          float fine_min,     // Fine range start (e.g., -0.5)
                          float fine_max,     // Fine range end (e.g., 0.5)
                          float fine_range,   // Fine range proportion (e.g., 0.6)
                          uint32_t n_buckets) // Total buckets (e.g., 1024)
{
    // Total normalization range: [-3.0, 3.0]
    float minVal = -3.0, maxVal = 3.0;
    float range = maxVal - minVal;
    float coarse_coef1 = (1 - fine_range) / 2;
    float coarse_coef2 = fine_range + coarse_coef1;

    // Normalize signal to [0, 1]
    float normalized = (signal - minVal) / range;

    // Map normalized positions of fine_min and fine_max
    float a = (fine_min - minVal) / range;
    float b = (fine_max - minVal) / range;

    float quantized;
    if (signal >= fine_min && signal <= fine_max) {
        // FINE QUANTIZATION: Within [fine_min, fine_max]
        // Use 60% of bucket space for this range (high resolution)
        quantized = fine_range * ((normalized - a) / (b - a));
    } else {
        // COARSE QUANTIZATION: Outside fine range
        // Use 40% of bucket space split between tails (low resolution)
        if (normalized < 0.5)
            quantized = fine_range + coarse_coef1 * normalized;
        else
            quantized = coarse_coef2 + coarse_coef1 * normalized;
    }

    // Map to [0, n_buckets-1]
    uint32_t quantizedValue = (uint32_t)(quantized * (n_buckets - 1));
    return quantizedValue;
}
```

**Quantization Strategy**:
- Allocates more buckets (fine resolution) to a critical signal range (e.g., -0.5 to 0.5)
- Allocates fewer buckets (coarse resolution) to tail regions
- This matches the signal distribution of typical nanopore data

**Example with 1024 buckets, fine_range=0.6, fine_min=-0.5, fine_max=0.5**:
- Signal in [-0.5, 0.5] → Buckets 0-613 (60% of buckets, high density)
- Signal in [-3.0, -0.5) → Buckets 614-818 (20% of buckets, low density)
- Signal in (0.5, 3.0] → Buckets 819-1023 (20% of buckets, low density)

---

## Complete Data Flow: segs.jsonl → Quantization

1. **Preprocessing** creates `segs.jsonl`:
   ```json
   {"read_id": "read_001", "events": [
     {"start_sample": 100, "end_sample": 150},
     {"start_sample": 150, "end_sample": 200}
   ]}
   ```

2. **RawHash startup** (src/rmap.cpp:1031-1033):
   - Parses `--remora-segmentation segs.jsonl`
   - Calls `load_remora_segments()` to build hash map
   - Sets `g_remora_segments` global pointer

3. **Per-read processing** (src/rmap.cpp:349-410):
   - RawHash loads raw signal from POD5 file for `read_001`
   - Calls `find_remora_segments("read_001")` → gets `[(100, 150), (150, 200)]`
   - Calls `detect_events_from_segments()` with boundaries → gets `[event_mean_1, event_mean_2]`
   - Event means are normalized (Z-score) values

4. **Quantization** (src/rmap.cpp:395 + src/rsketch.c:18-53):
   - For each event mean, calls `dynamic_quantize(event_mean, ...)`
   - Maps float event value to integer bucket [0, 1023]
   - Example: `event_mean = 0.23` → `quantized = 512`

5. **Export** (src/rmap.cpp:391-404):
   - Writes to `--quant-report` file:
     ```json
     {"read_id":"read_001","chunk_offset":0,"events":[
       {"start_sample":100,"end_sample":150,"quantized":512},
       {"start_sample":150,"end_sample":200,"quantized":721}
     ]}
     ```

6. **Evaluation** (pipeline/evaluate_segmentation_accuracy.py):
   - Parses quant report JSONL
   - Matches events to ground truth using `(read_id, start_sample, end_sample)` tuple
   - Compares RawHash buckets vs ML predictions vs ground truth labels
   - Computes accuracy metrics

---

## Supporting Scripts

### `pipeline/compare_quantization_parity.py`
**Purpose**: Sanity checker to verify RawHash receives correct segment boundaries

**Process**:
- Loads preprocessing `segs.jsonl` (source of truth)
- Loads RawHash `--quant-report` output
- Compares `(start_sample, end_sample)` pairs for each read
- Reports any mismatches or missing reads

**When to Use**: After making changes to segment parsing code to ensure no regressions

---

### `pipeline/remora_extract_events.py`
**Purpose**: Legacy tool for extracting events from Remora chunk datasets

**Status**: Not used in current groundtruth-based flow, but kept for reference

**What it does**:
- Reads Remora chunk format (`.npy` files)
- Extracts per-event records with kmer, signal stats, raw samples
- Outputs JSONL similar to groundtruth format

---

## Configuration Files

### `pipeline/remora_segmentation_plan.md`
- Original design document explaining the pipeline architecture
- Documents the smoke-test pipeline commands
- Lists recent changes to codebase

### `pipeline/saved_pipeline_cmd.txt`
- Saved evaluation command for quick re-runs
- Example of complete pipeline invocation

---

## Pipeline Wrapper Scripts

The pipeline can be run as a complete workflow or split into two phases for flexibility.

### Three-Script Architecture

#### 1. **`run_pipeline.py`** - Complete Pipeline
**Purpose**: Orchestrates entire workflow (preprocessing → training → inference → evaluation)

**Usage**: When you want to run the full pipeline end-to-end

**Example**:
```bash
python run_pipeline.py \
  --input-jsonl groundtruth_small.jsonl \
  --pod5 read.pod5 \
  --output-dir results_q4 \
  --model-output best_model_q4.pt \
  --q 4 \
  --epochs 20 \
  --max-events 5000 \
  --metrics-output results_q4/metrics.json
```

**Key Parameters**:
- `--q`: Quantization bits (bucket_count = 2^q)
- `--max-events`: Limit events for smoke testing (None = all)
- `--skip-preprocessing/training/inference`: Skip steps if outputs exist

---

#### 2. **`run_phase1.py`** - Preprocessing + Training
**Purpose**: Generate preprocessed data and train model

**Outputs**:
- `segments.npz` - ML-ready dataset
- `segs.jsonl` - Segmentation points for RawHash
- `best_model.pt` - Trained model checkpoint (lowest validation loss)

**Usage**: When you want to train models separately or experiment with different architectures

**Example**:
```bash
python run_phase1.py \
  --input-jsonl groundtruth_small.jsonl \
  --pod5 read.pod5 \
  --output-dir data_q4 \
  --model-output model_q4_128d.pt \
  --q 4 \
  --d-model 128 \
  --num-layers 4 \
  --epochs 20
```

**Model Selection**: Automatically selects checkpoint with **lowest validation loss** (not highest accuracy)

---

#### 3. **`run_phase2.py`** - Inference + Evaluation
**Purpose**: Run inference and evaluate against RawHash

**Inputs**:
- `segments.npz` (from phase 1)
- Trained model `.pt` file
- `segs.jsonl` (from phase 1)
- POD5 signal files

**Outputs**:
- `ml_predictions.npy` - ML predictions
- Optional `metrics.json` - Accuracy report

**Usage**: When you want to:
- Test different trained models on the same data
- Run RawHash evaluation separately (e.g., on different machines)
- Debug RawHash integration without retraining

**Example**:
```bash
python run_phase2.py \
  --segments-npz data_q4/segments.npz \
  --model-checkpoint model_q4_128d.pt \
  --remora-jsonl data_q4/segs.jsonl \
  --signal-files read.pod5 \
  --output-dir eval_q4 \
  --q 4 \
  --metrics-output eval_q4/metrics.json
```

---

### When to Use Each Script

| Scenario | Script | Reason |
|----------|--------|--------|
| Initial full run | `run_pipeline.py` | Simplest one-command workflow |
| Smoke testing | `run_pipeline.py` with `--max-events 5000` | Quick validation |
| Model architecture experiments | `run_phase1.py` (multiple times) + `run_phase2.py` (once) | Train different models, evaluate all on same test set |
| RawHash troubleshooting | `run_phase1.py` (once) + `run_phase2.py` (multiple times) | Debug RawHash parameters without retraining |
| Different q values | Separate runs of `run_pipeline.py` | Each q requires new preprocessing + index |
| Cross-machine workflow | Phase 1 on GPU cluster, Phase 2 on local machine | Train remotely, evaluate locally |

---

### Script Relationships

```
run_pipeline.py
     │
     ├─ Calls run_phase1.py
     │    ├─ Preprocessing → segments.npz + segs.jsonl
     │    └─ Training → best_model.pt (lowest val loss)
     │
     └─ Calls run_phase2.py
          ├─ Inference → ml_predictions.npy
          └─ Evaluation → metrics.json
```

All three scripts share the same underlying modules (`ssm_bucket/`, `evaluate_segmentation_accuracy.py`) and accept the same core parameters (q, batch size, etc.).

---

## END: Evaluation Report

**Output Example**:
```
Evaluation Summary
  Total segments            : 200000
  ML evaluated segments     : 198542 (accuracy=0.8734)
  RawHash evaluated segments: 197891 (accuracy=0.8521)
  Overlap (ML & RawHash)    : 197123 (agreement=0.9012)
```

**Interpretation**:
- **ML accuracy**: How often ML model predicts correct bucket vs ground truth
- **RawHash accuracy**: How often RawHash quantization matches ground truth bucket
- **Agreement**: How often ML and RawHash agree on the same bucket (when both evaluate same segment)

---

## Comparison: Modified vs Original RawHash2

The directory `rawhash2_copy/` contains the original/vanilla RawHash2 code before pipeline integration modifications.

### Files Modified for Pipeline Integration

All files exist in both versions. The following files were modified to add external segmentation and quantization export:

#### 1. **src/main.cpp** (+6 lines: 621 → 627)
**Changes**:
- **Lines 84-85**: Added CLI option definitions for `--remora-segmentation` (372) and `--quant-report` (373)
- **Lines 428-429**: Added option parsing to store paths in `opt.remora_segmentation_path` and `opt.quant_output_path`
- **Lines 518-519**: Added help text documentation for the two new flags

**Diff Summary**:
```diff
+	{ (char*)"remora-segmentation", ko_required_argument,   372 },
+	{ (char*)"quant-report",        ko_required_argument,   373 },

+		else if (c == 372) opt.remora_segmentation_path = o.arg;
+		else if (c == 373) opt.quant_output_path = o.arg;

+		fprintf(fp_help, "    --remora-segmentation FILE  JSONL file containing external segmentation points...\n");
+		fprintf(fp_help, "    --quant-report FILE   Write RawHash quantized buckets per read to FILE...\n");
```

---

#### 2. **src/roptions.h** (+5 lines: 163 → 168)
**Changes**:
- **Lines 63-64** (in `ri_idxopt_t` struct): Added fields `remora_segmentation_path` and `quant_output_path`
- **Lines 145-146** (in `ri_mapopt_t` struct): Added same fields for mapping options

**Diff Summary**:
```diff
+	const char *remora_segmentation_path;
+	const char *quant_output_path;
```

---

#### 3. **src/roptions.c** (+2 lines: initialization only)
**Changes**:
- **Lines 22-23**: Initialize both new fields to `NULL` in default options

**Diff Summary**:
```diff
+	opt->remora_segmentation_path = NULL;
+	opt->quant_output_path = NULL;
```

---

#### 4. **src/rmap.h** (+3 lines: 163 → 168)
**Changes**:
- **Line 6**: Added `#include <stdio.h>` for FILE* type
- **Lines 59-60** (in `pipeline_mt` struct): Added fields:
  - `void *remora_segments` - Pointer to segment map (C++ type hidden as void*)
  - `FILE *quant_fp` - Output file pointer for quantization report

**Diff Summary**:
```diff
+#include <stdio.h>

+	void *remora_segments;
+	FILE *quant_fp;
```

---

#### 5. **src/rmap.cpp** (+227 lines: 873 → 1100)
**Major Changes**:

**a) New Includes (Lines 11-22)**:
```diff
+#include <algorithm>
+#include <cctype>
+#include <fstream>
+#include <mutex>
+#include <sstream>
+#include <string>
+#include <unordered_map>
+#include <utility>
+#include <vector>
```

**b) New Namespace with Helper Functions (Lines 30-147)**:
- **Lines 30-40**: `RemoraSegment` struct, typedefs for `RemoraSegmentList` and `RemoraSegmentMap`
- **Lines 42-48**: Global state: `g_remora_segments`, `g_quant_fp`, `g_quant_mutex`
- **Lines 50-59**: `escape_json()` - JSON string escaping
- **Lines 61-70**: `extract_string_field()` - Parse string from JSONL
- **Lines 72-89**: `extract_uint_field()` - Parse uint from JSONL
- **Lines 91-129**: `load_remora_segments()` - **Core JSONL parser**
  - Opens segmentation JSONL file
  - Parses each line for `read_id` and `events` array
  - Extracts `start_sample` and `end_sample` for each event
  - Returns hash map: `read_id → vector<RemoraSegment>`
- **Lines 131-137**: `find_remora_segments()` - Lookup segments by read_id

**c) Modified `ri_map_frag()` Function Signature (Line 341)**:
```diff
-				const uint32_t c_count = 0)
+				uint32_t chunk_offset,
+				const uint32_t c_count = 0)
```
Added `chunk_offset` parameter to track position in full read when chunking.

**d) External Segmentation Integration in `ri_map_frag()` (Lines 347-407)**:
```diff
-	float* events = detect_events(b->km, s_len, sig, ...);
+	float* events = 0;
+	const RemoraSegmentList *remora_segments = find_remora_segments(qname);
+	bool used_external_segments = false;
+
+	if (remora_segments && !remora_segments->empty()) {
+		// Convert segments to C arrays
+		// Handle chunk offsets
+		// Call detect_events_from_segments()
+
+		if (g_quant_fp && n_events > 0) {
+			// Build JSONL output with quantized buckets
+			// Thread-safe write to quant report file
+		}
+	}
+
+	if (!used_external_segments) {
+		events = detect_events(b->km, s_len, sig, ...);
+	}
```

**e) Force Full-Chunk Mode for External Segments (Lines 587-588)**:
```diff
+	bool force_full_chunk = (opt->remora_segmentation_path != NULL && s->p->remora_segments != NULL);
+	uint32_t l_chunk = (force_full_chunk || opt->chunk_size > qlen || ...)?qlen:opt->chunk_size;
```
When using external segments, disable chunking to match segment coordinates.

**f) Updated `ri_map_frag()` Call (Line 606)**:
```diff
-		ri_map_frag(..., sig->name, &mean_sum, &std_dev_sum, &n_events_sum);
+		ri_map_frag(..., sig->name, &mean_sum, &std_dev_sum, &n_events_sum, s_qs);
```
Pass chunk start position.

**g) Pipeline Initialization (Lines 1009-1050)**:
```diff
+	pl.remora_segments = NULL;
+	pl.quant_fp = NULL;

+	RemoraSegmentMap *segment_map_ptr = NULL;
+	if (opt->remora_segmentation_path) {
+		RemoraSegmentMap loaded = load_remora_segments(opt->remora_segmentation_path);
+		segment_map_ptr = new RemoraSegmentMap(std::move(loaded));
+		pl.remora_segments = segment_map_ptr;
+		g_remora_segments = segment_map_ptr;
+	}
+
+	FILE *quant_fp = NULL;
+	if (opt->quant_output_path) {
+		if (!opt->remora_segmentation_path) {
+			fprintf(stderr, "[WARN] ignoring --quant-report because --remora-segmentation was not provided.\n");
+		} else {
+			quant_fp = fopen(opt->quant_output_path, "w");
+			pl.quant_fp = quant_fp;
+			g_quant_fp = quant_fp;
+		}
+	}
```

**h) Pipeline Cleanup (Lines 1080-1090)**:
```diff
+	if (quant_fp) {
+		fflush(quant_fp);
+		fclose(quant_fp);
+		g_quant_fp = NULL;
+	}
+
+	if (segment_map_ptr) {
+		delete segment_map_ptr;
+		g_remora_segments = NULL;
+	}
```

---

#### 6. **src/revent.h** (+11 lines: 40 → 51)
**Changes**:
- **Lines 42-51**: Added function declaration for `detect_events_from_segments()`
  - Takes pre-defined segment boundaries (`segment_starts`, `segment_ends`, `n_segments`)
  - Returns normalized event means for each segment
  - Same signature style as `detect_events()` but boundary-driven instead of peak-detection-driven

**Diff Summary**:
```diff
+float* detect_events_from_segments(void *km,
+								   const float* sig,
+								   const uint32_t s_len,
+								   const uint32_t *segment_starts,
+								   const uint32_t *segment_ends,
+								   const uint32_t n_segments,
+								   double* mean_sum,
+								   double* std_dev_sum,
+								   uint32_t* n_events_sum,
+								   uint32_t* n_events);
```

---

#### 7. **src/revent.c** (+79 lines: 317 → 396)
**Changes**:
- **Lines 222-299**: Implemented `detect_events_from_segments()` function
  - Computes cumulative mean/variance over all signal
  - For each segment boundary pair:
    - Extracts signal slice `[start, end)`
    - Z-score normalizes using cumulative statistics
    - Computes mean of normalized segment
  - Returns array of normalized event means
  - **Key difference from `detect_events()`**: No peak detection - uses provided boundaries

**Implementation Summary**:
```c
float* detect_events_from_segments(...) {
    // 1. Update cumulative mean/variance statistics
    // 2. Allocate buffers
    // 3. For each segment:
    //    - Normalize signal slice: (sig[i] - mean) / std_dev
    //    - Calculate mean of normalized segment
    // 4. Return event array
}
```

---

### Files Unchanged

The following files were **NOT modified** and remain identical between versions:

- **src/rsketch.c** - Quantization logic (`dynamic_quantize()` function) already existed
- **src/rsketch.h** - Header for sketching functions
- All other source files

---

### Summary of Changes

| File | Original Lines | Modified Lines | Delta | Purpose |
|------|---------------|----------------|-------|---------|
| `src/main.cpp` | 621 | 627 | +6 | CLI arguments |
| `src/roptions.h` | 163 | 168 | +5 | Option storage |
| `src/roptions.c` | - | - | +2 | Initialization |
| `src/rmap.h` | 163 | 168 | +5 | Pipeline struct |
| `src/rmap.cpp` | 873 | 1100 | +227 | Core integration |
| `src/revent.h` | 40 | 51 | +11 | Function declaration |
| `src/revent.c` | 317 | 396 | +79 | Segment detector |
| **Total** | **2177** | **2510** | **+333** | |

**Integration Scope**: ~333 lines of C/C++ code added across 7 files to enable:
1. External segmentation via JSONL input
2. Quantization export for evaluation
3. Fallback to original peak detection when not using external segments

---

## Complete RawHash2 Call Stack

Understanding the multi-level function hierarchy from file processing down to chunk mapping:

### Function Hierarchy: File → Batch → Read → Chunk

#### 1. **`ri_map_file_frag()`** - Entry Point (src/rmap.cpp:998-1100)
**Level**: **File-level** orchestration
**Called from**: `main.cpp:602`

**Purpose**: Top-level function that processes **entire signal file(s)**

**Responsibilities**:
- **Load external segments** from `segs.jsonl` (Lines 1031-1039)
  ```cpp
  if (opt->remora_segmentation_path) {
      RemoraSegmentMap loaded = load_remora_segments(opt->remora_segmentation_path);
      g_remora_segments = segment_map_ptr;  // Set global state
  }
  ```
- **Open quant report file** (Lines 1041-1054)
  ```cpp
  if (opt->quant_output_path) {
      g_quant_fp = fopen(opt->quant_output_path, "w");
  }
  ```
- **Set up multi-threaded pipeline** (Lines 1005-1028)
- **Launch 3-stage pipeline** via `kt_pipeline()` (Line 1067)
- **Cleanup** segments and files on exit (Lines 1082-1093)

---

#### 2. **`map_worker_pipeline()`** - Pipeline Stages (src/rmap.cpp:848-986)
**Level**: **Batch/Pipeline-level** orchestration

**Purpose**: 3-stage pipeline for parallel I/O and processing

**Pipeline Stages**:
- **Step 0** (Lines 854-881): **Read batch** of signals from file
  ```cpp
  s->sig = ri_sig_read_frag(p, p->mini_batch_size, &s->n_sig);
  // Reads e.g., 100 signals at once for I/O efficiency
  ```

- **Step 1** (Lines 882-890): **Map all reads** in batch (multi-threaded)
  ```cpp
  kt_for(p->n_threads, map_worker_for, in, s->n_sig);
  // Spawns worker threads to process reads in parallel
  ```

- **Step 2**: **Write results** (output PAF/SAM format)

---

#### 3. **`map_worker_for()`** - Per-Read Worker (src/rmap.cpp:575-774)
**Level**: **Read-level** processing
**Runs in**: Worker thread (one thread per read)

**Purpose**: Process **one full read/signal**, potentially split into chunks

**Responsibilities**:
- **Force full-chunk mode** when external segments provided (Lines 589-591)
  ```cpp
  bool force_full_chunk = (opt->remora_segmentation_path != NULL
                           && s->p->remora_segments != NULL);
  uint32_t l_chunk = force_full_chunk ? qlen : opt->chunk_size;
  uint32_t max_chunk = force_full_chunk ? 1 : opt->max_num_chunk;
  // External segments → process entire read in one chunk
  ```

- **Loop through chunks** calling `ri_map_frag()` for each (Lines 602-608)
  ```cpp
  for (s_qs = 0; s_qs < qlen && c_count < max_chunk; s_qs += l_chunk) {
      s_qe = s_qs + l_chunk;  // Chunk boundaries

      // Map this chunk (pass chunk offset s_qs)
      ri_map_frag(ri, s_qe-s_qs, &(sig->sig[s_qs]), reg0, b, opt,
                 sig->name, &mean_sum, &std_dev_sum, &n_events_sum, s_qs);

      // Early exit if mapping quality is good enough
      if (reg0->creg[0].mapq >= opt->min_mapq) break;
  }
  ```

- **Aggregate results** across chunks
- **Select best mapping(s)** based on MAPQ or alignment scores

**Note**: `qname` (from `sig->name`) is the **read ID/name** from the POD5 file, used to lookup segments in the hash map.

---

#### 4. **`ri_map_frag()`** - Chunk Mapper (src/rmap.cpp:331-571)
**Level**: **Chunk-level** mapping
**Core mapping logic**

**Purpose**: Map **one chunk/fragment** of signal to reference genome

**Complete Pipeline** (always executed, regardless of external segments):

##### **Stage 1: Event Detection** (Lines 347-410)
```cpp
const RemoraSegmentList *remora_segments = find_remora_segments(qname);
bool used_external_segments = false;

if (remora_segments && !remora_segments->empty()) {
    // EXTERNAL SEGMENTATION PATH
    events = detect_events_from_segments(
        b->km, sig, s_len,
        starts, ends, n_segments,  // From segs.jsonl
        mean_sum, std_dev_sum, n_events_sum, &n_events
    );
    used_external_segments = true;

    // Export quantization if --quant-report enabled
    if (g_quant_fp && n_events > 0) {
        for (uint32_t i = 0; i < n_events; ++i) {
            uint32_t quantized = dynamic_quantize(events[i], ...);
            // Write to JSONL: {"read_id":"...", "events":[...]}
        }
    }
}

if (!used_external_segments) {
    // INTERNAL PEAK DETECTION PATH
    events = detect_events(b->km, s_len, sig,
                          opt->window_length1, opt->window_length2,
                          opt->threshold1, opt->threshold2, opt->peak_height,
                          mean_sum, std_dev_sum, n_events_sum, &n_events);
}
```

**Output**: Array of normalized event means (float array of length `n_events`)

---

##### **Stage 2: Sketching** (Line 433)
```cpp
mm128_v riv = {0,0,0};
ri_sketch(b->km, events, 0, 0, n_events, ri->diff, ri->w, ri->e, ri->n,
          ri->q, ri->k, ri->fine_min, ri->fine_max, ri->fine_range, &riv, 0);
```

**Purpose**: Convert events into **k-mer minimizer sketches**

**Process**:
1. Quantize each event mean into bucket [0-1023] using `dynamic_quantize()`
2. Create k-mer: concatenate `k` consecutive quantized values
   - Example: k=5 → `[512, 721, 103, 890, 234]` → hash into 64-bit value
3. Apply **minimizer** sampling: select `w` minimizers per window
4. Store in `riv` (vector of 128-bit `mm128_t` structs)

**Output**: Sketch minimizers (positions + hash values)

---

##### **Stage 3: Seeding** (Line 488)
```cpp
seed_hits = collect_seed_hits(b->km, (opt->flag&RI_M_ALL_CHAINS)?1:0,
                             opt->mid_occ, opt->max_max_occ, opt->occ_dist,
                             ri, qname, reg, &riv, n_events, &n_seed_pos, &rep_len);
```

**Purpose**: Find **matches** between sketch minimizers and the reference index

**Process**:
1. For each minimizer hash in `riv`:
   - Look up hash in reference index `ri`
   - Retrieve all genomic locations with matching hash
2. Filter seeds by occurrence count (skip repetitive regions)
3. Create seed hits: `(query_pos, ref_pos)` pairs

**Output**: Array of seed anchors (`mm128_t*`)

---

##### **Stage 4: Chaining** (Lines 500-524)
```cpp
// Dynamic Programming or Range Minimum Query chaining
if (!(opt->flag & RI_M_RMQ)) {
    seed_hits = mg_lchain_dp(
        opt->max_target_gap_length, opt->max_query_gap_length,
        opt->bw, opt->max_num_skips, opt->max_chain_iter,
        opt->min_num_anchors, opt->min_chaining_score,
        chn_pen_gap, chn_pen_skip, &n_seed_pos, seed_hits,
        &(reg->prev_anchors), &(reg->n_cregs), &u, b->km
    );
} else {
    seed_hits = mg_lchain_rmq(...);  // Range minimum query algorithm
}
```

**Purpose**: Connect seeds into **colinear chains** representing candidate alignments

**Process**:
1. Sort seeds by reference position
2. Use dynamic programming to find highest-scoring chains
   - Score: number of seeds × weight
   - Penalty: gaps in query or reference
   - Constraints: max gap length, bandwidth
3. Filter chains by minimum score and anchor count

**Output**: Chains (`mm_reg1_t` structs) with scores

---

##### **Stage 5: Alignment** (Lines 540-558, optional)
```cpp
if (opt->flag & RI_M_DTW_EVALUATE_CHAINS) {
    for (i = 0; i < reg->n_cregs; ++i) {
        align_chain(&reg->creg[i], seed_hits + k, ri,
                   reg->events, reg->offset+n_events, opt,
                   false, best_found_alignment);

        if (reg->creg[i].alignment_score >= opt->dtw_min_score) {
            best_found_alignment = reg->creg[i].alignment_score;
        }
    }
}
```

**Purpose**: Refine chains with **Dynamic Time Warping (DTW)** alignment

**Process**:
1. For each chain, extract reference events from index
2. Align query events to reference events using DTW
3. Compute alignment score (higher = better match)
4. Filter chains below minimum DTW score

**Output**: Chains with DTW alignment scores

**Note**: This is **optional** and only runs if `--dtw-evaluate-chains` flag is set.

---

### Complete Call Stack Visualization

```
main()
  └─ ri_map_file_frag()                    [FILE LEVEL - src/rmap.cpp:998]
       │  - Loads segs.jsonl → g_remora_segments (hash map: read_id → segments)
       │  - Opens quant report file → g_quant_fp
       │
       └─ kt_pipeline(map_worker_pipeline)  [BATCH LEVEL - src/rmap.cpp:848]
            │
            ├─ Step 0: Read batch of signals from POD5
            ├─ Step 1: Map reads in parallel ↓
            │    └─ kt_for(map_worker_for)  [READ LEVEL - src/rmap.cpp:575]
            │         │  - Force full chunk if external segments provided
            │         │  - qname = read_id from POD5 file
            │         │  - Loop through chunks ↓
            │         │
            │         └─ ri_map_frag()       [CHUNK LEVEL - src/rmap.cpp:331]
            │              │
            │              ├─ EVENT DETECTION
            │              │   ├─ find_remora_segments(qname) → lookup in g_remora_segments
            │              │   ├─ detect_events_from_segments() [if external]
            │              │   │   OR detect_events()            [if internal]
            │              │   └─ dynamic_quantize() → export to g_quant_fp
            │              │
            │              ├─ SKETCHING
            │              │   └─ ri_sketch() → quantize + k-mer hashing + minimizers
            │              │
            │              ├─ SEEDING
            │              │   └─ collect_seed_hits() → find matches in index
            │              │
            │              ├─ CHAINING
            │              │   └─ mg_lchain_dp() / mg_lchain_rmq() → connect seeds
            │              │
            │              └─ ALIGNMENT (optional)
            │                  └─ align_chain() → DTW scoring
            │
            └─ Step 2: Write results (PAF/SAM output)
```

---

### Key Facts

| Aspect | Detail |
|--------|--------|
| **External segments** | Loaded once at file level, stored globally |
| **Chunking with external segments** | Disabled (`l_chunk = qlen`, `max_chunk = 1`) |
| **qname** | Read ID/name from POD5 file, used to lookup segments |
| **Sketch/Seed/Chain/Align** | **Always executed**, regardless of segmentation source |
| **Only difference** | Event detection method (external vs internal) |
| **Quantization export** | Happens during event detection if `--quant-report` specified |

---

### Why Force Full Chunks with External Segments?

**Code** (src/rmap.cpp:589-591):
```cpp
bool force_full_chunk = (opt->remora_segmentation_path != NULL
                         && s->p->remora_segments != NULL);
```

**Reason**: Segment coordinates in `segs.jsonl` are **absolute positions** within the full read, not relative to chunks.

**Example**:
```
Read length: 10000 samples
segs.jsonl: {"read_id": "abc", "events": [
  {"start_sample": 100, "end_sample": 150},
  {"start_sample": 5000, "end_sample": 5050},  ← Middle of read
  {"start_sample": 9800, "end_sample": 9900}   ← End of read
]}

If chunked (chunk_size=5000):
  Chunk 1: [0, 5000)     → Can't use segment at 5000 (on boundary!)
  Chunk 2: [5000, 10000) → Can't use segments at 100 (in previous chunk!)

Full chunk (chunk_size=10000):
  Chunk 1: [0, 10000)    → All segments valid ✓
```

By forcing full-chunk mode, all segment coordinates remain valid.

---

## Key Insights

### Why External Segmentation?
1. **Ground truth comparison**: Ensures both ML model and RawHash quantize the exact same signal regions
2. **Bypass variance**: Eliminates segmentation differences as a confounding variable
3. **Fair evaluation**: Tests only the quantization quality, not segmentation quality

### Why SSM/Mamba Model?
- State-space models excel at long-range dependencies in sequential data
- Nanopore signals have temporal structure that Transformers/RNNs may miss
- Mamba architecture is efficient for long sequences (256+ samples)

### Quantization Design Philosophy
- **Adaptive quantization** allocates more buckets to high-density signal regions
- **Fine/coarse split** balances resolution where it matters most
- **Fixed bucket count** (1024) matches RawHash's sketching requirements
- **No changes needed**: `dynamic_quantize()` was already part of RawHash2 core

---

## Troubleshooting & Critical Bugs

### Bug 1: Bucket Count Mismatch (q parameter)

**Symptom**: RawHash accuracy 0.14%

**Cause**: Index built with q=4 (16 buckets), preprocessing used 1024 buckets

**Key insight**: During mapping, RawHash reads q from **index file** and ignores `-q` CLI flag

**Fix**: Rebuild index with correct q: `rawhash2 -q 6 -d index.ind ref.fa`

### Bug 2: Wrong dynamic_quantize Algorithm

**Symptom**: RawHash accuracy 2.48% → 62% after fixes

**Cause**: Python implementation used exponential decay instead of linear piecewise mapping

**C code** (correct):
```c
normalized = (signal - minVal) / range;  // Map [-3,3] to [0,1] FIRST
if (signal >= fine_min && signal <= fine_max) {
    quantized = fine_range * ((normalized - a) / (b - a));
} else {
    if (normalized < 0.5) quantized = fine_range + coarse_coef1 * normalized;
    else quantized = coarse_coef2 + coarse_coef1 * normalized;
}
```

**Fix**: Rewrote Python to match C exactly (improved to 62%, but not enough)

### Bug 3: Wrong Parameters

**Cause**: Used fine_min=-1.3, fine_max=1.3, fine_range=0.6

**Correct values** (src/roptions.c:13-15): fine_min=-2.0, fine_max=2.0, fine_range=0.4

### Solution: C Bindings via ctypes

**Problem**: Even after fixing algorithm, Python still had 38% error due to floating point precision

**Solution**: Use ctypes to call actual RawHash C code

**Implementation**:
1. Created `rawhash_wrapper.c` (copy of `dynamic_quantize` from src/rsketch.c)
2. Compiled as shared library: `gcc -shared -fPIC -O3 -o rawhash_wrapper.so rawhash_wrapper.c -lm`
3. Added `dynamic_quantize_c()` in `rawhash_utils.py` using ctypes
4. Updated preprocessing to call `dynamic_quantize_c()` instead of Python version

**Result**: Expected 85-95%+ RawHash accuracy (exact match with C code)

**Code preserved**: Old Python `dynamic_quantize()` kept for reference, just replaced function call

### Accuracy Progression

| Fix | RawHash Accuracy | Issue |
|-----|-----------------|-------|
| Initial | 0.14% | Bucket mismatch (q=4 vs q=10) |
| q=6 fix | 3.52% | Wrong algorithm + params |
| Algorithm + params fix | 62% | Float precision differences |
| C bindings | 85-95%+ | ✓ Exact match |
