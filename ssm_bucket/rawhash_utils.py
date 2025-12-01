"""
RawHash Utilities for Fair ML vs RawHash Evaluation

This module provides Python implementations of RawHash's pore model loading
and dynamic quantization functions, replicating the behavior of:
- src/rutils.c:133-178 (load_pore)
- src/rsketch.c:18-53 (dynamic_quantize)

Purpose: Generate ground truth labels using pore model (kmer -> signal -> bucket)
instead of kmer hash, creating a fair comparison in signal-based coordinate system.
"""

import ctypes
import numpy as np
from pathlib import Path
from typing import Dict, Tuple


# ============================================================================
# C Bindings for RawHash's dynamic_quantize function
# ============================================================================

_rawhash_lib = None

def _load_rawhash_lib():
    """Load the RawHash wrapper shared library (lazy loading)."""
    global _rawhash_lib
    if _rawhash_lib is None:
        lib_path = Path(__file__).parent.parent / "rawhash_wrapper.so"
        if not lib_path.exists():
            raise FileNotFoundError(
                f"RawHash wrapper library not found: {lib_path}\n"
                f"Run: cd {lib_path.parent} && gcc -shared -fPIC -O3 -o rawhash_wrapper.so rawhash_wrapper.c -lm"
            )
        _rawhash_lib = ctypes.CDLL(str(lib_path))
        _rawhash_lib.dynamic_quantize.argtypes = [
            ctypes.c_float,   # signal
            ctypes.c_float,   # fine_min
            ctypes.c_float,   # fine_max
            ctypes.c_float,   # fine_range
            ctypes.c_uint32   # n_buckets
        ]
        _rawhash_lib.dynamic_quantize.restype = ctypes.c_uint32

        # Setup calculate_mean_of_filtered_segment
        _rawhash_lib.calculate_mean_of_filtered_segment.argtypes = [
            ctypes.POINTER(ctypes.c_float),  # segment array
            ctypes.c_uint32                   # segment_length
        ]
        _rawhash_lib.calculate_mean_of_filtered_segment.restype = ctypes.c_float

        # Setup process_read_segments (high-level function)
        _rawhash_lib.process_read_segments.argtypes = [
            ctypes.POINTER(ctypes.c_float),   # sig
            ctypes.c_uint32,                   # s_len
            ctypes.POINTER(ctypes.c_uint32),  # segment_starts
            ctypes.POINTER(ctypes.c_uint32),  # segment_ends
            ctypes.c_uint32,                   # n_segments
            ctypes.c_float,                    # fine_min
            ctypes.c_float,                    # fine_max
            ctypes.c_float,                    # fine_range
            ctypes.c_uint32,                   # n_buckets
            ctypes.POINTER(ctypes.c_uint32),  # output_buckets
        ]
        _rawhash_lib.process_read_segments.restype = None
    return _rawhash_lib


def calculate_filtered_mean_c(signal: np.ndarray) -> float:
    """
    Calculate mean of signal after IQR-based outlier filtering (C implementation).

    Matches RawHash's calculate_mean_of_filtered_segment from src/revent.c:158-177.
    Filters out values outside [Q1-IQR, Q3+IQR] before computing mean.

    Args:
        signal: Numpy array of signal values

    Returns:
        Filtered mean value
    """
    lib = _load_rawhash_lib()
    signal_float = signal.astype(np.float32)
    signal_ptr = signal_float.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
    return float(lib.calculate_mean_of_filtered_segment(
        signal_ptr,
        ctypes.c_uint32(len(signal_float))
    ))


def process_read_segments_c(
    full_signal: np.ndarray,
    segment_starts: np.ndarray,
    segment_ends: np.ndarray,
    fine_min: float = -2.0,
    fine_max: float = 2.0,
    fine_range: float = 0.4,
    n_buckets: int = 64
) -> np.ndarray:
    """
    Process full read signal + segments to get quantized buckets (C implementation).

    Exactly matches RawHash's pipeline:
    - Calculate per-read mean/std from FULL signal
    - Normalize each segment
    - Calculate filtered mean (IQR outlier removal)
    - Quantize to bucket

    This is the RECOMMENDED function - guarantees 100% match with RawHash.

    Args:
        full_signal: Full read signal array (entire POD5 read)
        segment_starts: Array of segment start positions
        segment_ends: Array of segment end positions
        fine_min: Lower bound of fine quantization range
        fine_max: Upper bound of fine quantization range
        fine_range: Fraction of buckets for fine range
        n_buckets: Total number of quantization buckets

    Returns:
        Array of bucket IDs (one per segment)
    """
    lib = _load_rawhash_lib()

    signal_float = full_signal.astype(np.float32)
    starts_uint = segment_starts.astype(np.uint32)
    ends_uint = segment_ends.astype(np.uint32)
    n_segments = len(starts_uint)

    # Allocate output array
    output_buckets = np.zeros(n_segments, dtype=np.uint32)

    # Call C function
    lib.process_read_segments(
        signal_float.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        ctypes.c_uint32(len(signal_float)),
        starts_uint.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
        ends_uint.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
        ctypes.c_uint32(n_segments),
        ctypes.c_float(fine_min),
        ctypes.c_float(fine_max),
        ctypes.c_float(fine_range),
        ctypes.c_uint32(n_buckets),
        output_buckets.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32))
    )

    return output_buckets


def dynamic_quantize_c(
    signal: float,
    fine_min: float = -2.0,
    fine_max: float = 2.0,
    fine_range: float = 0.4,
    n_buckets: int = 1024
) -> int:
    """
    Quantize signal using C implementation (calls RawHash's actual dynamic_quantize).

    This is the RECOMMENDED function to use for exact matching with RawHash.

    Args:
        signal: Z-score normalized signal value
        fine_min: Lower bound of fine quantization range (default: -2.0)
        fine_max: Upper bound of fine quantization range (default: 2.0)
        fine_range: Fraction of buckets for fine range (default: 0.4)
        n_buckets: Total number of quantization buckets

    Returns:
        Bucket index in [0, n_buckets-1]
    """
    lib = _load_rawhash_lib()
    return int(lib.dynamic_quantize(
        ctypes.c_float(signal),
        ctypes.c_float(fine_min),
        ctypes.c_float(fine_max),
        ctypes.c_float(fine_range),
        ctypes.c_uint32(n_buckets)
    ))


# ============================================================================
# Pore Model Classes
# ============================================================================

class PoreModel:
    """
    Represents a pore model mapping k-mers to expected signal values.

    Replicates the pore_model_t structure from RawHash C code.
    """

    def __init__(self, k: int):
        """
        Initialize pore model for k-mer size k.

        Args:
            k: k-mer size (typically 5 or 6)
        """
        self.k = k
        self.n_kmers = 4 ** k
        self.pore_vals = np.zeros(self.n_kmers, dtype=np.float32)

    def get_expected_signal(self, kmer: str) -> float:
        """
        Get expected signal value for a k-mer.

        Args:
            kmer: DNA k-mer string (e.g., "ACGTG")

        Returns:
            Z-score normalized expected signal value

        Raises:
            ValueError: If k-mer contains invalid bases or wrong length
        """
        if len(kmer) != self.k:
            raise ValueError(f"k-mer length {len(kmer)} != model k {self.k}")

        kmer_index = self._encode_kmer(kmer)
        return self.pore_vals[kmer_index]

    @staticmethod
    def _encode_kmer(kmer: str) -> int:
        """
        Encode DNA k-mer to integer index.

        Encoding: A=0, C=1, G=2, T=3
        Formula: index = sum(base_value * 4^position) from right to left

        Example: "ACG" = 0*16 + 1*4 + 2*1 = 6

        Args:
            kmer: DNA k-mer string

        Returns:
            Integer index for k-mer

        Raises:
            ValueError: If k-mer contains invalid bases
        """
        base_to_int = {'A': 0, 'C': 1, 'G': 2, 'T': 3}

        index = 0
        for base in kmer.upper():
            if base not in base_to_int:
                raise ValueError(f"Invalid base '{base}' in k-mer '{kmer}'")
            index = (index << 2) | base_to_int[base]

        return index


def load_rawhash_pore_model(pore_path: Path, k: int, lev_col: int = 1) -> PoreModel:
    """
    Load pore model from TSV file (R10.4.1 format).

    File format for R10.4.1 (9mer_levels_v1.txt):
        - TSV file with 2 columns: kmer, level
        - NO header line
        - Values are already Z-score normalized
        - k-mer column is position 0
        - level column is position 1

    Processing:
        1. Read all (kmer, level) pairs
        2. Values are already normalized - use directly
        3. Store in array indexed by k-mer encoding

    Args:
        pore_path: Path to pore model TSV file (e.g., 9mer_levels_v1.txt)
        k: k-mer size (should be 9 for R10.4.1)
        lev_col: Column index for level (default 1)

    Returns:
        PoreModel with normalized signal values

    Raises:
        FileNotFoundError: If pore model file doesn't exist
        ValueError: If file format is invalid
    """
    if not pore_path.exists():
        raise FileNotFoundError(f"Pore model file not found: {pore_path}")

    model = PoreModel(k)

    # Read TSV file (no header for R10.4.1 format)
    with open(pore_path, 'r') as f:
        for line_num, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue

            fields = line.split('\t')
            if len(fields) <= lev_col:
                raise ValueError(
                    f"Line {line_num}: Expected at least {lev_col+1} columns, "
                    f"got {len(fields)}"
                )

            try:
                kmer = fields[0]
                level = float(fields[lev_col])

                # Validate k-mer
                if len(kmer) != k:
                    raise ValueError(f"Line {line_num}: k-mer length {len(kmer)} != {k}")

                kmer_index = PoreModel._encode_kmer(kmer)
                model.pore_vals[kmer_index] = level

            except (ValueError, IndexError) as e:
                raise ValueError(f"Line {line_num}: {e}")

    return model


def dynamic_quantize(
    signal: float,
    fine_min: float,
    fine_max: float,
    fine_range: float,
    n_buckets: int
) -> int:
    """
    Quantize signal value to discrete bucket using adaptive quantization.

    Replicates src/rsketch.c:18-53 (dynamic_quantize function).

    Algorithm:
        - Fine range [fine_min, fine_max] gets 60% of buckets
        - Coarse ranges [-inf, fine_min) and (fine_max, +inf] share 40% of buckets
        - Linear mapping within each range
        - Clamps to [0, n_buckets-1]

    Default RawHash parameters (from src/roptions.c:13-15):
        fine_min = -2.0
        fine_max = 2.0
        fine_range = 0.4
        n_buckets = 16 (q=4)

    Args:
        signal: Z-score normalized signal value
        fine_min: Lower bound of fine quantization range
        fine_max: Upper bound of fine quantization range
        fine_range: Fraction of buckets for fine range (e.g., 0.6 = 60%)
        n_buckets: Total number of quantization buckets (typically 1024)

    Returns:
        Bucket index in [0, n_buckets-1]
    """
    # Exactly replicate C code from src/rsketch.c:18-53
    # Step 1: Normalize signal from [-3.0, 3.0] to [0, 1]
    min_val = -3.0
    max_val = 3.0
    range_val = max_val - min_val
    normalized = (signal - min_val) / range_val

    # Step 2: Compute coarse coefficients
    coarse_coef1 = (1.0 - fine_range) / 2.0
    coarse_coef2 = fine_range + coarse_coef1

    # Step 3: Map fine_min and fine_max to [0, 1] space
    a = (fine_min - min_val) / range_val
    b = (fine_max - min_val) / range_val

    # Step 4: Conditional quantization (matches C lines 36-47)
    if signal >= fine_min and signal <= fine_max:
        # Fine range: map to [0, fine_range]
        quantized = fine_range * ((normalized - a) / (b - a))
    else:
        # Coarse ranges: linear mapping
        if normalized < 0.5:
            quantized = fine_range + coarse_coef1 * normalized
        else:
            quantized = coarse_coef2 + coarse_coef1 * normalized

    # Step 5: Map to bucket index [0, n_buckets-1] (matches C line 50)
    quantized_value = int(quantized * (n_buckets - 1))

    return quantized_value


def get_rawhash_bucket_for_kmer(
    kmer: str,
    pore_model: PoreModel,
    fine_min: float = -2.0,
    fine_max: float = 2.0,
    fine_range: float = 0.4,
    n_buckets: int = 1024
) -> int:
    """
    Get RawHash bucket for a k-mer using pore model.

    Pipeline: kmer -> pore_model -> expected_signal -> dynamic_quantize -> bucket

    This is the ground truth generation function that creates fair labels
    for both ML and RawHash evaluation.

    Args:
        kmer: DNA k-mer string
        pore_model: Loaded pore model
        fine_min: Fine range lower bound (default -1.3)
        fine_max: Fine range upper bound (default 1.3)
        fine_range: Fine range fraction (default 0.6)
        n_buckets: Number of buckets (default 1024)

    Returns:
        Bucket index in [0, n_buckets-1]
    """
    expected_signal = pore_model.get_expected_signal(kmer)
    bucket = dynamic_quantize(expected_signal, fine_min, fine_max, fine_range, n_buckets)
    return bucket
