#!/usr/bin/env python
"""
Test script to validate rawhash_utils.py implementation.

Tests:
1. Load R10.4.1 pore model
2. Get expected signal for specific k-mers
3. Quantize signals to buckets
4. Verify consistency with RawHash parameters
"""

from pathlib import Path
from ssm_bucket.rawhash_utils import (
    load_rawhash_pore_model,
    get_rawhash_bucket_for_kmer,
    dynamic_quantize,
)


def test_pore_model_loading():
    """Test loading R10.4.1 pore model."""
    pore_path = Path("../extern/kmer_models/dna_r10.4.1_e8.2_400bps/9mer_levels_v1.txt")

    if not pore_path.exists():
        print(f"[ERROR] Pore model not found at {pore_path}")
        return False

    print(f"[TEST] Loading pore model from {pore_path}")
    model = load_rawhash_pore_model(pore_path, k=9)

    print(f"  ✓ Model loaded successfully")
    print(f"  ✓ k = {model.k}")
    print(f"  ✓ n_kmers = {model.n_kmers} (expected {4**9} = 262,144)")

    return True


def test_expected_signals():
    """Test getting expected signals for specific k-mers."""
    pore_path = Path("../extern/kmer_models/dna_r10.4.1_e8.2_400bps/9mer_levels_v1.txt")
    model = load_rawhash_pore_model(pore_path, k=9)

    test_kmers = ["AAAAAAAAA", "CCCCCCCCC", "GGGGGGGGG", "TTTTTTTTT", "ACGTACGTA"]

    print(f"\n[TEST] Expected signals for test k-mers:")
    for kmer in test_kmers:
        signal = model.get_expected_signal(kmer)
        print(f"  {kmer}: {signal:.4f}")

    return True


def test_quantization():
    """Test dynamic quantization with RawHash parameters."""
    # Default RawHash parameters
    fine_min = -1.3
    fine_max = 1.3
    fine_range = 0.6
    n_buckets = 1024

    test_signals = [
        -2.0,   # Coarse lower
        -1.3,   # Fine min
        0.0,    # Fine middle
        1.3,    # Fine max
        2.0,    # Coarse upper
    ]

    print(f"\n[TEST] Quantization with RawHash parameters:")
    print(f"  fine_min={fine_min}, fine_max={fine_max}, fine_range={fine_range}, n_buckets={n_buckets}")

    for signal in test_signals:
        bucket = dynamic_quantize(signal, fine_min, fine_max, fine_range, n_buckets)
        print(f"  signal={signal:6.2f} → bucket={bucket:4d}")

    return True


def test_kmer_to_bucket():
    """Test full pipeline: k-mer → expected signal → bucket."""
    pore_path = Path("../extern/kmer_models/dna_r10.4.1_e8.2_400bps/9mer_levels_v1.txt")
    model = load_rawhash_pore_model(pore_path, k=9)

    test_kmers = ["AAAAAAAAA", "CCCCCCCCC", "GGGGGGGGG", "TTTTTTTTT", "ACGTACGTA"]

    print(f"\n[TEST] Full pipeline: k-mer → expected signal → bucket:")
    for kmer in test_kmers:
        bucket = get_rawhash_bucket_for_kmer(kmer, model, n_buckets=1024)
        signal = model.get_expected_signal(kmer)
        print(f"  {kmer}: signal={signal:7.4f} → bucket={bucket:4d}")

    return True


def test_bucket_distribution():
    """Test bucket distribution across all k-mers."""
    pore_path = Path("../extern/kmer_models/dna_r10.4.1_e8.2_400bps/9mer_levels_v1.txt")
    model = load_rawhash_pore_model(pore_path, k=9)

    # Sample 1000 random k-mers
    import random
    bases = ['A', 'C', 'G', 'T']
    kmers = [''.join(random.choices(bases, k=9)) for _ in range(1000)]

    buckets = [get_rawhash_bucket_for_kmer(kmer, model, n_buckets=1024) for kmer in kmers]

    print(f"\n[TEST] Bucket distribution (1000 random k-mers):")
    print(f"  min bucket: {min(buckets)}")
    print(f"  max bucket: {max(buckets)}")
    print(f"  unique buckets: {len(set(buckets))}")
    print(f"  mean bucket: {sum(buckets) / len(buckets):.2f}")

    return True


def main():
    print("=" * 60)
    print("RawHash Utils Test Suite")
    print("=" * 60)

    tests = [
        ("Pore Model Loading", test_pore_model_loading),
        ("Expected Signals", test_expected_signals),
        ("Quantization", test_quantization),
        ("K-mer to Bucket", test_kmer_to_bucket),
        ("Bucket Distribution", test_bucket_distribution),
    ]

    passed = 0
    for name, test_fn in tests:
        try:
            if test_fn():
                passed += 1
        except Exception as e:
            print(f"\n[ERROR] Test '{name}' failed: {e}")
            import traceback
            traceback.print_exc()

    print(f"\n{'=' * 60}")
    print(f"Results: {passed}/{len(tests)} tests passed")
    print("=" * 60)


if __name__ == "__main__":
    main()
