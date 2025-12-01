"""
SSM-based bucket prediction pipeline for Remora segmentation events.

This package contains utilities for:
    * hashing k-mers into discrete bucket IDs (`hash_utils`)
    * preprocessing Remora segment windows into model-ready tensors
    * PyTorch dataset definitions
    * Mamba-inspired state-space models for sequence classification
    * training and inference entrypoints
"""

from __future__ import annotations

__all__ = [
    "hash_utils",
    "dataset",
    "model",
    "train",
    "infer",
    "preprocess_segments",
    "preprocess_groundtruth",
]
