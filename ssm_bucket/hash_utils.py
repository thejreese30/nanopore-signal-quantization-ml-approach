"""
Hashing utilities for mapping Remora k-mers into discrete bucket IDs.

The hashing scheme must be deterministic and shared between preprocessing,
training, and evaluation stages so that all components agree on the label space.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Iterable


DEFAULT_SALT = "remora_bucket_v1"


def hash_kmer_to_bucket(kmer: str, num_buckets: int, salt: str = DEFAULT_SALT) -> int: #quantizaton strategy
    """
    Map a k-mer string to an integer bucket in the range [0, num_buckets).

    Args:
        kmer: Canonical k-mer string. Non-ACGT characters are allowed but should
            be upper-case ASCII for consistency.
        num_buckets: Total number of buckets to distribute across.
        salt: Optional salt string to keep hashes stable across code revisions.

    Returns:
        Deterministic integer bucket assignment.
    """
    if num_buckets <= 0:
        raise ValueError("num_buckets must be positive")

    digest = hashlib.sha256(f"{salt}:{kmer}".encode("ascii", "ignore")).digest()
    bucket = int.from_bytes(digest[:8], byteorder="big", signed=False) % num_buckets
    return bucket


@dataclass(frozen=True)
class BucketStats:
    """Light-weight aggregator for bucket frequency analysis."""

    num_buckets: int
    counts: list[int]

    @classmethod
    def create(cls, num_buckets: int) -> "BucketStats":
        return cls(num_buckets=num_buckets, counts=[0 for _ in range(num_buckets)])

    def observe(self, bucket: int) -> None:
        if bucket < 0 or bucket >= self.num_buckets:
            raise ValueError(f"bucket index {bucket} out of range [0, {self.num_buckets})")
        self.counts[bucket] += 1

    def extend(self, buckets: Iterable[int]) -> None:
        for bucket in buckets:
            self.observe(bucket)

    def as_dict(self) -> dict[str, list[int]]:
        return {"num_buckets": self.num_buckets, "counts": list(self.counts)}

