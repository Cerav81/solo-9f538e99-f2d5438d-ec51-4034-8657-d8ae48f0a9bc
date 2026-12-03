"""Sample-file access layer.

The two shard files are re-read from disk on every round (the requirement is
to re-read the sample files per round rather than reuse parsed rows).  Each
``read_shard`` call counts as one actual file read; the configurable read
delay is applied inside the call so tests can observe it.
"""

from __future__ import annotations

import csv
import os
from dataclasses import dataclass

DATA_DIR = os.environ.get("SAMPLE_DATA_DIR", os.path.join(os.path.dirname(__file__), "..", "data"))
SHARD_FILES = ("samples_part1.csv", "samples_part2.csv")


@dataclass(frozen=True)
class Sample:
    sample_id: int
    features: tuple[float, ...]
    label: int


def shard_paths() -> list[str]:
    return [os.path.normpath(os.path.join(DATA_DIR, name)) for name in SHARD_FILES]


def list_sample_ids() -> list[int]:
    """Read the files once at startup to know which ids exist."""
    ids: list[int] = []
    for path in shard_paths():
        with open(path, newline="", encoding="utf-8") as fh:
            reader = csv.DictReader(fh)
            ids.extend(int(row["id"]) for row in reader)
    return sorted(ids)


def read_shard(path: str, read_delay: float) -> list[Sample]:
    """Parse one shard file. One call == one actual file read."""
    samples: list[Sample] = []
    with open(path, newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            samples.append(
                Sample(
                    sample_id=int(row["id"]),
                    features=tuple(float(row[f"f{i}"]) for i in range(1, 5)),
                    label=int(row["label"]),
                )
            )
    # The simulated file-read latency covers the whole read of this shard.
    if read_delay > 0:
        import time

        time.sleep(read_delay)
    return samples
