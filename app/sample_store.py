"""Sample-file access layer.

The two shard files are re-read from disk on every round (the requirement is
to re-read the sample files per round rather than reuse parsed rows).  Each
``read_shard`` call counts as one actual file read; the configurable read
delay is applied inside the call so tests can observe it.

The CSV version of a shard is defined by the SHA-256 of the exact bytes read
from disk ("CSV 版本以实际读入内容的 SHA-256 为准"), so ``read_shard`` returns
the digest alongside the parsed rows.
"""

from __future__ import annotations

import csv
import hashlib
import os
from dataclasses import dataclass

DATA_DIR = os.environ.get("SAMPLE_DATA_DIR", os.path.join(os.path.dirname(__file__), "..", "data"))
SHARD_FILES = ("samples_part1.csv", "samples_part2.csv")


@dataclass(frozen=True)
class Sample:
    sample_id: int
    features: tuple[float, ...]
    label: int
    source_file: str = ""
    source_sha256: str = ""


@dataclass(frozen=True)
class ShardRead:
    file_name: str
    path: str
    sha256: str
    samples: list[Sample]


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


def read_shard(path: str, read_delay: float) -> ShardRead:
    """Read and parse one shard file. One call == one actual file read.

    The SHA-256 is computed over the raw bytes actually read from disk, so an
    in-place content change (same file name, different bytes) produces a new
    CSV version even though nothing else changed.
    """
    with open(path, "rb") as raw:
        content = raw.read()
    digest = hashlib.sha256(content).hexdigest()
    file_name = os.path.basename(path)

    samples: list[Sample] = []
    text = content.decode("utf-8")
    reader = csv.DictReader(text.splitlines())
    for row in reader:
        samples.append(
            Sample(
                sample_id=int(row["id"]),
                features=tuple(float(row[f"f{i}"]) for i in range(1, 5)),
                label=int(row["label"]),
                source_file=file_name,
                source_sha256=digest,
            )
        )
    # The simulated file-read latency covers the whole read of this shard.
    if read_delay > 0:
        import time

        time.sleep(read_delay)
    return ShardRead(file_name=file_name, path=path, sha256=digest,
                     samples=samples)
