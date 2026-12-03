"""Generate the built-in numbered sample files.

Two shard files are produced so the trainer can read samples through two
parallel readers:

* data/samples_part1.csv -> ids 0..23
* data/samples_part2.csv -> ids 24..47

Each row is ``id,f1,f2,f3,f4,label``.  Labels follow a noisy linear rule so a
NumPy logistic-regression classifier can actually learn the boundary.

Run once at image build time (see Dockerfile); the CSV files are also checked
in so the app works without running the generator.
"""

from __future__ import annotations

import csv
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
N_SAMPLES = 48
N_FEATURES = 4
TRUE_WEIGHT = np.array([1.5, -2.0, 1.0, -0.8])
TRUE_BIAS = 0.4


def generate(seed: int = 20261203) -> None:
    rng = np.random.default_rng(seed)
    x = rng.normal(loc=0.0, scale=1.5, size=(N_SAMPLES, N_FEATURES))
    logits = x @ TRUE_WEIGHT + TRUE_BIAS + rng.normal(0.0, 0.6, size=N_SAMPLES)
    labels = (logits > 0.0).astype(int)

    # A handful of deliberately flipped labels: these are the mislabelled
    # workpiece samples the operator is expected to mark for removal.
    mislabelled = {3, 11, 27, 35, 42}
    for idx in mislabelled:
        labels[idx] = 1 - labels[idx]

    split = N_SAMPLES // 2
    shards = [
        ("samples_part1.csv", range(0, split)),
        ("samples_part2.csv", range(split, N_SAMPLES)),
    ]
    for name, id_range in shards:
        path = os.path.join(HERE, name)
        with open(path, "w", newline="", encoding="utf-8") as fh:
            writer = csv.writer(fh)
            writer.writerow(["id", "f1", "f2", "f3", "f4", "label"])
            for sample_id in id_range:
                writer.writerow(
                    [sample_id, *[f"{v:.6f}" for v in x[sample_id]], int(labels[sample_id])]
                )
        print(f"wrote {path} ({len(list(id_range))} rows)")


if __name__ == "__main__":
    generate()
