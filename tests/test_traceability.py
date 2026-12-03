"""Provenance (溯源) behavioural tests.

Scenarios (matching the acceptance narrative):
* 同号记录换版 — same workpiece id, CSV content replaced with a new SHA-256:
  direct rounds are keyed by the content hash actually read.
* 跨轮继承 — later rounds in the same chain that did not train the sample still
  inherited weights traced back to it; descendant restart chains inherit too.
* 写入失败 — injected provenance write failure: the round never enters trace
  results, batches-computed and reason are exposed, model rolls back.
* 重启沿用 / 重置新链 — restart seeds a new chain from the last successful
  round; reset starts a zero-weight chain; old chains stay queryable.
"""

from __future__ import annotations

import asyncio
import csv
import os
import shutil

import numpy as np
import pytest

from app import sample_store
from app.traceability import TraceabilityStore, TraceWriteError
from app.training import TrainingManager

pytestmark = pytest.mark.asyncio


def _write_shards(directory: str) -> tuple[str, str]:
    data_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data")
    p1 = os.path.join(directory, "samples_part1.csv")
    p2 = os.path.join(directory, "samples_part2.csv")
    shutil.copy(os.path.join(data_dir, "samples_part1.csv"), p1)
    shutil.copy(os.path.join(data_dir, "samples_part2.csv"), p2)
    return p1, p2


def _sha256_of(path: str) -> str:
    import hashlib

    with open(path, "rb") as fh:
        return hashlib.sha256(fh.read()).hexdigest()


def _replace_part1_version(path: str) -> None:
    """Rewrite part1 with one feature changed -> new content hash, same ids."""
    with open(path, newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    for row in rows:
        if row["id"] == "5":
            row["f1"] = f"{float(row['f1']) + 1.0:.6f}"
    with open(path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=["id", "f1", "f2", "f3", "f4", "label"])
        writer.writeheader()
        writer.writerows(rows)


@pytest.fixture()
def data_dir(tmp_path, monkeypatch):
    d = tmp_path / "csv"
    d.mkdir()
    p1, _ = _write_shards(str(d))
    monkeypatch.setattr(sample_store, "DATA_DIR", str(d))
    return str(d)


async def _run(mgr: TrainingManager) -> None:
    await asyncio.wait_for(mgr._task, timeout=30)
    assert mgr._task.exception() is None


# ----------------------------------------------------------- 同号记录换版
async def test_same_id_csv_version_change_splits_direct_rounds(
    data_dir, tmp_path
) -> None:
    db = str(tmp_path / "t.db")
    mgr = TrainingManager(TraceabilityStore(db))
    mgr.update_config(batch_size=8, read_delay=0, train_delay=0)
    part1 = os.path.join(data_dir, "samples_part1.csv")
    h1 = _sha256_of(part1)

    # Round 1 consumes CSV version h1.
    await mgr.start_round()
    await _run(mgr)

    # Same file name, different bytes -> a new CSV version for the same ids.
    _replace_part1_version(part1)
    h2 = _sha256_of(part1)
    assert h1 != h2

    # Round 2 consumes h2; round 3 consumes h2 again.
    await mgr.start_round()
    await _run(mgr)
    await mgr.start_round()
    await _run(mgr)

    versions = mgr.trace.csv_versions()
    part1_versions = [v for v in versions if v["file_name"] == "samples_part1.csv"]
    assert {v["sha256"] for v in part1_versions} == {h1, h2}
    part2_versions = [v for v in versions if v["file_name"] == "samples_part2.csv"]
    assert len(part2_versions) == 1

    chain = mgr.get_state()["chain_id"]
    res_v1 = mgr.trace.trace_sample(5, h1)
    assert res_v1["direct"] == [
        {"chain_id": chain, "round_no": 1, "file_name": "samples_part1.csv",
         "trained_at": pytest.approx(res_v1["direct"][0]["trained_at"])}
    ]
    # Later rounds no longer read h1 for id 5: inheritance only.
    assert res_v1["inherited"] == [
        {"chain_id": chain, "round_no": 2},
        {"chain_id": chain, "round_no": 3},
    ]

    res_v2 = mgr.trace.trace_sample(5, h2)
    assert [r["round_no"] for r in res_v2["direct"]] == [2, 3]
    assert res_v2["inherited"] == []


# ----------------------------------------------------------- 跨轮继承
async def test_inherited_vs_direct_rounds_are_distinguished(
    data_dir, tmp_path
) -> None:
    db = str(tmp_path / "t.db")
    mgr = TrainingManager(TraceabilityStore(db))
    mgr.update_config(batch_size=8, read_delay=0, train_delay=0)
    part1 = os.path.join(data_dir, "samples_part1.csv")
    h1 = _sha256_of(part1)

    await mgr.start_round()  # round 1: trains id 0 directly
    await _run(mgr)

    mgr.mark_samples([0])
    await mgr.start_round()  # round 2: id 0 excluded, weights inherited
    await _run(mgr)

    mgr.unmark_samples([0])
    await mgr.start_round()  # round 3: id 0 trained directly again
    await _run(mgr)

    chain = mgr.get_state()["chain_id"]
    res = mgr.trace.trace_sample(0, h1)
    assert [(r["chain_id"], r["round_no"]) for r in res["direct"]] == [
        (chain, 1), (chain, 3)
    ]
    assert res["inherited"] == [{"chain_id": chain, "round_no": 2}]


# ----------------------------------------------------------- 写入失败
async def test_trace_write_failure_excludes_round_and_rolls_back(
    data_dir, tmp_path
) -> None:
    db = str(tmp_path / "t.db")
    mgr = TrainingManager(TraceabilityStore(db))
    # 48 samples / batch 8 = 6 batches; fail provenance on batch 2.
    mgr.update_config(batch_size=8, read_delay=0, train_delay=0,
                      trace_fail_batch=2)
    part1 = os.path.join(data_dir, "samples_part1.csv")
    h1 = _sha256_of(part1)

    await mgr.start_round()
    await _run(mgr)
    s = mgr.get_state()
    assert s["round"]["status"] == "failed"
    # Page shows batches already computed and the failure reason.
    assert s["round"]["update_steps"] == 2
    assert "模拟写入失败" in s["round"]["fail_reason"]
    assert "已算批数 2" in s["round"]["message"]
    # Model rolled back to the round-start state (initial zero weights).
    assert s["classifier"]["update_steps"] == 0
    assert np.linalg.norm(np.array(s["classifier"]["weights"])) == 0

    # Nothing of the failed round entered the traceability results.
    assert mgr.trace.csv_versions() == []
    assert mgr.trace.trace_sample(0, h1)["direct"] == []
    assert all(
        all(r["status"] != "failed" for r in c["rounds"])
        for c in mgr.trace.list_chains()
    )

    # After clearing the injection, a new round succeeds in the same chain.
    mgr.clear_trace_fail_injection()
    await mgr.start_round()
    await _run(mgr)
    s2 = mgr.get_state()
    assert s2["round"]["status"] == "finished"
    assert s2["round"]["round_no"] == 2
    assert s2["classifier"]["update_steps"] == 6
    res = mgr.trace.trace_sample(0, h1)
    assert [r["round_no"] for r in res["direct"]] == [2]


async def test_real_store_error_is_handled(data_dir, tmp_path) -> None:
    db = str(tmp_path / "t.db")
    mgr = TrainingManager(TraceabilityStore(db))
    mgr.update_config(batch_size=8, read_delay=0, train_delay=0)

    def boom(*_args, **_kwargs):
        raise TraceWriteError("disk full")

    mgr.trace.record_batch = boom  # type: ignore[method-assign]
    await mgr.start_round()
    await _run(mgr)
    s = mgr.get_state()
    assert s["round"]["status"] == "failed"
    assert "disk full" in s["round"]["fail_reason"]


# ----------------------------------------------------------- 重启与重置
async def test_restart_seeds_new_chain_from_last_success(
    data_dir, tmp_path
) -> None:
    db = str(tmp_path / "t.db")
    mgr_a = TrainingManager(TraceabilityStore(db))
    mgr_a.update_config(batch_size=8, read_delay=0, train_delay=0)
    part1 = os.path.join(data_dir, "samples_part1.csv")
    h1 = _sha256_of(part1)

    await mgr_a.start_round()
    await _run(mgr_a)
    chain_a = mgr_a.get_state()["chain_id"]
    final_a = mgr_a.get_state()["classifier"]

    # Process restart: new manager, same local data volume.
    mgr_b = TrainingManager(TraceabilityStore(db))
    state_b = mgr_b.get_state()
    chain_b = state_b["chain_id"]
    assert chain_b != chain_a
    assert state_b["classifier"]["weights"] == final_a["weights"]
    assert state_b["classifier"]["bias"] == final_a["bias"]
    assert state_b["classifier"]["update_steps"] == final_a["update_steps"]

    chains = {c["chain_id"]: c for c in mgr_b.trace.list_chains()}
    assert chains[chain_b]["base_chain_id"] == chain_a

    # Round on the restarted chain: id 0 marked out -> inheritance only.
    mgr_b.mark_samples([0])
    mgr_b.update_config(batch_size=8, read_delay=0, train_delay=0)
    await mgr_b.start_round()
    await _run(mgr_b)
    res = mgr_b.trace.trace_sample(0, h1)
    assert res["direct"] == [{
        "chain_id": chain_a, "round_no": 1,
        "file_name": "samples_part1.csv",
        "trained_at": pytest.approx(res["direct"][0]["trained_at"]),
    }]
    assert res["inherited"] == [{"chain_id": chain_b, "round_no": 1}]


async def test_reset_starts_zero_chain_and_old_chain_stays_queryable(
    data_dir, tmp_path
) -> None:
    db = str(tmp_path / "t.db")
    mgr = TrainingManager(TraceabilityStore(db))
    mgr.update_config(batch_size=8, read_delay=0, train_delay=0)
    part1 = os.path.join(data_dir, "samples_part1.csv")
    h1 = _sha256_of(part1)

    await mgr.start_round()
    await _run(mgr)
    old_chain = mgr.get_state()["chain_id"]

    mgr.reset()
    s = mgr.get_state()
    assert s["chain_id"] != old_chain
    assert s["classifier"]["update_steps"] == 0
    chains = {c["chain_id"]: c for c in mgr.trace.list_chains()}
    assert chains[s["chain_id"]]["base_chain_id"] is None
    assert chains[s["chain_id"]]["origin"] == "reset"

    await mgr.start_round()
    await _run(mgr)
    # Old chain remains queryable in the local volume.
    res = mgr.trace.trace_sample(0, h1)
    pairs = {(r["chain_id"], r["round_no"]) for r in res["direct"]}
    assert (old_chain, 1) in pairs
    assert (s["chain_id"], 1) in pairs
    # Reset chain has no base, so nothing is inherited across the reset.
    assert res["inherited"] == []


async def test_empty_roster_writes_no_trace_rows(data_dir, tmp_path) -> None:
    db = str(tmp_path / "t.db")
    mgr = TrainingManager(TraceabilityStore(db))
    mgr.mark_samples(list(range(48)))
    stats = await mgr.start_round()
    assert stats.status == "empty"
    chains = mgr.trace.list_chains()
    assert all(c["rounds"] == [] for c in chains)


async def test_running_round_is_not_queryable_until_finished(
    data_dir, tmp_path
) -> None:
    db = str(tmp_path / "t.db")
    mgr = TrainingManager(TraceabilityStore(db))
    mgr.update_config(batch_size=8, read_delay=0.05, train_delay=0.15)
    part1 = os.path.join(data_dir, "samples_part1.csv")
    h1 = _sha256_of(part1)

    await mgr.start_round()
    # Mid-run: provenance may contain partial sample rows, but only finished
    # rounds are visible ("查已成功的轮次无需等当前轮结束" 的反面保证).
    for _ in range(20):
        if mgr.get_state()["round"]["update_steps"] >= 1:
            break
        await asyncio.sleep(0.02)
    assert mgr.running
    assert mgr.trace.trace_sample(0, h1)["direct"] == []
    await _run(mgr)
    assert mgr.trace.trace_sample(0, h1)["direct"] != []
