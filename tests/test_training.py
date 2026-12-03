"""End-to-end behavioural tests for the round-based training manager.

Run with:  /tmp/venv/bin/pytest -q
Scenarios covered:
* 标记与读取交错 (marks made while a round is running do not perturb it)
* 尾批不足 (short final batch still updates the model)
* 空名单暂停 (empty roster pauses with a message)
* 跨轮权重沿用 (weights carry over)
* 每轮重读文件 / 两路并行 / 合计最多预读一批
* 每个名单样本恰好训练一次
"""

from __future__ import annotations

import asyncio
import os

import numpy as np
import pytest

from app.training import TrainingManager, _SHARD_DONE

pytestmark = pytest.mark.asyncio


def _wait_round(mgr: TrainingManager) -> asyncio.Task:
    task = mgr._task
    assert task is not None
    return task


async def _run_to_completion(mgr: TrainingManager) -> None:
    task = _wait_round(mgr)
    await asyncio.wait_for(task, timeout=30)
    assert task.exception() is None


async def test_basic_round_trains_every_roster_sample_exactly_once() -> None:
    mgr = TrainingManager()
    mgr.update_config(batch_size=8, read_delay=0, train_delay=0)
    await mgr.start_round()
    await _run_to_completion(mgr)
    s = mgr.get_state()
    assert s["round"]["status"] == "finished"
    # 48 built-in samples, no marks yet.
    assert s["round"]["roster"] == list(range(48))
    trained = s["round"]["trained_ids"]
    assert sorted(trained) == list(range(48))
    assert len(set(trained)) == len(trained)  # exactly once
    assert s["round"]["update_steps"] == 6
    assert s["round"]["file_reads"] == 2  # two shards, re-read this round


async def test_tail_batch_short_still_updates_model() -> None:
    """batch_size=10 with 48 samples -> batches 10,10,10,10,8 (5 steps)."""
    mgr = TrainingManager()
    mgr.update_config(batch_size=10, read_delay=0, train_delay=0)
    await mgr.start_round()
    await _run_to_completion(mgr)
    s = mgr.get_state()
    assert s["round"]["update_steps"] == 5
    assert len(s["round"]["trained_ids"]) == 48
    # The classifier actually moved from its zero-vector initialisation.
    assert np.linalg.norm(np.array(s["classifier"]["weights"])) > 0


async def test_marked_samples_are_skipped_from_next_round_only() -> None:
    mgr = TrainingManager()
    mgr.update_config(batch_size=8, read_delay=0, train_delay=0)
    mgr.mark_samples([3, 11, 27])
    await mgr.start_round()
    await _run_to_completion(mgr)
    s = mgr.get_state()
    expected = [i for i in range(48) if i not in {3, 11, 27}]
    assert s["round"]["roster"] == expected
    assert sorted(s["round"]["trained_ids"]) == expected
    assert not ({3, 11, 27} & set(s["round"]["trained_ids"]))


async def test_marks_during_running_round_do_not_perturb_current_round() -> None:
    """Interleaved marking/reading: marks added mid-flight apply next round."""
    mgr = TrainingManager()
    mgr.update_config(batch_size=4, read_delay=0.15, train_delay=0.15)
    await mgr.start_round()
    # Mark while both readers are blocked reading the shard files.
    await asyncio.sleep(0.05)
    mgr.mark_samples([5, 20, 42])
    await _run_to_completion(mgr)
    s = mgr.get_state()
    # Current round still used the open-of-round roster (all 48 samples).
    assert sorted(s["round"]["trained_ids"]) == list(range(48))
    assert s["round"]["roster"] == list(range(48))

    # Next round honours the marks and continues from the trained weights.
    weights_before = np.array(mgr._classifier.weights, copy=True)
    bias_before = mgr._classifier.bias
    steps_before = mgr._classifier.update_steps
    await mgr.start_round()
    await _run_to_completion(mgr)
    s2 = mgr.get_state()
    expected = [i for i in range(48) if i not in {5, 20, 42}]
    assert sorted(s2["round"]["trained_ids"]) == expected
    assert len(set(s2["round"]["trained_ids"])) == len(expected)
    # Weights carried over: continued training changes them further but the
    # cumulative step counter proves the same classifier instance was reused.
    assert s2["classifier"]["update_steps"] == steps_before + s2["round"]["update_steps"]
    assert np.linalg.norm(np.array(s2["classifier"]["weights"]) - weights_before) > 0
    assert s2["classifier"]["bias"] != bias_before


async def test_empty_roster_pauses_with_message_and_reads_nothing() -> None:
    mgr = TrainingManager()
    mgr.update_config(batch_size=8, read_delay=0, train_delay=0)
    mgr.mark_samples(list(range(48)))
    stats = await mgr.start_round()
    assert stats.status == "empty"
    s = mgr.get_state()
    assert s["running"] is False
    assert s["round"]["roster"] == []
    assert s["round"]["file_reads"] == 0
    assert s["round"]["update_steps"] == 0
    assert "名单为空" in s["round"]["message"]
    # Unmarking makes the next round runnable again.
    mgr.unmark_samples([0, 1])
    await mgr.start_round()
    await _run_to_completion(mgr)
    s = mgr.get_state()
    assert sorted(s["round"]["trained_ids"]) == [0, 1]
    assert s["round"]["file_reads"] == 2


async def test_files_reread_every_round_and_first_batch_wait_is_measured() -> None:
    mgr = TrainingManager()
    mgr.update_config(batch_size=8, read_delay=0.1, train_delay=0)
    total_reads = 0
    for _ in range(3):
        await mgr.start_round()
        await _run_to_completion(mgr)
        total_reads += mgr.get_state()["round"]["file_reads"]
        assert mgr.get_state()["round"]["first_batch_wait_ms"] > 50  # read delay visible
    assert total_reads == 6  # 2 shards x 3 rounds, no cached parsing


async def test_prefetch_bounded_to_one_batch_across_both_readers() -> None:
    """The merge queue must never hold more than batch_size sampled rows."""
    mgr = TrainingManager()
    batch_size = 5
    mgr.update_config(batch_size=batch_size, read_delay=0.1, train_delay=0.3)

    observed_max = 0
    original_put = asyncio.Queue.put

    async def instrumented_put(self, item):  # noqa: ANN001
        await original_put(self, item)
        if item is not _SHARD_DONE:
            nonlocal observed_max
            observed_max = max(observed_max, self.qsize())

    asyncio.Queue.put = instrumented_put
    try:
        await mgr.start_round()
        await _run_to_completion(mgr)
    finally:
        asyncio.Queue.put = original_put
    assert observed_max <= batch_size
    assert observed_max >= 1


async def test_concurrent_start_is_rejected() -> None:
    mgr = TrainingManager()
    mgr.update_config(batch_size=8, read_delay=0.1, train_delay=0.1)
    await mgr.start_round()
    with pytest.raises(RuntimeError):
        await mgr.start_round()
    await _run_to_completion(mgr)


async def test_config_validation() -> None:
    mgr = TrainingManager()
    with pytest.raises(ValueError):
        mgr.update_config(batch_size=0, read_delay=None, train_delay=None)
    with pytest.raises(ValueError):
        mgr.update_config(batch_size=None, read_delay=-1, train_delay=None)
    mgr.update_config(batch_size=12, read_delay=0.05, train_delay=0.25)
    cfg = mgr.get_state()["config"]
    assert cfg == {"batch_size": 12, "read_delay": 0.05, "train_delay": 0.25,
                   "trace_fail_batch": None}
