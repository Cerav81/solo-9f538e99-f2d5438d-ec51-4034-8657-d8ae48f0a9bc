"""Round-based training orchestration.

Concurrency model
-----------------
* At round start a **roster snapshot** is taken: the sample ids that are NOT
  marked at that moment.  Marks added while a round is running have no effect
  on the running round ("本轮用开轮时的名单跑完") but apply to the next round.
* Two readers read the two shard files in parallel (``asyncio.to_thread``)
  and push rows into one bounded merge queue.  The queue holds at most one
  batch worth of samples (``maxsize=batch_size``), so the two readers together
  can never prefetch more than one batch ("两路合计最多预读一批").
* The trainer pulls batches from the queue and applies one NumPy classifier
  update per batch.  A short final batch still triggers an update
  ("尾批不足也更新模型").  Every roster sample is trained exactly once.
* The sample files are re-read from disk on every round; each shard read is
  counted in ``file_reads``.
"""

from __future__ import annotations

import asyncio
import contextlib
import time
from dataclasses import dataclass, field

from .classifier import LogisticClassifier
from .sample_store import Sample, list_sample_ids, read_shard, shard_paths

# Sentinels pushed by each reader when their shard is exhausted.
_SHARD_DONE = object()


@dataclass
class RoundConfig:
    batch_size: int = 8
    read_delay: float = 0.2
    train_delay: float = 0.2


@dataclass
class RoundStats:
    round_no: int
    status: str = "idle"  # idle | reading | training | finished | empty
    roster: list[int] = field(default_factory=list)
    trained_ids: list[int] = field(default_factory=list)
    update_steps: int = 0
    file_reads: int = 0
    first_batch_wait_ms: float | None = None
    last_loss: float | None = None
    last_accuracy: float | None = None
    started_at: float | None = None
    finished_at: float | None = None
    message: str = ""


class TrainingManager:
    def __init__(self) -> None:
        self._all_ids: list[int] = list_sample_ids()
        self._marked: set[int] = set()
        self._config = RoundConfig()
        self._classifier = LogisticClassifier()
        self._stats = RoundStats(round_no=0)
        self._task: asyncio.Task | None = None
        self._lock = asyncio.Lock()
        # Bookkeeping used to verify the exactly-once guarantee.
        self._roster_seen: set[int] = set()

    # ------------------------------------------------------------------ state
    def get_state(self) -> dict:
        return {
            "all_sample_ids": self._all_ids,
            "marked_ids": sorted(self._marked),
            "config": {
                "batch_size": self._config.batch_size,
                "read_delay": self._config.read_delay,
                "train_delay": self._config.train_delay,
            },
            "round": {
                "round_no": self._stats.round_no,
                "status": self._stats.status,
                "roster": self._stats.roster,
                "trained_ids": self._stats.trained_ids,
                "update_steps": self._stats.update_steps,
                "cumulative_update_steps": self._classifier.update_steps,
                "file_reads": self._stats.file_reads,
                "first_batch_wait_ms": self._stats.first_batch_wait_ms,
                "last_loss": self._stats.last_loss,
                "last_accuracy": self._stats.last_accuracy,
                "message": self._stats.message,
            },
            "classifier": self._classifier.snapshot(),
            "running": self._task is not None and not self._task.done(),
        }

    # ------------------------------------------------------------- marking API
    def mark_samples(self, ids: list[int]) -> dict:
        unknown = sorted(set(ids) - set(self._all_ids))
        if unknown:
            raise KeyError(f"unknown sample ids: {unknown}")
        self._marked.update(ids)
        return {"marked_ids": sorted(self._marked)}

    def unmark_samples(self, ids: list[int]) -> dict:
        self._marked.difference_update(ids)
        return {"marked_ids": sorted(self._marked)}

    def update_config(self, batch_size: int | None, read_delay: float | None,
                      train_delay: float | None) -> dict:
        if self.running:
            raise RuntimeError("config changes take effect on the next round; "
                               "wait for the current round to finish")
        if batch_size is not None:
            if batch_size < 1:
                raise ValueError("batch_size must be >= 1")
            self._config.batch_size = int(batch_size)
        if read_delay is not None:
            if read_delay < 0:
                raise ValueError("read_delay must be >= 0")
            self._config.read_delay = float(read_delay)
        if train_delay is not None:
            if train_delay < 0:
                raise ValueError("train_delay must be >= 0")
            self._config.train_delay = float(train_delay)
        return self.get_state()["config"]

    @property
    def running(self) -> bool:
        return self._task is not None and not self._task.done()

    def reset(self) -> None:
        """Reset all round/mark/model state (used by tests and for manual reset)."""
        if self.running:
            raise RuntimeError("cannot reset while a round is running")
        self._marked.clear()
        self._classifier = LogisticClassifier()
        self._stats = RoundStats(round_no=0)
        self._task = None
        self._roster_seen = set()

    # ------------------------------------------------------------- round control
    async def start_round(self) -> RoundStats:
        async with self._lock:
            if self.running:
                raise RuntimeError("a training round is already running")
            # Snapshot the roster at round open: current marks only.
            roster = [sid for sid in self._all_ids if sid not in self._marked]
            round_no = self._stats.round_no + 1
            self._stats = RoundStats(round_no=round_no, roster=roster)
            self._roster_seen = set()
            if not roster:
                self._stats.status = "empty"
                self._stats.message = "名单为空：没有可训练样本，已暂停。请先取消部分剔除标记。"
                return self._stats
            self._stats.status = "reading"
            self._stats.message = f"第 {round_no} 轮开始，名单 {len(roster)} 个样本。"
            self._task = asyncio.create_task(self._run_round(roster))
            return self._stats

    async def _run_round(self, roster: list[int]) -> None:
        roster_set = set(roster)
        queue: asyncio.Queue = asyncio.Queue(maxsize=max(1, self._config.batch_size))
        start_mono = time.monotonic()
        self._stats.started_at = time.time()

        reader_tasks = [
            asyncio.create_task(self._reader(path, queue, roster_set))
            for path in shard_paths()
        ]
        try:
            await self._trainer(queue, len(reader_tasks), start_mono)
        finally:
            # Readers should already be finished; make sure nothing is left.
            for task in reader_tasks:
                task.cancel()
            for task in reader_tasks:
                with contextlib.suppress(asyncio.CancelledError):
                    await task

        # Exactly-once assertion: roster size == unique trained ids.
        if self._roster_seen != roster_set:
            missing = sorted(roster_set - self._roster_seen)
            extra = sorted(self._roster_seen - roster_set)
            self._stats.message += f" [警告] 名单不一致 missing={missing} extra={extra}"
        self._stats.status = "finished"
        self._stats.finished_at = time.time()
        self._stats.message = (
            f"第 {self._stats.round_no} 轮完成：训练 {len(self._stats.trained_ids)} 个样本，"
            f"更新 {self._stats.update_steps} 步，读文件 {self._stats.file_reads} 次。"
        )

    async def _reader(self, path: str, queue: asyncio.Queue,
                      roster_set: set[int]) -> None:
        """Read one shard file in a worker thread, enqueue roster rows only."""
        samples: list[Sample] = await asyncio.to_thread(
            read_shard, path, self._config.read_delay
        )
        self._stats.file_reads += 1
        for sample in samples:
            if sample.sample_id not in roster_set:
                continue
            # Backpressure: the bounded queue caps total prefetched rows at
            # one batch across both readers.
            await queue.put(sample)
        await queue.put(_SHARD_DONE)

    async def _trainer(self, queue: asyncio.Queue, n_readers: int,
                       start_mono: float) -> None:
        import numpy as np

        done_readers = 0
        batch: list[Sample] = []
        first_batch_timed = False

        while done_readers < n_readers or not queue.empty() or batch:
            item = await queue.get()
            if item is _SHARD_DONE:
                done_readers += 1
            else:
                batch.append(item)

            # Train when a full batch is ready, or when all readers are done
            # and the remaining (possibly short) batch is all we will get.
            should_train = (
                len(batch) >= self._config.batch_size
                or (done_readers == n_readers and queue.empty() and batch)
            )
            if not should_train:
                continue

            if not first_batch_timed:
                self._stats.first_batch_wait_ms = round(
                    (time.monotonic() - start_mono) * 1000.0, 2
                )
                first_batch_timed = True
            self._stats.status = "training"

            x = np.array([s.features for s in batch], dtype=np.float64)
            y = np.array([s.label for s in batch], dtype=np.float64)
            result = await asyncio.to_thread(self._classifier.train_batch, x, y)
            if self._config.train_delay > 0:
                await asyncio.sleep(self._config.train_delay)

            for sample in batch:
                if sample.sample_id in self._roster_seen:
                    self._stats.message += (
                        f" [警告] 样本 {sample.sample_id} 被重复训练"
                    )
                self._roster_seen.add(sample.sample_id)
                self._stats.trained_ids.append(sample.sample_id)
            self._stats.update_steps += 1
            self._stats.last_loss = round(result.loss, 6)
            self._stats.last_accuracy = round(result.accuracy, 4)
            batch = []
