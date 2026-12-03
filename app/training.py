"""Round-based training orchestration with provenance (溯源) support.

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
  counted in ``file_reads`` and its content SHA-256 is recorded as the CSV
  version actually consumed by the round.

Provenance / model-chain semantics
----------------------------------
* Each process boot and each explicit reset opens a **model chain** in the
  traceability store.  On boot (restart) the chain is seeded from the last
  fully-traced successful round of the previous chains; reset starts from the
  initial zero weights.  Old chains stay in the local data volume and remain
  queryable.
* A round is registered in the store when it opens and every batch that
  completes a model update writes one provenance row per sample.  The round is
  marked ``finished`` only after all batches are written ("溯源记录齐全才算
  一轮训练成功").
* If a provenance write fails (real failure or the demo injection switch
  ``trace_fail_batch``), the round is rolled back: the classifier's
  weights/bias/steps return to the round-start state and every trace row of the
  round is deleted, so the failed round never appears in traceability queries.
  The page keeps showing how many batches were computed and the failure reason.
"""

from __future__ import annotations

import asyncio
import contextlib
import time
from dataclasses import dataclass, field

from .classifier import LogisticClassifier
from .sample_store import Sample, ShardRead, list_sample_ids, read_shard, shard_paths
from .traceability import ClassifierState, TraceabilityStore, TraceWriteError

# Sentinels pushed by each reader when their shard is exhausted / failed.
_SHARD_DONE = object()
_READER_ERROR = object()


@dataclass
class RoundConfig:
    batch_size: int = 8
    read_delay: float = 0.2
    train_delay: float = 0.2
    # When set, provenance writing for this 1-based batch number fails on
    # purpose, to demonstrate the write-failure path from the training page.
    trace_fail_batch: int | None = None


@dataclass
class RoundStats:
    round_no: int
    chain_id: str = ""
    status: str = "idle"  # idle|reading|training|finished|empty|failed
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
    fail_reason: str = ""


class TrainingManager:
    def __init__(self, trace: TraceabilityStore | None = None) -> None:
        self._all_ids: list[int] = list_sample_ids()
        self._marked: set[int] = set()
        self._config = RoundConfig()
        self._classifier = LogisticClassifier()
        self._stats = RoundStats(round_no=0)
        self._task: asyncio.Task | None = None
        self._lock = asyncio.Lock()
        # Bookkeeping used to verify the exactly-once guarantee.
        self._roster_seen: set[int] = set()
        self._trace: TraceabilityStore = trace or TraceabilityStore()
        self._chain_id: str = ""
        self._reader_error: BaseException | None = None
        self._open_chain_on_boot()

    # ------------------------------------------------------------- chain mgmt
    def _classifier_state(self) -> ClassifierState:
        snap = self._classifier.snapshot()
        return ClassifierState(
            weights=snap["weights"],
            bias=snap["bias"],
            update_steps=snap["update_steps"],
        )

    def _open_chain_on_boot(self) -> None:
        """Boot chain: seeded from the last successful round (restart) or zero."""
        latest = self._trace.latest_success()
        base_chain_id = None
        if latest is not None:
            # Reopen with the weights/bias/steps of the current chain's last
            # successful round ("重开时沿用当前链最后一次成功的权重、偏置和步数").
            self._classifier.restore(
                latest["weights"], latest["bias"], latest["update_steps"]
            )
            base_chain_id = latest["chain_id"]
        self._chain_id = self._trace.begin_chain(
            base_chain_id, "restart" if latest is not None else "boot",
            self._classifier_state(),
        )

    def replace_trace(self, store: TraceabilityStore) -> None:
        """Swap the provenance store (test isolation / volume replacement)."""
        if self.running:
            raise RuntimeError("cannot replace the trace store while a round is running")
        self._trace = store
        self._classifier = LogisticClassifier()
        self._stats = RoundStats(round_no=0)
        self._task = None
        self._roster_seen = set()
        self._marked.clear()
        self._open_chain_on_boot()

    # ------------------------------------------------------------------ state
    def get_state(self) -> dict:
        return {
            "chain_id": self._chain_id,
            "all_sample_ids": self._all_ids,
            "marked_ids": sorted(self._marked),
            "config": {
                "batch_size": self._config.batch_size,
                "read_delay": self._config.read_delay,
                "train_delay": self._config.train_delay,
                "trace_fail_batch": self._config.trace_fail_batch,
            },
            "round": {
                "round_no": self._stats.round_no,
                "chain_id": self._stats.chain_id,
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
                "fail_reason": self._stats.fail_reason,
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
                      train_delay: float | None,
                      trace_fail_batch: int | None = None) -> dict:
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
        if trace_fail_batch is not None:
            if trace_fail_batch < 1:
                raise ValueError("trace_fail_batch must be >= 1")
            self._config.trace_fail_batch = int(trace_fail_batch)
        return self.get_state()["config"]

    def clear_trace_fail_injection(self) -> None:
        self._config.trace_fail_batch = None

    @property
    def running(self) -> bool:
        return self._task is not None and not self._task.done()

    @property
    def trace(self) -> TraceabilityStore:
        return self._trace

    def reset(self) -> None:
        """Reset all round/mark/model state and start a fresh chain from zero."""
        if self.running:
            raise RuntimeError("cannot reset while a round is running")
        self._marked.clear()
        self._classifier = LogisticClassifier()
        self._stats = RoundStats(round_no=0)
        self._task = None
        self._roster_seen = set()
        # A reset always begins a brand-new model chain from the initial values;
        # previous chains remain in the store and stay queryable.
        self._chain_id = self._trace.begin_chain(
            None, "reset", self._classifier_state()
        )

    # ------------------------------------------------------------- round control
    async def start_round(self) -> RoundStats:
        async with self._lock:
            if self.running:
                raise RuntimeError("a training round is already running")
            # Snapshot the roster at round open: current marks only.
            roster = [sid for sid in self._all_ids if sid not in self._marked]
            round_no = self._stats.round_no + 1
            self._stats = RoundStats(
                round_no=round_no, chain_id=self._chain_id, roster=roster
            )
            self._roster_seen = set()
            self._reader_error = None
            if not roster:
                self._stats.status = "empty"
                self._stats.message = "名单为空：没有可训练样本，已暂停。请先取消部分剔除标记。"
                return self._stats
            # The round header is the first provenance row of this round.
            await asyncio.to_thread(
                self._trace.record_round_start,
                self._chain_id, round_no, len(roster),
            )
            self._stats.status = "reading"
            self._stats.message = f"第 {round_no} 轮开始，名单 {len(roster)} 个样本。"
            self._task = asyncio.create_task(self._run_round(roster))
            return self._stats

    async def _run_round(self, roster: list[int]) -> None:
        roster_set = set(roster)
        queue: asyncio.Queue = asyncio.Queue(maxsize=max(1, self._config.batch_size))
        start_mono = time.monotonic()
        self._stats.started_at = time.time()
        # Snapshot the classifier so a provenance failure can fully roll back.
        rollback_state = self._classifier_state()

        reader_tasks = [
            asyncio.create_task(self._reader(path, queue, roster_set))
            for path in shard_paths()
        ]
        try:
            await self._trainer(queue, len(reader_tasks), start_mono)
            # Trainers only finish once every reader reported completion.
            for task in reader_tasks:
                exc = task.exception()
                if exc is not None:
                    raise exc
        except Exception as exc:  # provenance write failure or read failure
            for task in reader_tasks:
                task.cancel()
            for task in reader_tasks:
                with contextlib.suppress(asyncio.CancelledError, Exception):
                    await task
            await self._fail_round(exc, rollback_state)
            return

        # Exactly-once assertion: roster size == unique trained ids.
        if self._roster_seen != roster_set:
            missing = sorted(roster_set - self._roster_seen)
            extra = sorted(self._roster_seen - roster_set)
            self._stats.message += f" [警告] 名单不一致 missing={missing} extra={extra}"

        try:
            await asyncio.to_thread(
                self._trace.record_round_finish,
                self._chain_id, self._stats.round_no,
                len(self._stats.trained_ids), self._stats.update_steps,
                self._classifier_state(),
            )
        except TraceWriteError as exc:
            await self._fail_round(exc, rollback_state)
            return

        self._stats.status = "finished"
        self._stats.finished_at = time.time()
        self._stats.message = (
            f"第 {self._stats.round_no} 轮完成：训练 {len(self._stats.trained_ids)} 个样本，"
            f"更新 {self._stats.update_steps} 步，读文件 {self._stats.file_reads} 次，"
            f"溯源记录已齐全（链 {self._chain_id}）。"
        )

    async def _fail_round(self, exc: BaseException,
                          rollback_state: ClassifierState) -> None:
        reason = str(exc) or repr(exc)
        # Remove every provenance row of this round; the round must not enter
        # any traceability result.
        with contextlib.suppress(Exception):
            await asyncio.to_thread(
                self._trace.rollback_round,
                self._chain_id, self._stats.round_no,
            )
        # Model state returns to the round-start weights/bias/steps.
        self._classifier.restore(
            rollback_state.weights, rollback_state.bias,
            rollback_state.update_steps,
        )
        self._stats.status = "failed"
        self._stats.fail_reason = reason
        self._stats.finished_at = time.time()
        self._stats.message = (
            f"第 {self._stats.round_no} 轮溯源写入失败，本轮不进溯源结果。"
            f"已算批数 {self._stats.update_steps}，失败原因：{reason}。"
            f"模型已回滚到本轮开轮前状态。"
        )

    async def _reader(self, path: str, queue: asyncio.Queue,
                      roster_set: set[int]) -> None:
        """Read one shard file in a worker thread, enqueue roster rows only."""
        try:
            read: ShardRead = await asyncio.to_thread(
                read_shard, path, self._config.read_delay
            )
            self._stats.file_reads += 1
            # Register the exact CSV content version consumed by this round.
            await asyncio.to_thread(
                self._trace.record_round_file,
                self._chain_id, self._stats.round_no,
                read.file_name, read.sha256,
            )
            for sample in read.samples:
                if sample.sample_id not in roster_set:
                    continue
                # Backpressure: the bounded queue caps total prefetched rows at
                # one batch across both readers.
                await queue.put(sample)
        except Exception as exc:  # surface read/write failures to the trainer
            self._reader_error = exc
            await queue.put(_READER_ERROR)
            return
        await queue.put(_SHARD_DONE)

    async def _trainer(self, queue: asyncio.Queue, n_readers: int,
                       start_mono: float) -> None:
        import numpy as np

        done_readers = 0
        batch: list[Sample] = []
        first_batch_timed = False

        while done_readers < n_readers or not queue.empty() or batch:
            item = await queue.get()
            if item is _READER_ERROR:
                raise self._reader_error or TraceWriteError("reader failed")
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

            # Only samples that completed a model update are registered.
            batch_no = self._stats.update_steps
            if self._config.trace_fail_batch == batch_no:
                raise TraceWriteError(
                    f"模拟写入失败：第 {batch_no} 批溯源记录无法落盘"
                )
            rows = [
                (s.sample_id, s.source_file, s.source_sha256) for s in batch
            ]
            await asyncio.to_thread(
                self._trace.record_batch,
                self._chain_id, self._stats.round_no, batch_no, rows,
            )
            batch = []
