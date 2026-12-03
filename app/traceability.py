"""SQLite-backed training provenance (溯源) store.

Persistence model
-----------------
* A **model chain** (``chains``) starts from initial weights (boot/reset) or
  from the last successful round of a previous chain (process restart).  Reset
  always starts a brand-new chain from the initial zero weights; old chains are
  kept in the local data volume and remain queryable.
* A **round row** (``rounds``) exists only while a round that performs model
  updates is running.  It is committed with ``status='finished'`` only when the
  full round — every batch's sample provenance included — was written.  If a
  provenance write fails, ``rollback_round`` removes every row of that round
  (round header, file versions, sample records), so a failed round never enters
  the traceability results.
* ``round_files`` records the SHA-256 of the exact bytes read from each shard
  in a round: the CSV version is defined by content hash, not file name.
* ``sample_records`` registers one row per sample that actually completed a
  model update ("只登记完成模型更新的样本"), carrying its source shard and the
  shard's content hash, so a quality engineer can look up which rounds directly
  used a given (workpiece id, CSV version) pair and which later rounds only
  inherited those weights.

All methods are synchronous SQLite calls; the async manager runs them through
``asyncio.to_thread``.  WAL mode plus a busy timeout allow the query API to read
committed rounds while another round is still being written.
"""

from __future__ import annotations

import json
import os
import sqlite3
import time
from dataclasses import dataclass

SCHEMA = """
CREATE TABLE IF NOT EXISTS chains (
    seq           INTEGER PRIMARY KEY AUTOINCREMENT,
    chain_id      TEXT UNIQUE NOT NULL,
    base_chain_id TEXT,
    origin        TEXT NOT NULL,
    started_at    REAL NOT NULL,
    init_weights  TEXT NOT NULL,
    init_bias     REAL NOT NULL,
    init_steps    INTEGER NOT NULL
);
CREATE TABLE IF NOT EXISTS rounds (
    chain_id      TEXT NOT NULL,
    round_no      INTEGER NOT NULL,
    status        TEXT NOT NULL,
    started_at    REAL NOT NULL,
    finished_at   REAL,
    roster_size   INTEGER NOT NULL,
    trained_count INTEGER NOT NULL DEFAULT 0,
    update_steps  INTEGER NOT NULL DEFAULT 0,
    cum_steps     INTEGER,
    weights_json  TEXT,
    bias          REAL,
    fail_reason   TEXT,
    PRIMARY KEY (chain_id, round_no)
);
CREATE TABLE IF NOT EXISTS round_files (
    rowid     INTEGER PRIMARY KEY AUTOINCREMENT,
    chain_id  TEXT NOT NULL,
    round_no  INTEGER NOT NULL,
    file_name TEXT NOT NULL,
    sha256    TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS sample_records (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    chain_id   TEXT NOT NULL,
    round_no   INTEGER NOT NULL,
    sample_id  INTEGER NOT NULL,
    batch_no   INTEGER NOT NULL,
    file_name  TEXT NOT NULL,
    file_sha256 TEXT NOT NULL,
    trained_at REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_rec_sample_version
    ON sample_records(sample_id, file_sha256);
CREATE INDEX IF NOT EXISTS idx_rec_round
    ON sample_records(chain_id, round_no);
CREATE INDEX IF NOT EXISTS idx_files_hash
    ON round_files(sha256);
"""


class TraceWriteError(RuntimeError):
    """Raised when a provenance record cannot be persisted (real or injected)."""


@dataclass(frozen=True)
class ClassifierState:
    weights: list[float]
    bias: float
    update_steps: int


def default_db_path() -> str:
    env = os.environ.get("TRACE_DB_PATH")
    if env:
        return env
    here = os.path.dirname(os.path.abspath(__file__))
    return os.path.normpath(os.path.join(here, "..", "data", "traceability.db"))


class TraceabilityStore:
    def __init__(self, db_path: str | None = None) -> None:
        self.db_path = db_path or default_db_path()
        parent = os.path.dirname(os.path.abspath(self.db_path))
        os.makedirs(parent, exist_ok=True)
        with self._connect() as conn:
            conn.executescript(SCHEMA)

    # ------------------------------------------------------------- plumbing
    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path, timeout=5.0, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA busy_timeout=5000")
        return conn

    # ---------------------------------------------------------------- chains
    def begin_chain(self, base_chain_id: str | None, origin: str,
                    state: ClassifierState) -> str:
        """Open a new model chain and return its id (``chain-1``, ...)."""
        with self._connect() as conn:
            next_seq = conn.execute(
                "SELECT COALESCE(MAX(seq), 0) + 1 FROM chains"
            ).fetchone()[0]
            chain_id = f"chain-{next_seq}"
            conn.execute(
                "INSERT INTO chains (chain_id, base_chain_id, origin, started_at,"
                " init_weights, init_bias, init_steps) VALUES (?, ?, ?, ?, ?, ?, ?)",
                (chain_id, base_chain_id, origin, time.time(),
                 json.dumps(state.weights), state.bias, state.update_steps),
            )
            return chain_id

    def list_chains(self) -> list[dict]:
        with self._connect() as conn:
            chains = [dict(r) for r in conn.execute(
                "SELECT chain_id, base_chain_id, origin, started_at, "
                "init_bias, init_steps FROM chains ORDER BY seq"
            )]
            for chain in chains:
                chain["rounds"] = [
                    dict(r) for r in conn.execute(
                        "SELECT round_no, status, trained_count, update_steps, "
                        "cum_steps, finished_at FROM rounds "
                        "WHERE chain_id = ? ORDER BY round_no",
                        (chain["chain_id"],),
                    )
                ]
            return chains

    def latest_success(self) -> dict | None:
        """Most recent fully-traced successful round (used on restart)."""
        with self._connect() as conn:
            row = conn.execute(
                "SELECT chain_id, round_no, weights_json, bias, cum_steps "
                "FROM rounds WHERE status = 'finished' "
                "ORDER BY finished_at DESC, rowid DESC LIMIT 1"
            ).fetchone()
            if row is None:
                return None
            return {
                "chain_id": row["chain_id"],
                "round_no": row["round_no"],
                "weights": json.loads(row["weights_json"]),
                "bias": row["bias"],
                "update_steps": row["cum_steps"],
            }

    # ---------------------------------------------------------------- rounds
    def record_round_start(self, chain_id: str, round_no: int,
                           roster_size: int) -> None:
        with self._connect() as conn:
            conn.execute(
                "INSERT INTO rounds (chain_id, round_no, status, started_at,"
                " roster_size) VALUES (?, ?, 'running', ?, ?)",
                (chain_id, round_no, time.time(), roster_size),
            )

    def record_round_file(self, chain_id: str, round_no: int,
                          file_name: str, sha256: str) -> None:
        with self._connect() as conn:
            conn.execute(
                "INSERT INTO round_files (chain_id, round_no, file_name, sha256)"
                " VALUES (?, ?, ?, ?)",
                (chain_id, round_no, file_name, sha256),
            )

    def record_batch(self, chain_id: str, round_no: int, batch_no: int,
                     rows: list[tuple[int, str, str]]) -> None:
        """Persist provenance for one trained batch.

        ``rows`` holds ``(sample_id, file_name, file_sha256)`` triples.  A real
        SQLite error is normalised to :class:`TraceWriteError` so the manager's
        failure path has one exception type to handle.
        """
        now = time.time()
        try:
            with self._connect() as conn:
                conn.executemany(
                    "INSERT INTO sample_records (chain_id, round_no, sample_id,"
                    " batch_no, file_name, file_sha256, trained_at)"
                    " VALUES (?, ?, ?, ?, ?, ?, ?)",
                    [(chain_id, round_no, sid, batch_no, fname, digest, now)
                     for sid, fname, digest in rows],
                )
        except sqlite3.Error as exc:  # pragma: no cover - exercised via injection
            raise TraceWriteError(f"sample_records 写入失败: {exc}") from exc

    def record_round_finish(self, chain_id: str, round_no: int,
                            trained_count: int, update_steps: int,
                            state: ClassifierState) -> None:
        with self._connect() as conn:
            conn.execute(
                "UPDATE rounds SET status='finished', finished_at=?, "
                "trained_count=?, update_steps=?, cum_steps=?, weights_json=?,"
                " bias=? WHERE chain_id=? AND round_no=?",
                (time.time(), trained_count, update_steps, state.update_steps,
                 json.dumps(state.weights), state.bias, chain_id, round_no),
            )

    def rollback_round(self, chain_id: str, round_no: int) -> None:
        """Drop every trace row of a round whose provenance write failed."""
        with self._connect() as conn:
            conn.execute(
                "DELETE FROM sample_records WHERE chain_id=? AND round_no=?",
                (chain_id, round_no),
            )
            conn.execute(
                "DELETE FROM round_files WHERE chain_id=? AND round_no=?",
                (chain_id, round_no),
            )
            conn.execute(
                "DELETE FROM rounds WHERE chain_id=? AND round_no=?",
                (chain_id, round_no),
            )

    # ------------------------------------------------------------- queries
    def csv_versions(self) -> list[dict]:
        """Distinct CSV content versions ever read by a successful round."""
        sql = (
            "SELECT f.file_name AS file_name, f.sha256 AS sha256, "
            "f.chain_id AS chain_id, f.round_no AS round_no "
            "FROM round_files f JOIN rounds r "
            "ON r.chain_id = f.chain_id AND r.round_no = f.round_no "
            "WHERE r.status = 'finished' "
            "AND f.rowid IN ("
            "  SELECT MIN(rowid) FROM round_files GROUP BY file_name, sha256"
            ") ORDER BY f.file_name, f.rowid"
        )
        with self._connect() as conn:
            return [dict(r) for r in conn.execute(sql)]

    def _direct_rounds(self, conn: sqlite3.Connection, sample_id: int,
                       sha256: str) -> list[dict]:
        """Rounds that actually trained this sample from this CSV version.

        Joined to ``rounds`` with ``status='finished'`` so a still-running
        round's partial rows never leak into query results.
        """
        rows = conn.execute(
            "SELECT sr.chain_id AS chain_id, sr.round_no AS round_no, "
            "sr.file_name AS file_name, sr.trained_at AS trained_at "
            "FROM sample_records sr JOIN rounds r "
            "ON r.chain_id = sr.chain_id AND r.round_no = sr.round_no "
            "WHERE sr.sample_id=? AND sr.file_sha256=? AND r.status='finished' "
            "ORDER BY sr.chain_id, sr.round_no",
            (sample_id, sha256),
        ).fetchall()
        return [dict(r) for r in rows]

    def trace_sample(self, sample_id: int, sha256: str) -> dict:
        """Return direct-use and inheritance-only rounds for one workpiece.

        * ``direct``: rounds whose own sample records match the (id, version).
        * ``inherited``: later successful rounds in the same chain after the
          first direct round, plus every round in descendant chains opened on
          restart (``base_chain_id`` link).  Reset-opened chains have no base
          and therefore inherit nothing.
        """
        with self._connect() as conn:
            direct = self._direct_rounds(conn, sample_id, sha256)
            direct_pairs = {(d["chain_id"], d["round_no"]) for d in direct}
            first_direct: dict[str, int] = {}
            for d in direct:
                first_direct[d["chain_id"]] = min(
                    first_direct.get(d["chain_id"], d["round_no"]), d["round_no"]
                )

            # Walk the base_chain_id graph: descendant chains started on restart
            # carry weights that trace back to the direct-use rounds.
            inherited: set[tuple[str, int]] = set()
            bases = list(first_direct)
            seen_chains: set[str] = set()
            while bases:
                base = bases.pop()
                children = [r["chain_id"] for r in conn.execute(
                    "SELECT chain_id FROM chains WHERE base_chain_id=?", (base,)
                )]
                for child in children:
                    if child in seen_chains:
                        continue
                    seen_chains.add(child)
                    bases.append(child)

            all_finished = conn.execute(
                "SELECT chain_id, round_no FROM rounds WHERE status='finished'"
            ).fetchall()
            for row in all_finished:
                pair = (row["chain_id"], row["round_no"])
                if pair in direct_pairs:
                    continue
                chain_id, round_no = pair
                if chain_id in first_direct and round_no > first_direct[chain_id]:
                    inherited.add(pair)
                elif chain_id in seen_chains:
                    inherited.add(pair)

            return {
                "sample_id": sample_id,
                "sha256": sha256,
                "direct": direct,
                "inherited": [
                    {"chain_id": c, "round_no": n}
                    for c, n in sorted(inherited)
                ],
            }
