"""Shared pytest fixtures.

Each test gets an isolated traceability database (``TRACE_DB_PATH``) so the
app-wide singleton manager never writes provenance into the repository's
``data/`` directory and tests never see each other's chains/rounds.
"""

from __future__ import annotations

import pytest

from app.main import manager
from app.traceability import TraceabilityStore


@pytest.fixture(autouse=True)
def isolated_trace_db(tmp_path, monkeypatch):
    db_path = tmp_path / "traceability.db"
    monkeypatch.setenv("TRACE_DB_PATH", str(db_path))
    store = TraceabilityStore(str(db_path))
    manager.replace_trace(store)
    yield
    manager.clear_trace_fail_injection()
