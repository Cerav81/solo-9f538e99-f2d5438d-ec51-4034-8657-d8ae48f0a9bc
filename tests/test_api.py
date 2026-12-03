"""HTTP-level tests against the FastAPI app (no network sockets)."""

from __future__ import annotations

import time

import pytest
from fastapi.testclient import TestClient

from app.main import app


def _wait_finished(client: TestClient, timeout: float = 30.0) -> dict:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        state = client.get("/api/state").json()
        if not state["running"]:
            return state
        time.sleep(0.05)
    raise AssertionError("round did not finish in time")


@pytest.fixture()
def client() -> TestClient:
    # The app holds a singleton manager; reset marks/model/rounds per test.
    with TestClient(app) as c:
        c.post("/api/reset")
        yield c


def test_index_page_served(client: TestClient) -> None:
    res = client.get("/")
    assert res.status_code == 200
    assert "工件缺陷模型训练台" in res.text


def test_state_lists_all_48_samples(client: TestClient) -> None:
    res = client.get("/api/state").json()
    assert res["all_sample_ids"] == list(range(48))
    assert res["round"]["status"] == "idle"
    assert res["running"] is False


def test_full_round_flow_via_http() -> None:
    with TestClient(app) as client:
        client.post("/api/reset")
        cfg = client.put("/api/config", json={
            "batch_size": 8, "read_delay": 0, "train_delay": 0}).json()
        assert cfg["batch_size"] == 8

        res = client.post("/api/train/start")
        assert res.status_code == 200
        state = _wait_finished(client)
        assert state["round"]["status"] == "finished"
        assert sorted(state["round"]["trained_ids"]) == list(range(48))
        assert state["round"]["file_reads"] == 2
        assert state["round"]["update_steps"] == 6
        assert state["classifier"]["update_steps"] == 6


def test_mark_unmark_and_empty_roster(client: TestClient) -> None:
    res = client.post("/api/mark", json={"ids": [1, 2, 3]}).json()
    assert res["marked_ids"] == [1, 2, 3]
    # Unknown id is a 404.
    assert client.post("/api/mark", json={"ids": [999]}).status_code == 404
    client.post("/api/unmark", json={"ids": [2]})
    assert client.get("/api/state").json()["marked_ids"] == [1, 3]

    client.post("/api/mark", json={"ids": [i for i in range(48) if i not in (1, 3)]})
    res = client.post("/api/train/start").json()
    assert res["round"]["status"] == "empty"
    assert "名单为空" in res["round"]["message"]


def test_marking_mid_round_does_not_change_it() -> None:
    with TestClient(app) as client:
        client.post("/api/reset")
        client.put("/api/config", json={"batch_size": 4, "read_delay": 0.1, "train_delay": 0.1})
        client.post("/api/train/start")
        # Mark while round 1 is still reading/training; it must not perturb it.
        time.sleep(0.05)
        client.post("/api/mark", json={"ids": [7]})
        state = _wait_finished(client)
        all_ids = state["all_sample_ids"]
        assert sorted(state["round"]["trained_ids"]) == all_ids
        steps_after_round_1 = state["classifier"]["update_steps"]

        client.post("/api/train/start")
        state = _wait_finished(client)
        assert 7 not in state["round"]["trained_ids"]
        assert len(state["round"]["trained_ids"]) == len(all_ids) - 1
        # Cumulative steps keep growing: weights were carried across rounds.
        assert state["classifier"]["update_steps"] > steps_after_round_1
        assert state["classifier"]["update_steps"] > state["round"]["update_steps"]


def test_invalid_config_rejected(client: TestClient) -> None:
    res = client.put("/api/config", json={"batch_size": 0})
    assert res.status_code == 422  # pydantic ge=1
