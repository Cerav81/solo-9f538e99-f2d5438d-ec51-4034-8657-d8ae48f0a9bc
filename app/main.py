"""FastAPI application: workpiece-defect training console."""

from __future__ import annotations

import os

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel, Field

from .training import TrainingManager

app = FastAPI(title="工件缺陷模型训练台", version="2.0.0")
manager = TrainingManager()

STATIC_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "static")


class IdList(BaseModel):
    ids: list[int] = Field(default_factory=list)


class ConfigPayload(BaseModel):
    batch_size: int | None = Field(default=None, ge=1)
    read_delay: float | None = Field(default=None, ge=0)
    train_delay: float | None = Field(default=None, ge=0)
    trace_fail_batch: int | None = Field(default=None, ge=1)


@app.get("/")
async def index() -> FileResponse:
    return FileResponse(os.path.join(STATIC_DIR, "index.html"))


@app.get("/api/state")
async def state() -> dict:
    return manager.get_state()


@app.post("/api/train/start")
async def start_round() -> dict:
    try:
        stats = await manager.start_round()
    except RuntimeError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    return manager.get_state() | {"round_snapshot": {
        "round_no": stats.round_no,
        "status": stats.status,
        "message": stats.message,
        "roster_size": len(stats.roster),
    }}


@app.post("/api/mark")
async def mark(payload: IdList) -> dict:
    try:
        return manager.mark_samples(payload.ids)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.post("/api/unmark")
async def unmark(payload: IdList) -> dict:
    return manager.unmark_samples(payload.ids)


@app.put("/api/config")
async def set_config(payload: ConfigPayload) -> dict:
    try:
        return manager.update_config(
            payload.batch_size, payload.read_delay, payload.train_delay,
            payload.trace_fail_batch,
        )
    except (RuntimeError, ValueError) as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc


@app.post("/api/config/clear-fail-injection")
async def clear_fail_injection() -> dict:
    manager.clear_trace_fail_injection()
    return manager.get_state()["config"]


@app.post("/api/reset")
async def reset() -> dict:
    try:
        manager.reset()
    except RuntimeError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    return manager.get_state()


# ------------------------------------------------------------- provenance API
@app.get("/api/trace/csv-versions")
async def csv_versions() -> dict:
    return {"versions": manager.trace.csv_versions()}


@app.get("/api/trace/chains")
async def chains() -> dict:
    return {"chains": manager.trace.list_chains()}


@app.get("/api/trace/sample")
async def trace_sample(
    sample_id: int = Query(..., ge=0),
    sha256: str = Query(..., min_length=1),
) -> dict:
    """Rounds directly using (workpiece id, CSV version) vs inheritance-only."""
    try:
        return manager.trace.trace_sample(sample_id, sha256)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.exception_handler(Exception)
async def unhandled(_request, exc: Exception) -> JSONResponse:  # pragma: no cover
    return JSONResponse(status_code=500, content={"detail": repr(exc)})
