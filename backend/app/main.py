"""Warehouse Intelligence Platform backend (FastAPI).

Wraps the original Python/Gymnasium engine. Simulation rules stay in
warehouse_env.py; this service only creates sessions, steps them, runs
training/evaluation jobs, and streams events. No arbitrary filesystem paths
or code execution are exposed; model selection is by registry id only.

Run from the repository root:
  PYTHONPATH=.:backend KERAS_BACKEND=jax \
    .venv/bin/uvicorn app.main:app --app-dir backend --port 8000
"""

from __future__ import annotations

import asyncio
import json
import os
import sys
import threading
import time
import uuid

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__))))
for path in (ROOT, os.path.join(ROOT, "backend")):
    if path not in sys.path:
        sys.path.insert(0, path)
os.environ.setdefault("KERAS_BACKEND", "tensorflow")

from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import PlainTextResponse
from pydantic import BaseModel, Field

from warehouse_env import LargeWarehouseEnv, enhanced_features

from .experiments.store import ExperimentStore
from .rl.domain import evaluate_on_suite
from .rl.planners import astar_path, bfs_path, delivery_plan
from .services.registry import ModelRegistry
from .services.simulation import SimulationSession
from .training.runner import TrainConfig, TrainingJob

app = FastAPI(title="Warehouse Intelligence Platform", version="1.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_methods=["*"], allow_headers=["*"])

registry = ModelRegistry(ROOT)
store = ExperimentStore(os.path.join(ROOT, "results", "experiments.db"))
sessions: dict[str, SimulationSession] = {}
jobs: dict[str, TrainingJob] = {}
evaluations: dict[str, dict] = {}
ws_clients: dict[str, set[WebSocket]] = {}


# --------------------------------------------------------------------------
# Schemas
# --------------------------------------------------------------------------
class SimulationCreate(BaseModel):
    model_id: str = "dqn-original"
    warehouse: str = Field(default="large", pattern="^(small|large)$")
    layout_seed: int = 336
    size: int = Field(default=10, ge=5, le=14)
    n_shelves: int = Field(default=15, ge=0, le=40)
    safety: bool = False
    seed: int | None = None
    pickup: list[int] | None = None
    drop: list[int] | None = None
    robot: list[int] | None = None
    battery: float | None = Field(default=None, gt=0, le=1)


class SimulationReset(BaseModel):
    seed: int | None = None
    pickup: list[int] | None = None
    drop: list[int] | None = None
    robot: list[int] | None = None
    battery: float | None = Field(default=None, gt=0, le=1)
    carrying: bool | None = None


class TrainingStart(BaseModel):
    seed: int = 336
    episodes: int = Field(default=3000, ge=10, le=20000)
    domain_randomization: bool = True
    resume_from: str | None = None   # run_id whose checkpoint to resume


class EvaluationStart(BaseModel):
    model_id: str = "dqn-original"
    suite: str = Field(default="test",
                       pattern="^(original|validation|test)$")


def _session(session_id: str) -> SimulationSession:
    if session_id not in sessions:
        raise HTTPException(404, f"unknown simulation {session_id}")
    return sessions[session_id]


async def _broadcast(session_id: str, event: str, payload: dict):
    message = json.dumps({"event": event, "data": payload})
    for ws in list(ws_clients.get(session_id, set())):
        try:
            await ws.send_text(message)
        except Exception:
            ws_clients[session_id].discard(ws)


# --------------------------------------------------------------------------
# Health / models / analytics
# --------------------------------------------------------------------------
@app.get("/api/health")
def health():
    return {"status": "ok", "service": "warehouse-intelligence",
            "models": len(registry.list_models()),
            "active_sessions": len(sessions),
            "active_jobs": sum(1 for j in jobs.values()
                               if j.status == "running")}


@app.get("/api/models")
def list_models():
    registry.__init__(ROOT)   # refresh measured metrics from results files
    return {"models": registry.list_models()}


@app.get("/api/models/{model_id}")
def get_model(model_id: str):
    for model in registry.list_models():
        if model["id"] == model_id:
            try:
                model = {**model,
                          **registry.get_agent(model_id).get_metadata()}
            except Exception as exc:
                model = {**model, "load_error": str(exc)}
            return model
    raise HTTPException(404, f"unknown model {model_id}")


@app.get("/api/analytics/summary")
def analytics_summary():
    registry.__init__(ROOT)
    return {"historical": registry.results,
            "advanced": {k: v for k, v in registry.advanced.items()
                         if k != "history"},
            "models": registry.list_models()}


@app.get("/api/path-planning/compare")
def path_planning_compare(layout_seed: int = 336, seed: int = 50000):
    """BFS vs A* vs learned agents on the identical layout/task."""
    env = LargeWarehouseEnv(layout_seed=layout_seed)
    obs, info = env.reset(seed=seed)
    out = {"layout_seed": layout_seed, "seed": seed,
           "robot": list(info["robot"]), "pickup": list(info["pickup"]),
           "drop": list(info["drop"]),
           "shelves": [list(s) for s in sorted(env.shelves)],
           "charger": list(env.charger_cell), "planners": {}}
    for name, planner in (("bfs", bfs_path), ("astar", astar_path)):
        start = time.perf_counter()
        cells, actions = delivery_plan(env, info["robot"], info["pickup"],
                                       info["drop"], planner=planner)
        out["planners"][name] = {
            "path": [list(c) for c in cells] if cells else None,
            "steps": len(cells) - 1 if cells else None,
            "planning_ms": (time.perf_counter() - start) * 1000}
    for model_id in ("dqn-original", "double-dqn", "advanced", "random"):
        try:
            agent = registry.get_agent(model_id)
        except Exception:
            continue
        sim_env = LargeWarehouseEnv(layout_seed=layout_seed)
        obs, _ = sim_env.reset(seed=seed)
        path, done = [list(sim_env.robot)], False
        start = time.perf_counter()
        while not done:
            action = agent.select_action(enhanced_features(obs, sim_env))
            obs, _, terminated, truncated, info2 = sim_env.step(action)
            path.append(list(sim_env.robot))
            done = terminated or truncated
        out["planners"][model_id] = {
            "path": path, "steps": info2["steps"],
            "delivered": info2["delivered"],
            "collisions": info2["collisions"],
            "battery_remaining": info2["battery"],
            "execution_ms": (time.perf_counter() - start) * 1000}
    return out


# --------------------------------------------------------------------------
# Simulation sessions
# --------------------------------------------------------------------------
@app.post("/api/simulation/create")
def simulation_create(body: SimulationCreate):
    try:
        session = SimulationSession(
            registry, model_id=body.model_id, warehouse=body.warehouse,
            layout_seed=body.layout_seed, size=body.size,
            n_shelves=body.n_shelves, safety=body.safety)
        snap = session.reset(seed=body.seed, options={
            "pickup": body.pickup, "drop": body.drop, "robot": body.robot,
            "battery": body.battery})
    except KeyError as exc:
        raise HTTPException(404, str(exc))
    except ValueError as exc:
        raise HTTPException(422, str(exc))
    sessions[session.id] = session
    return snap


@app.post("/api/simulation/{session_id}/reset")
def simulation_reset(session_id: str, body: SimulationReset):
    session = _session(session_id)
    try:
        return session.reset(seed=body.seed, options=body.model_dump())
    except ValueError as exc:
        raise HTTPException(422, str(exc))


@app.post("/api/simulation/{session_id}/step")
async def simulation_step(session_id: str):
    session = _session(session_id)
    snap = session.step()
    event = {"pickup": "simulation.pickup",
             "delivered": "simulation.delivery",
             "collision": "simulation.collision",
             "charged": "simulation.charging",
             "battery_empty": "simulation.failed"}.get(
                 snap["event"], "simulation.step")
    await _broadcast(session_id, event, snap)
    return snap


@app.post("/api/simulation/{session_id}/play")
async def simulation_play(session_id: str, speed: float = 4.0):
    session = _session(session_id)
    session.playing = True

    async def _play():
        while session.playing and not session.done:
            snap = session.step()
            await _broadcast(session_id, "simulation.step", snap)
            await asyncio.sleep(1.0 / max(0.5, min(speed, 30.0)))
        session.playing = False

    asyncio.create_task(_play())
    return {"id": session_id, "playing": True}


@app.post("/api/simulation/{session_id}/pause")
def simulation_pause(session_id: str):
    session = _session(session_id)
    session.playing = False
    return {"id": session_id, "playing": False}


@app.post("/api/simulation/{session_id}/stop")
def simulation_stop(session_id: str):
    session = _session(session_id)
    session.playing = False
    snap = session.reset()
    return snap


@app.websocket("/api/simulation/{session_id}/ws")
async def simulation_ws(websocket: WebSocket, session_id: str):
    await websocket.accept()
    ws_clients.setdefault(session_id, set()).add(websocket)
    try:
        if session_id in sessions:
            await websocket.send_text(json.dumps({
                "event": "simulation.started",
                "data": sessions[session_id].snapshot()}))
        while True:
            await websocket.receive_text()   # keep-alive pings from client
    except WebSocketDisconnect:
        ws_clients.get(session_id, set()).discard(websocket)


# --------------------------------------------------------------------------
# Training jobs
# --------------------------------------------------------------------------
@app.post("/api/training/start")
def training_start(body: TrainingStart):
    if any(j.status == "running" for j in jobs.values()):
        raise HTTPException(409, "a training job is already running")
    config = TrainConfig(seed=body.seed, episodes=body.episodes,
                         domain_randomization=body.domain_randomization)
    run_id = store.create_run("Dueling Double DQN + PER + N-step",
                              body.seed, config.to_dict())
    checkpoint_dir = os.path.join(ROOT, "results", "training_jobs", run_id)
    if body.resume_from:
        checkpoint_dir = os.path.join(ROOT, "results", "training_jobs",
                                      body.resume_from)
        if not os.path.exists(os.path.join(checkpoint_dir, "state.json")):
            raise HTTPException(404, "no checkpoint for that run")
    job = TrainingJob(config, checkpoint_dir, store=store, run_id=run_id)
    jobs[run_id] = job
    job.start(resume=bool(body.resume_from))
    return {"run_id": run_id, "status": job.status}


def _job(run_id: str) -> TrainingJob:
    if run_id not in jobs:
        raise HTTPException(404, f"unknown training run {run_id}")
    return jobs[run_id]


@app.post("/api/training/{run_id}/pause")
def training_pause(run_id: str):
    job = _job(run_id)
    job.pause()
    return job.progress()


@app.post("/api/training/{run_id}/resume")
def training_resume(run_id: str):
    job = _job(run_id)
    job.resume()
    return job.progress()


@app.post("/api/training/{run_id}/cancel")
def training_cancel(run_id: str):
    job = _job(run_id)
    job.cancel()
    return job.progress()


@app.get("/api/training/{run_id}")
def training_status(run_id: str):
    job = _job(run_id)
    progress = job.progress()
    progress["history"] = {
        key: values[-500:] for key, values in job.history.items()}
    return progress


# --------------------------------------------------------------------------
# Experiments / evaluation
# --------------------------------------------------------------------------
@app.get("/api/experiments")
def list_experiments():
    return {"experiments": store.list_runs()}


@app.get("/api/experiments/export.json")
def export_experiments_json():
    return PlainTextResponse(store.export_json(),
                             media_type="application/json")


@app.get("/api/experiments/export.csv")
def export_experiments_csv():
    return PlainTextResponse(store.export_csv(), media_type="text/csv")


@app.get("/api/experiments/{run_id}")
def get_experiment(run_id: str):
    run = store.get_run(run_id)
    if not run:
        raise HTTPException(404, f"unknown experiment {run_id}")
    return run


@app.post("/api/evaluation/start")
def evaluation_start(body: EvaluationStart):
    try:
        agent = registry.get_agent(body.model_id)
    except KeyError as exc:
        raise HTTPException(404, str(exc))
    evaluation_id = uuid.uuid4().hex[:12]
    evaluations[evaluation_id] = {"id": evaluation_id, "status": "running",
                                  "model_id": body.model_id,
                                  "suite": body.suite}

    def _run():
        try:
            result = evaluate_on_suite(
                lambda s, e: agent.select_action(s), body.suite,
                enhanced_features)
            evaluations[evaluation_id].update(
                {"status": "completed", "result": result})
        except Exception as exc:
            evaluations[evaluation_id].update(
                {"status": "failed", "error": str(exc)})

    threading.Thread(target=_run, daemon=True).start()
    return evaluations[evaluation_id]


@app.get("/api/evaluation/{evaluation_id}")
def evaluation_status(evaluation_id: str):
    if evaluation_id not in evaluations:
        raise HTTPException(404, f"unknown evaluation {evaluation_id}")
    return evaluations[evaluation_id]
