"""SQLite experiment tracking with JSON/CSV export."""

from __future__ import annotations

import csv
import io
import json
import os
import sqlite3
import threading
import time
import uuid


class ExperimentStore:
    def __init__(self, db_path: str):
        os.makedirs(os.path.dirname(os.path.abspath(db_path)), exist_ok=True)
        self.db_path = db_path
        self._lock = threading.Lock()
        with self._connect() as conn:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS experiments (
                    run_id TEXT PRIMARY KEY,
                    agent TEXT, seed INTEGER, config TEXT, metrics TEXT,
                    evaluation TEXT, artifact TEXT, env_version TEXT,
                    status TEXT, created_at REAL, duration_s REAL
                )""")

    def _connect(self):
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn

    def create_run(self, agent: str, seed: int, config: dict,
                   env_version: str = "warehouse-v1") -> str:
        run_id = uuid.uuid4().hex[:12]
        with self._lock, self._connect() as conn:
            conn.execute(
                "INSERT INTO experiments VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                (run_id, agent, seed, json.dumps(config), "{}", "{}",
                 None, env_version, "running", time.time(), None))
        return run_id

    def finish_run(self, run_id: str, metrics: dict, evaluation: dict,
                   artifact: str | None, duration_s: float,
                   status: str = "completed"):
        with self._lock, self._connect() as conn:
            conn.execute(
                "UPDATE experiments SET metrics=?, evaluation=?, artifact=?, "
                "status=?, duration_s=? WHERE run_id=?",
                (json.dumps(metrics), json.dumps(evaluation), artifact,
                 status, duration_s, run_id))

    def list_runs(self) -> list[dict]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM experiments ORDER BY created_at DESC").fetchall()
        return [self._row(r) for r in rows]

    def get_run(self, run_id: str) -> dict | None:
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM experiments WHERE run_id=?",
                               (run_id,)).fetchone()
        return self._row(row) if row else None

    @staticmethod
    def _row(row) -> dict:
        out = dict(row)
        for key in ("config", "metrics", "evaluation"):
            try:
                out[key] = json.loads(out[key] or "{}")
            except json.JSONDecodeError:
                out[key] = {}
        return out

    def export_json(self) -> str:
        return json.dumps(self.list_runs(), indent=2)

    def export_csv(self) -> str:
        runs = self.list_runs()
        buf = io.StringIO()
        fields = ["run_id", "agent", "seed", "status", "duration_s",
                  "success_rate", "mean_steps", "mean_collisions"]
        writer = csv.DictWriter(buf, fieldnames=fields)
        writer.writeheader()
        for run in runs:
            ev = run.get("evaluation") or {}
            writer.writerow({
                "run_id": run["run_id"], "agent": run["agent"],
                "seed": run["seed"], "status": run["status"],
                "duration_s": run["duration_s"],
                "success_rate": ev.get("success_rate"),
                "mean_steps": ev.get("mean_steps"),
                "mean_collisions": ev.get("mean_collisions")})
        return buf.getvalue()
