"""Platform tests: planners, safety, PER, dueling agent, domain
randomization, experiment store, checkpoint resume, and the API.

Run from repo root:
  PYTHONPATH=.:backend KERAS_BACKEND=jax .venv/bin/python -m pytest backend/tests -q
"""

import os
import random
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
os.environ.setdefault("KERAS_BACKEND", "jax")

import numpy as np
import pytest

from warehouse_env import LargeWarehouseEnv, enhanced_features


def test_bfs_astar_agree():
    from app.rl.planners import astar_path, bfs_path
    env = LargeWarehouseEnv(layout_seed=336)
    _, info = env.reset(seed=50000)
    bfs = bfs_path(env, info["robot"], info["pickup"])
    astar = astar_path(env, info["robot"], info["pickup"])
    assert bfs and astar and len(bfs) == len(astar)


def test_safety_layer_vetoes_collision():
    from app.rl.planners import SafetyLayer
    env = LargeWarehouseEnv(layout_seed=336)
    env.reset(seed=1)
    safety = SafetyLayer()
    action, intervened = safety.safe_action(
        env, (0, 0), 0, np.array([9.0, 1.0, 9.0, 2.0]))  # up = wall
    assert intervened and action in (1, 3)


def test_prioritized_replay_sampling():
    from app.rl.advanced import PrioritizedReplay
    buffer = PrioritizedReplay(capacity=100)
    for i in range(50):
        buffer.add((np.zeros(21, dtype=np.float32), i % 4, -1.0,
                    np.zeros(21, dtype=np.float32), False, 0.97))
    indices, weights, batch = buffer.sample(16, random.Random(0))
    assert len(batch) == 16 and weights.max() <= 1.0
    buffer.update_priorities(indices, np.ones(16))
    assert buffer.tree.total > 0


def test_dueling_agent_learns_and_reloads(tmp_path):
    from app.rl.advanced import AdvancedAgent
    agent = AdvancedAgent(seed=336)
    env = LargeWarehouseEnv(layout_seed=336)
    obs, _ = env.reset(seed=1)
    state = enhanced_features(obs, env)
    assert agent.q_values(state).shape == (4,)
    for i in range(1200):
        agent.remember(state, i % 4, -1.0, state, i % 50 == 49)
    assert agent.learn(beta=0.5) is not None
    path = str(tmp_path / "adv.weights.h5")
    agent.save(path)
    loaded = AdvancedAgent.load(path)
    assert np.allclose(agent.q_values(state), loaded.q_values(state))


def test_nstep_episode_boundary_flush():
    from app.rl.advanced import AdvancedAgent
    agent = AdvancedAgent(seed=336, n_step=3)
    state = np.zeros(21, dtype=np.float32)
    agent.remember(state, 0, 1.0, state, False)
    agent.remember(state, 0, 20.0, state, True)   # terminal: flush all
    assert len(agent.buffer) == 2
    _, _, batch = agent.buffer.sample(2, random.Random(0))
    assert any(item[4] for item in batch)          # a done transition exists


def test_domain_randomization_layouts_valid():
    from app.rl.domain import make_random_env, random_start_options
    rng = np.random.default_rng(7)
    for _ in range(10):
        env = make_random_env(rng)
        options = random_start_options(env, rng)
        obs, info = env.reset(seed=3, options=options)
        assert info["pickup"] not in env.shelves
        assert info["drop"] not in env.shelves
        assert 0 < info["battery"] <= 1.0


def test_experiment_store_roundtrip(tmp_path):
    from app.experiments.store import ExperimentStore
    store = ExperimentStore(str(tmp_path / "exp.db"))
    run_id = store.create_run("agent", 336, {"episodes": 10})
    store.finish_run(run_id, {"m": 1}, {"success_rate": 0.9}, None, 1.5)
    run = store.get_run(run_id)
    assert run["status"] == "completed"
    assert run["evaluation"]["success_rate"] == 0.9
    assert "run_id" in store.export_csv()
    assert run_id in store.export_json()


def test_checkpoint_resume(tmp_path):
    from app.training.runner import TrainConfig, TrainingJob
    config = TrainConfig(seed=336, episodes=30,
                         checkpoint_every_episodes=1000)
    job = TrainingJob(config, str(tmp_path / "ckpt"))
    job.start()
    job.join(timeout=180)
    assert job.status == "completed", job.error
    assert os.path.exists(tmp_path / "ckpt" / "state.json")
    # Resume with a larger budget continues from the checkpoint.
    config2 = TrainConfig(seed=336, episodes=40,
                          checkpoint_every_episodes=1000)
    job2 = TrainingJob(config2, str(tmp_path / "ckpt"))
    job2.start(resume=True)
    job2.join(timeout=180)
    assert job2.status == "completed", job2.error
    assert job2.agent.episodes_done == 40


@pytest.fixture(scope="module")
def client():
    from fastapi.testclient import TestClient
    from app.main import app
    return TestClient(app)


def test_api_health_and_models(client):
    assert client.get("/api/health").json()["status"] == "ok"
    ids = [m["id"] for m in client.get("/api/models").json()["models"]]
    assert "dqn-original" in ids and "random" in ids


def test_api_simulation_flow_and_validation(client):
    snap = client.post("/api/simulation/create",
                       json={"model_id": "random", "seed": 50000}).json()
    assert snap["robot"] == [0, 0] and len(snap["q_values"]) == 4
    snap = client.post(f"/api/simulation/{snap['id']}/step").json()
    assert snap["steps"] == 1
    bad = client.post("/api/simulation/create",
                      json={"model_id": "random", "pickup": [0, 3]})
    assert bad.status_code == 422     # (0,3) is a shelf in layout 336
    assert client.post("/api/simulation/nope/step").status_code == 404


def test_api_path_planning(client):
    data = client.get("/api/path-planning/compare").json()
    assert data["planners"]["bfs"]["steps"] == \
        data["planners"]["astar"]["steps"]


def test_api_training_job_lifecycle(client):
    run = client.post("/api/training/start",
                      json={"episodes": 20, "seed": 336}).json()
    assert run["run_id"]
    status = client.get(f"/api/training/{run['run_id']}").json()
    assert status["total_episodes"] == 20
    client.post(f"/api/training/{run['run_id']}/cancel")
