# Demo Guide

## Start everything (from repo root)

```bash
pip install -r requirements.txt
.venv/bin/pip install -r backend/requirements.txt
PYTHONPATH=.:backend KERAS_BACKEND=jax \
  .venv/bin/uvicorn app.main:app --app-dir backend --port 8000
cd frontend && npm install && npm run dev   # http://localhost:5173
```

Without TensorFlow, `KERAS_BACKEND=jax` runs the same Keras code on JAX.

## Guided demonstration (Warehouse Simulator page)

1. **Normal delivery** — original layout (seed 336), DQN agent, press Play.
   Point out Q-values, battery, planned (blue) vs executed (green) path.
2. **Move pickup / drop** — click a cell; the same model handles new cells
   because positions are network inputs.
3. **Changed layout** — unseen layout seed; compare original DQN vs
   Advanced agent on the same layout.
4. **Low battery** — starts at 30%; watch battery-feasibility readout.
5. **Difficult warehouse** — 20 shelves.
6. **Safety layer** — enable it and note interventions are counted, not hidden.
7. **Path Planning page** — BFS/A* optimum vs learned paths, same task.
8. **Analytics page** — identical-suite comparison table + exports.

Terminal alternative: `python demo_live.py --episodes 3` and
`python demo_live.py --pickup 8 1 --drop 1 8`.

This is a simulation. No claim of physical-robot or real-warehouse readiness
is made; see LIMITATIONS.md.

The dashboard uses a clean white enterprise interface; the demo GIF uses the same palette.
