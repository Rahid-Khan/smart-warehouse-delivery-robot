# Limitations & Future Work

## Honest limitations

- **Simulation only.** Perfect grid world, exact position knowledge, no
  sensor noise, no moving people/forklifts, one parcel, one robot, linear
  battery, collisions cost only reward. Not deployable on a physical robot.
- **Layout generalization is improved, not solved.** Domain randomization
  trains across layouts, but shelf density/size ranges are still bounded,
  and dynamic obstacles mid-episode are only handled by replanning/safety,
  not learned behaviour.
- **Single advanced-agent seed.** The controlled comparison uses seed 336 at
  the same 3,000-episode budget as each original run; multi-seed advanced
  runs would tighten confidence intervals.
- **Battery behaviour is implicit.** The agent can learn charging, but there
  is no explicit charge-decision policy or charging-efficiency optimization;
  feasibility is monitored by the safety layer.
- **Training is CPU-bound and single-job** by design (ordinary hardware,
  explicit resource management). No distributed/vectorized training yet.
- **Frontend charts** are lightweight custom SVG, not a full charting
  library; 3D view was deliberately skipped (2D is clearer for a grid).

## Future work

- Multi-seed advanced training + confidence intervals on every suite.
- Dynamic obstacles and multi-parcel / multi-robot tasks.
- Explicit battery-aware planning objective and charging metrics in training.
- Vectorized environments and batched inference after profiling.
- Model registry promotion workflow (validation-gated best-model replacement).
