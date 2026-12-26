# Experiments

## Historical assignment benchmarks (preserved)

Greedy evaluation, unseen episode seeds. Full data: `results/results.json`.

| Method | Warehouse | Success | Collisions/ep | Mean steps |
|---|---|---|---|---|
| Random | Small | 2.0% | 26.77 | 99.2 |
| Q-learning | Small | 100.0% | 0.00 | 14.0 |
| Random | Large | 2.0% | 10.79 | 51.1 |
| DQN (mean 3 seeds) | Large | 98.0% | 0.00 | 17.2 |
| Double DQN (mean 3 seeds) | Large | 97.2% | 0.00 | 17.3 |
| Best model (DQN 338), +3 shelves | Large | 63.5% | 0.00 | 29.3 |

Ablations: base 8-value state 0.0% vs enhanced 96.0%; pickup reward removed
97.5% vs 96.0% with it (honest null result).

## Advanced agent vs original — identical scenario suites

Advanced agent: Dueling Double DQN + prioritized replay + 3-step returns,
domain randomization (layouts seeds 1000–1099, random starts, battery
0.70–1.00), 6,000 episodes, seed 336, best checkpoint selected on the
validation suite every 500 episodes (best: episode 4,000). Original:
best assignment model (DQN seed 338). Both evaluated greedily on exactly
the same (layout, episode) pairs, 200 episodes per suite. Safety layer off.
Full data: `results/advanced_results.json`.

| Suite | Original DQN | Advanced | Original steps | Advanced steps |
|---|---|---|---|---|
| Original layout (seed 336) | **99.5%** | 96.5% | 17.4 | 17.8 |
| Validation layouts (8000s, unseen) | 76.0% | **84.5%** | 26.4 | 24.7 |
| Test layouts (9000s, unseen) | 72.5% | **84.0%** | 26.3 | 23.0 |
| Stress: original + 3 shelves | 63.5% | **80.5%** | 29.3 | 24.3 |

Collisions: 0.00/episode for both agents on every suite.
95% Wilson CIs (test suite): original [65.9%, 78.2%], advanced
[78.3%, 88.4%].

**Reading the result honestly.** The specialist original model still wins
on its own training layout (99.5% vs 96.5%). Everywhere the layout changes,
the advanced agent wins clearly: +11.5 points on unseen test layouts and
+17.0 points under the shelf-change stress test, with fewer steps. That is
the generalization gap the upgrade set out to close. Caveats: one advanced
seed, and a larger training budget (6,000 vs 3,000 episodes) — the claim is
"domain randomization + advanced DQN generalizes better", not a controlled
algorithm-only comparison. Late-training instability was observed when
training past the best checkpoint without selection (greedy success fell
despite rising training success), which is why validation-based
best-checkpoint selection is part of the pipeline.
