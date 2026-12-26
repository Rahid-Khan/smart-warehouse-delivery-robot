import type { ModelInfo } from "../api";
import { BarChart } from "../components/charts";
import { pct } from "../utils";

export function Overview({ summary, models }: { summary: any; models: ModelInfo[] }) {
  const hist = summary?.historical ?? {};
  const adv = summary?.advanced?.suites ?? {};
  const best = models.filter((m) => m.warehouse !== "small").reduce<ModelInfo | null>(
    (acc, m) => (m.success_rate !== null && (!acc || (acc.success_rate ?? 0) < m.success_rate) ? m : acc),
    null,
  );
  const cards = [
    ["Active model", best?.name ?? "—"],
    ["Best success rate", pct(best?.success_rate)],
    ["DQN mean (3 seeds)", pct(hist?.DQN?.mean?.success_rate)],
    ["Double DQN mean (3 seeds)", pct(hist?.["Double DQN"]?.mean?.success_rate)],
    ["Advanced, unseen layouts", pct(adv?.test?.advanced?.success_rate)],
    ["Original, unseen layouts", pct(adv?.test?.original_dqn?.success_rate)],
    ["Collisions / episode (advanced, unseen)",
     adv?.test?.advanced?.mean_collisions?.toFixed(2) ?? "unavailable"],
    ["BFS optimum (steps)", hist?.optimal_bfs_mean_steps?.toFixed(1) ?? "—"],
  ];
  return (
    <section>
      <h2>Executive Overview</h2>
      <p className="muted">
        Autonomous warehouse robotics and reinforcement-learning simulation
        platform. Every number below is read live from the backend results
        store — nothing is hardcoded.
      </p>
      <div className="cards">
        {cards.map(([label, value]) => (
          <div className="card" key={label}>
            <span>{label}</span>
            <strong>{value}</strong>
          </div>
        ))}
      </div>
      <h3>Success rate by agent</h3>
      <BarChart
        data={models
          .filter((m) => m.success_rate !== null)
          .map((m) => ({ label: m.name, value: m.success_rate as number }))}
      />
    </section>
  );
}

