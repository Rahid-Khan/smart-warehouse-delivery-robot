import type { ModelInfo } from "../api";
import { pct } from "../utils";

export function Agents({ models }: { models: ModelInfo[] }) {
  return (
    <section>
      <h2>AI Agent Laboratory</h2>
      <p className="muted">All agents share one interface and are evaluated on identical scenario suites.</p>
      <div className="cards">
        {models.map((m) => (
          <div className="card wide" key={m.id}>
            <span>{m.algorithm}</span>
            <strong>{m.name}</strong>
            <p className="muted small">
              Warehouse: {m.warehouse} · State: {m.state_size} features
              {m.parameters ? ` · ${m.parameters.toLocaleString()} parameters` : ""}
              {m.trained_with ? ` · trained with ${m.trained_with}` : ""}
            </p>
            <p>Success <strong>{pct(m.success_rate)}</strong>
              {m.mean_steps ? ` · ${m.mean_steps.toFixed(1)} mean steps` : ""}</p>
            {m.checkpoint && <p className="muted small">{m.checkpoint}</p>}
          </div>
        ))}
      </div>
    </section>
  );
}

