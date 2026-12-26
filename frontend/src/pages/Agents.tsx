import type { ModelInfo } from "../api";
import { pct } from "../utils";

export function Agents({ models }: { models: ModelInfo[] }) {
  return (
    <section>
      <h2>Agents</h2>
      <div className="cards">
        {models.map((m) => (
          <div className="card wide" key={m.id}>
            <span>{m.algorithm}</span>
            <strong>{m.name}</strong>
            <p className="muted small">
              {m.warehouse} warehouse · {m.state_size} features
              {m.parameters ? ` · ${m.parameters.toLocaleString()} parameters` : ""}
            </p>
            <p>Success <strong>{pct(m.success_rate)}</strong>
              {m.mean_steps ? ` · ${m.mean_steps.toFixed(1)} mean steps` : ""}</p>
          </div>
        ))}
      </div>
    </section>
  );
}

