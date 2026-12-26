import { useEffect, useState } from "react";
import { api } from "./api";
import type { ModelInfo } from "./api";
import { Overview } from "./pages/Overview";
import { Simulator } from "./pages/Simulator";
import { Agents } from "./pages/Agents";
import { Training } from "./pages/Training";
import { Planning } from "./pages/Planning";
import { Analytics } from "./pages/Analytics";
import { Docs } from "./pages/Docs";

type Page =
  | "overview" | "simulator" | "agents" | "training"
  | "planning" | "analytics" | "models" | "docs";

const NAV: { id: Page; label: string; hint: string }[] = [
  { id: "overview", label: "Overview", hint: "System health & performance" },
  { id: "simulator", label: "Warehouse Simulator", hint: "Live autonomous robot" },
  { id: "agents", label: "AI Agent Laboratory", hint: "Policies & comparison" },
  { id: "training", label: "Training Laboratory", hint: "Live RL metrics" },
  { id: "planning", label: "Path Planning", hint: "Learned vs classical" },
  { id: "analytics", label: "Experiment Analytics", hint: "Benchmarks & exports" },
  { id: "models", label: "Model Management", hint: "Checkpoints & registry" },
  { id: "docs", label: "Technical Documentation", hint: "Architecture & guides" },
];

export default function App() {
  const [page, setPage] = useState<Page>("overview");
  const [models, setModels] = useState<ModelInfo[]>([]);
  const [summary, setSummary] = useState<unknown>(null);
  const [backendOk, setBackendOk] = useState<boolean | null>(null);

  useEffect(() => {
    api.health().then(() => setBackendOk(true)).catch(() => setBackendOk(false));
    api.models().then((r) => setModels(r.models)).catch(() => {});
    api.summary().then(setSummary).catch(() => {});
  }, []);

  return (
    <div className="shell">
      <aside>
        <div className="brand">
          <strong>WAREHOUSE</strong>
          <span>INTELLIGENCE PLATFORM</span>
          <em className={backendOk ? "ok" : "down"}>
            {backendOk === null
              ? "Connecting…"
              : backendOk
                ? "● Simulation ready"
                : "● Backend offline"}
          </em>
        </div>
        <nav>
          {NAV.map((item) => (
            <button
              key={item.id}
              className={page === item.id ? "active" : ""}
              onClick={() => setPage(item.id)}
            >
              {item.label}
              <small>{item.hint}</small>
            </button>
          ))}
        </nav>
        <p className="muted small side-note">
          CSC-342(L) · Seed S = 336
          <br />
          Simulation only — no physical robot.
        </p>
      </aside>
      <main><div key={page} className="page-enter">
        {backendOk === false && (
          <p className="error">
            Backend offline. Start it from the repo root:
            PYTHONPATH=.:backend KERAS_BACKEND=jax .venv/bin/uvicorn
            app.main:app --app-dir backend --port 8000
          </p>
        )}
        {page === "overview" && <Overview summary={summary} models={models} />}
        {page === "simulator" && <Simulator models={models} />}
        {page === "agents" && <Agents models={models} />}
        {page === "training" && <Training />}
        {page === "planning" && <Planning />}
        {page === "analytics" && <Analytics summary={summary} />}
        {page === "models" && <Agents models={models} />}
        {page === "docs" && <Docs />}
        </div>
      </main>
    </div>
  );
}
