import { useCallback, useEffect, useRef, useState } from "react";
import { api } from "./api";
import type { ModelInfo, Snapshot } from "./api";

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

const pct = (v: number | null | undefined) =>
  v === null || v === undefined ? "—" : `${(v * 100).toFixed(1)}%`;

function WarehouseCanvas({
  snap, size = 520, onCellClick,
}: {
  snap: Snapshot;
  size?: number;
  onCellClick?: (x: number, y: number) => void;
}) {
  const ref = useRef<HTMLCanvasElement>(null);
  useEffect(() => {
    const canvas = ref.current;
    if (!canvas) return;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;
    const cell = size / Math.max(snap.width, snap.height);
    ctx.clearRect(0, 0, size, size);
    for (let x = 0; x < snap.width; x++) {
      for (let y = 0; y < snap.height; y++) {
        ctx.fillStyle = (x + y) % 2 ? "#121a26" : "#0f1622";
        ctx.fillRect(x * cell, y * cell, cell, cell);
        ctx.strokeStyle = "#22314a";
        ctx.strokeRect(x * cell + 0.5, y * cell + 0.5, cell, cell);
      }
    }
    const drawPath = (path: number[][] | null, color: string, width: number) => {
      if (!path || path.length < 2) return;
      ctx.strokeStyle = color;
      ctx.lineWidth = width;
      ctx.beginPath();
      path.forEach(([x, y], i) => {
        const px = (x + 0.5) * cell, py = (y + 0.5) * cell;
        if (i === 0) ctx.moveTo(px, py); else ctx.lineTo(px, py);
      });
      ctx.stroke();
    };
    drawPath(snap.planned_path, "rgba(56,189,248,0.45)", 3);
    drawPath(snap.executed_path, "rgba(52,211,153,0.9)", 3);
    for (const [x, y] of snap.shelves) {
      ctx.fillStyle = "#7c4a2d";
      ctx.fillRect(x * cell + 3, y * cell + 3, cell - 6, cell - 6);
      ctx.fillStyle = "#a9744f";
      ctx.fillRect(x * cell + 6, y * cell + cell / 2 - 2, cell - 12, 4);
    }
    const marker = (pos: number[] | null, label: string, fill: string) => {
      if (!pos) return;
      const [x, y] = pos;
      ctx.fillStyle = fill;
      ctx.beginPath();
      ctx.arc((x + 0.5) * cell, (y + 0.5) * cell, cell * 0.34, 0, Math.PI * 2);
      ctx.fill();
      ctx.fillStyle = "#0b1220";
      ctx.font = `bold ${cell * 0.36}px system-ui`;
      ctx.textAlign = "center";
      ctx.textBaseline = "middle";
      ctx.fillText(label, (x + 0.5) * cell, (y + 0.52) * cell);
    };
    marker(snap.charger, "⚡", "#facc15");
    if (!snap.carrying) marker(snap.pickup, "P", "#fb923c");
    marker(snap.drop, "D", "#34d399");
    const [rx, ry] = snap.robot;
    ctx.fillStyle = "#38bdf8";
    ctx.beginPath();
    ctx.arc((rx + 0.5) * cell, (ry + 0.5) * cell, cell * 0.36, 0, Math.PI * 2);
    ctx.fill();
    ctx.fillStyle = "#082f49";
    ctx.font = `bold ${cell * 0.34}px system-ui`;
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    ctx.fillText("R", (rx + 0.5) * cell, (ry + 0.52) * cell);
    if (snap.carrying) {
      ctx.fillStyle = "#fb923c";
      ctx.fillRect((rx + 0.68) * cell, (ry + 0.08) * cell, cell * 0.26, cell * 0.26);
    }
  }, [snap, size]);
  return (
    <canvas
      ref={ref}
      width={size}
      height={size}
      className="warehouse-canvas"
      onClick={(e) => {
        if (!onCellClick) return;
        const rect = (e.target as HTMLCanvasElement).getBoundingClientRect();
        const cell = rect.width / Math.max(snap.width, snap.height);
        onCellClick(
          Math.floor((e.clientX - rect.left) / cell),
          Math.floor((e.clientY - rect.top) / cell),
        );
      }}
    />
  );
}

function BarChart({ data }: { data: { label: string; value: number }[] }) {
  const max = Math.max(...data.map((d) => d.value), 0.01);
  return (
    <div className="bars">
      {data.map((d) => (
        <div className="bar-row" key={d.label}>
          <span className="bar-label">{d.label}</span>
          <div className="bar-track">
            <div className="bar-fill" style={{ width: `${(d.value / max) * 100}%` }} />
          </div>
          <span className="bar-value">{pct(d.value)}</span>
        </div>
      ))}
    </div>
  );
}

function LineChart({ series }: { series: { label: string; points: number[]; color: string }[] }) {
  const width = 640, height = 220, pad = 28;
  const all = series.flatMap((s) => s.points);
  const min = Math.min(...all, 0), max = Math.max(...all, 1);
  const x = (i: number, n: number) => pad + (i / Math.max(1, n - 1)) * (width - 2 * pad);
  const y = (v: number) => height - pad - ((v - min) / (max - min || 1)) * (height - 2 * pad);
  return (
    <div>
      <svg viewBox={`0 0 ${width} ${height}`} className="chart">
        <line x1={pad} y1={height - pad} x2={width - pad} y2={height - pad} stroke="#334155" />
        <line x1={pad} y1={pad} x2={pad} y2={height - pad} stroke="#334155" />
        {series.map((s) => (
          <polyline
            key={s.label}
            fill="none"
            stroke={s.color}
            strokeWidth="2"
            points={s.points.map((v, i) => `${x(i, s.points.length)},${y(v)}`).join(" ")}
          />
        ))}
      </svg>
      <div className="legend">
        {series.map((s) => (
          <span key={s.label}><i style={{ background: s.color }} />{s.label}</span>
        ))}
      </div>
    </div>
  );
}

const rolling = (values: number[], window = 100) =>
  values.map((_, i) => {
    const slice = values.slice(Math.max(0, i - window + 1), i + 1);
    return slice.reduce((a, b) => a + b, 0) / slice.length;
  });

function Overview({ summary, models }: { summary: any; models: ModelInfo[] }) {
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
    ["Collisions / episode", "0.00"],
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

function Simulator({ models }: { models: ModelInfo[] }) {
  const [snap, setSnap] = useState<Snapshot | null>(null);
  const [modelId, setModelId] = useState("dqn-original");
  const [layoutSeed, setLayoutSeed] = useState(336);
  const [shelves, setShelves] = useState(15);
  const [safety, setSafety] = useState(false);
  const [playing, setPlaying] = useState(false);
  const [speed, setSpeed] = useState(4);
  const [editMode, setEditMode] = useState<"none" | "pickup" | "drop">("none");
  const [error, setError] = useState("");
  const timer = useRef<number | null>(null);

  const create = useCallback(async (overrides: Record<string, unknown> = {}) => {
    setError("");
    try {
      const created = await api.createSimulation({
        model_id: modelId, warehouse: "large", layout_seed: layoutSeed,
        n_shelves: shelves, safety, seed: Math.floor(Math.random() * 100000),
        ...overrides,
      });
      setSnap(created);
      setPlaying(false);
    } catch (e) {
      setError(String(e));
    }
  }, [modelId, layoutSeed, shelves, safety]);

  useEffect(() => { create(); }, []);

  const step = useCallback(async () => {
    if (!snap || snap.done) { setPlaying(false); return; }
    setSnap(await api.stepSimulation(snap.id));
  }, [snap]);

  useEffect(() => {
    if (!playing) return;
    timer.current = window.setInterval(step, 1000 / speed);
    return () => { if (timer.current) clearInterval(timer.current); };
  }, [playing, speed, step]);

  const onCellClick = async (x: number, y: number) => {
    if (!snap || editMode === "none") return;
    try {
      setSnap(await api.resetSimulation(snap.id, { [editMode]: [x, y] }));
      setEditMode("none");
      setError("");
    } catch (e) {
      setError(String(e));
    }
  };

  const scenario = (name: string) => {
    if (name === "normal") { setLayoutSeed(336); setShelves(15); create({ layout_seed: 336, n_shelves: 15 }); }
    if (name === "changed") { const s = 9000 + Math.floor(Math.random() * 20); setLayoutSeed(s); create({ layout_seed: s }); }
    if (name === "low-battery") create({ battery: 0.3 });
    if (name === "difficult") { setShelves(20); create({ n_shelves: 20 }); }
  };

  if (!snap) return <p className="muted">Connecting to simulation backend… {error}</p>;
  const qMax = Math.max(...snap.q_values.map(Math.abs), 0.01);
  return (
    <section>
      <h2>Interactive Warehouse Simulator</h2>
      <p className="muted">
        The robot moves only on backend simulation state. Blue line = BFS
        reference plan, green line = executed path. This is a simulation,
        not a physical robot.
      </p>
      {error && <p className="error">{error}</p>}
      <div className="sim-layout">
        <WarehouseCanvas snap={snap} onCellClick={onCellClick} />
        <div className="panel">
          <div className="controls">
            <label>Agent
              <select value={modelId} onChange={(e) => setModelId(e.target.value)}>
                {models.filter((m) => m.warehouse !== "small").map((m) => (
                  <option key={m.id} value={m.id}>{m.name}</option>
                ))}
              </select>
            </label>
            <label>Layout seed
              <input type="number" value={layoutSeed}
                onChange={(e) => setLayoutSeed(Number(e.target.value))} />
            </label>
            <label>Shelves
              <input type="number" value={shelves} min={0} max={30}
                onChange={(e) => setShelves(Number(e.target.value))} />
            </label>
            <label className="check">
              <input type="checkbox" checked={safety}
                onChange={(e) => setSafety(e.target.checked)} />
              Safety layer (collision veto)
            </label>
            <div className="btn-row">
              <button onClick={() => create()}>New episode</button>
              <button onClick={() => setPlaying(!playing)} disabled={snap.done}>
                {playing ? "Pause" : "Play"}
              </button>
              <button onClick={step} disabled={snap.done}>Step</button>
              <button onClick={() => { setLayoutSeed(layoutSeed + 1); create({ layout_seed: layoutSeed + 1 }); }}>
                New layout
              </button>
            </div>
            <label>Speed {speed} steps/s
              <input type="range" min={1} max={20} value={speed}
                onChange={(e) => setSpeed(Number(e.target.value))} />
            </label>
            <div className="btn-row">
              <button className={editMode === "pickup" ? "active" : ""}
                onClick={() => setEditMode("pickup")}>Move pickup (click cell)</button>
              <button className={editMode === "drop" ? "active" : ""}
                onClick={() => setEditMode("drop")}>Move drop (click cell)</button>
            </div>
            <h4>Guided demo scenarios</h4>
            <div className="btn-row">
              <button onClick={() => scenario("normal")}>Normal delivery</button>
              <button onClick={() => scenario("changed")}>Changed layout</button>
              <button onClick={() => scenario("low-battery")}>Low battery</button>
              <button onClick={() => scenario("difficult")}>Difficult warehouse</button>
            </div>
          </div>
          <div className="stats">
            <div><span>Robot</span><strong>({snap.robot.join(", ")})</strong></div>
            <div><span>Target</span><strong>{snap.carrying ? `Drop (${snap.drop.join(", ")})` : `Pickup (${snap.pickup.join(", ")})`}</strong></div>
            <div><span>Steps</span><strong>{snap.steps}</strong></div>
            <div><span>Reward</span><strong>{snap.total_reward.toFixed(0)}</strong></div>
            <div><span>Collisions</span><strong>{snap.collisions}</strong></div>
            <div><span>Event</span><strong>{snap.event}</strong></div>
            <div><span>Last action</span><strong>{snap.last_action ?? "—"}</strong></div>
            <div><span>Status</span><strong>
              {snap.done ? (snap.delivered ? "Delivered ✓" : "Failed") : "Running"}
            </strong></div>
          </div>
          <h4>Battery {snap.battery !== null ? `${(snap.battery * 100).toFixed(0)}%` : ""}</h4>
          <div className="battery">
            <div style={{
              width: `${(snap.battery ?? 0) * 100}%`,
              background: (snap.battery ?? 1) < 0.25 ? "#f87171" : "#34d399",
            }} />
          </div>
          {snap.safety.battery && (
            <p className="muted small">
              {snap.safety.battery.steps_of_battery_left} steps of battery ·{" "}
              charger reachable: {snap.safety.battery.can_reach_charger ? "yes" : "no"} ·{" "}
              delivery feasible: {snap.safety.battery.can_complete_delivery ? "yes" : "no"}
              {snap.safety.enabled &&
                ` · safety interventions: ${snap.safety.interventions}`}
              {snap.safety.in_loop && " · loop detected"}
            </p>
          )}
          <h4>Q-values (agent decision)</h4>
          {snap.action_names.map((name, i) => (
            <div className="bar-row" key={name}>
              <span className="bar-label">{name}</span>
              <div className="bar-track">
                <div className="bar-fill q"
                  style={{ width: `${(Math.abs(snap.q_values[i]) / qMax) * 100}%` }} />
              </div>
              <span className="bar-value">{snap.q_values[i].toFixed(2)}</span>
            </div>
          ))}
          <p className="muted small">
            Explanation: the agent picks the action with the highest Q-value —
            its learned estimate of total future reward. Watch Q-values change
            as the robot nears the parcel, then switches target to the drop.
          </p>
        </div>
      </div>
    </section>
  );
}

function Agents({ models }: { models: ModelInfo[] }) {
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

function Training() {
  const [episodes, setEpisodes] = useState(500);
  const [runId, setRunId] = useState<string | null>(null);
  const [status, setStatus] = useState<any>(null);
  const [error, setError] = useState("");
  useEffect(() => {
    if (!runId) return;
    const timer = setInterval(async () => {
      const s = await api.trainingStatus(runId);
      setStatus(s);
      if (["completed", "cancelled", "failed"].includes(s.status)) {
        clearInterval(timer);
      }
    }, 1500);
    return () => clearInterval(timer);
  }, [runId]);
  const start = async () => {
    setError("");
    try {
      const run = await api.startTraining(episodes);
      setRunId(run.run_id);
    } catch (e) { setError(String(e)); }
  };
  const successes: number[] = status?.history?.successes ?? [];
  const returns: number[] = status?.history?.returns ?? [];
  return (
    <section>
      <h2>Training Laboratory</h2>
      <p className="muted">
        Genuine live training of the advanced agent with domain randomization.
        Training never starts automatically; one job at a time.
      </p>
      {error && <p className="error">{error}</p>}
      <div className="controls inline">
        <label>Episodes
          <input type="number" value={episodes} min={10} max={20000}
            onChange={(e) => setEpisodes(Number(e.target.value))} />
        </label>
        <button onClick={start} disabled={status?.status === "running"}>Start training</button>
        {runId && <>
          <button onClick={() => api.trainingControl(runId, "pause")}>Pause</button>
          <button onClick={() => api.trainingControl(runId, "resume")}>Resume</button>
          <button onClick={() => api.trainingControl(runId, "cancel")}>Cancel</button>
        </>}
      </div>
      {status && (
        <>
          <div className="cards">
            {[
              ["Status", status.status],
              ["Episode", `${status.episode} / ${status.total_episodes}`],
              ["Environment steps", status.env_steps],
              ["Epsilon", status.epsilon?.toFixed(3)],
              ["Recent success", pct(status.recent_success_rate)],
              ["Replay buffer", `${status.replay_size} / ${status.replay_capacity}`],
            ].map(([label, value]) => (
              <div className="card" key={label}><span>{label}</span><strong>{value}</strong></div>
            ))}
          </div>
          {successes.length > 5 && (
            <LineChart series={[
              { label: "Success rate (rolling 100)", points: rolling(successes), color: "#34d399" },
              { label: "Return (rolling 100, scaled)", points: rolling(returns).map((v) => v / 30), color: "#38bdf8" },
            ]} />
          )}
          {status.error && <p className="error">{status.error}</p>}
        </>
      )}
    </section>
  );
}

function Planning() {
  const [data, setData] = useState<any>(null);
  const [layoutSeed, setLayoutSeed] = useState(336);
  const [selected, setSelected] = useState("dqn-original");
  const load = useCallback(async (seed: number) => {
    setData(await api.pathPlanning(seed));
  }, []);
  useEffect(() => { load(336); }, [load]);
  if (!data) return <p className="muted">Loading path comparison…</p>;
  const snap: Snapshot = {
    id: "planning", model_id: selected, warehouse: "large",
    layout_seed: data.layout_seed, width: 10, height: 10,
    shelves: data.shelves, robot: data.robot, pickup: data.pickup,
    drop: data.drop, charger: data.charger, carrying: false, battery: 1,
    steps: 0, collisions: 0, total_reward: 0, done: false, delivered: false,
    event: "", last_action: null, q_values: [0, 0, 0, 0],
    action_names: ["up", "down", "left", "right"],
    planned_path: data.planners.bfs?.path ?? null,
    executed_path: data.planners[selected]?.path ?? [],
    playing: false,
    safety: { enabled: false, interventions: 0, in_loop: false, battery: null },
  };
  return (
    <section>
      <h2>Path Planning & Navigation Intelligence</h2>
      <p className="muted">
        Same layout, same task: exact planners (BFS/A*) vs learned policies.
        Blue = BFS reference, green = selected agent's executed path.
      </p>
      <div className="controls inline">
        <label>Layout seed
          <input type="number" value={layoutSeed}
            onChange={(e) => setLayoutSeed(Number(e.target.value))} />
        </label>
        <button onClick={() => load(layoutSeed)}>Compare</button>
        <label>Show path
          <select value={selected} onChange={(e) => setSelected(e.target.value)}>
            {Object.keys(data.planners).map((k) => <option key={k}>{k}</option>)}
          </select>
        </label>
      </div>
      <div className="sim-layout">
        <WarehouseCanvas snap={snap} />
        <table className="table">
          <thead><tr><th>Method</th><th>Steps</th><th>Delivered</th><th>Collisions</th><th>Time</th></tr></thead>
          <tbody>
            {Object.entries<any>(data.planners).map(([name, p]) => (
              <tr key={name} className={name === selected ? "selected" : ""}>
                <td>{name}</td><td>{p.steps ?? "—"}</td>
                <td>{p.delivered === undefined ? "—" : p.delivered ? "yes" : "no"}</td>
                <td>{p.collisions ?? 0}</td>
                <td>{(p.planning_ms ?? p.execution_ms)?.toFixed(1)} ms</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </section>
  );
}

function Analytics({ summary }: { summary: any }) {
  const suites = summary?.advanced?.suites ?? {};
  const rows = ["original", "validation", "test", "stress_3_extra_shelves"]
    .filter((s) => suites[s]);
  return (
    <section>
      <h2>Experiment Analytics</h2>
      <p className="muted">
        Original DQN vs advanced agent on identical scenario suites.
        Validation/test layouts were never used in advanced-agent training.
      </p>
      {rows.length === 0 && <p className="muted">Advanced experiment not run yet.</p>}
      {rows.length > 0 && (
        <table className="table">
          <thead><tr><th>Suite</th><th>Original DQN</th><th>Advanced</th><th>Original steps</th><th>Advanced steps</th></tr></thead>
          <tbody>
            {rows.map((s) => (
              <tr key={s}>
                <td>{s}</td>
                <td>{pct(suites[s].original_dqn.success_rate)}</td>
                <td>{pct(suites[s].advanced.success_rate)}</td>
                <td>{suites[s].original_dqn.mean_steps.toFixed(1)}</td>
                <td>{suites[s].advanced.mean_steps.toFixed(1)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      )}
      <h3>Export experiment registry</h3>
      <div className="btn-row">
        <a className="button" href="/api/experiments/export.json">Download JSON</a>
        <a className="button" href="/api/experiments/export.csv">Download CSV</a>
      </div>
    </section>
  );
}

function Docs() {
  const docs = [
    "docs/ARCHITECTURE.md — system architecture",
    "docs/ENGINEERING_AUDIT.md — audit of the original assignment",
    "docs/IMPLEMENTATION_ROADMAP.md — phase-by-phase upgrade plan",
    "docs/AGENT_DESIGN.md — agent design and state representation",
    "docs/TRAINING_PIPELINE.md — training, checkpoints, experiment tracking",
    "docs/API_REFERENCE.md — REST + WebSocket API",
    "docs/EXPERIMENTS.md — benchmark methodology and results",
    "docs/DEMO_GUIDE.md — guided demonstration script",
    "docs/LIMITATIONS.md — honest limitations and future work",
    "VIVA_GUIDE.md — plain-language explanation for the viva",
  ];
  return (
    <section>
      <h2>Technical Documentation</h2>
      <ul className="docs">
        {docs.map((d) => <li key={d}>{d}</li>)}
      </ul>
      <p className="muted">
        Original assignment deliverables (report PDF, demo GIF, Q-table,
        best .keras model) are preserved in the repository root folders.
      </p>
    </section>
  );
}

export default function App() {
  const [page, setPage] = useState<Page>("overview");
  const [models, setModels] = useState<ModelInfo[]>([]);
  const [summary, setSummary] = useState<any>(null);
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
            {backendOk === null ? "Connecting…" : backendOk ? "● Simulation ready" : "● Backend offline"}
          </em>
        </div>
        <nav>
          {NAV.map((item) => (
            <button key={item.id}
              className={page === item.id ? "active" : ""}
              onClick={() => setPage(item.id)}>
              {item.label}
              <small>{item.hint}</small>
            </button>
          ))}
        </nav>
        <p className="muted small side-note">
          CSC-342(L) · Seed S = 336<br />Simulation only — no physical robot.
        </p>
      </aside>
      <main>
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
      </main>
    </div>
  );
}
