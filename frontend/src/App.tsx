import { useCallback, useEffect, useRef, useState } from "react";
import { api } from "./api";
import type { ModelInfo, Snapshot } from "./api";
import { IsoCanvas } from "./components/IsoCanvas";

const FLEET = [
  { id: "dqn-original", code: "AMR-338", name: "DQN · seed 338" },
  { id: "double-dqn", code: "AMR-117", name: "Double DQN" },
  { id: "advanced", code: "AMR-204", name: "Advanced Dueling DQN" },
];

export default function App() {
  const [snap, setSnap] = useState<Snapshot | null>(null);
  const [models, setModels] = useState<ModelInfo[]>([]);
  const [modelId, setModelId] = useState("dqn-original");
  const [playing, setPlaying] = useState(false);
  const [speed, setSpeed] = useState(4);
  const [safety, setSafety] = useState(true);
  const [logs, setLogs] = useState<string[]>([]);
  const [layoutSeed, setLayoutSeed] = useState(336);
  const [error, setError] = useState("");
  const timer = useRef<number | null>(null);

  useEffect(() => { api.models().then((r) => setModels(r.models)).catch(() => {}); }, []);

  const create = useCallback(async (model = modelId, seed = layoutSeed, safe = safety) => {
    setError("");
    try {
      setSnap(await api.createSimulation({
        model_id: model, warehouse: "large", layout_seed: seed,
        n_shelves: 15, safety: safe,
        seed: Math.floor(Math.random() * 100000),
      }));
      setPlaying(false);
    } catch (e) { setError(String(e)); }
  }, [modelId, layoutSeed, safety]);

  useEffect(() => { create(); }, []); // eslint-disable-line react-hooks/exhaustive-deps

  const step = useCallback(async () => {
    if (!snap || snap.done) { setPlaying(false); return; }
    const next = await api.stepSimulation(snap.id);
    setSnap(next);
    const time = new Date().toLocaleTimeString("en-GB");
    const note = next.event !== "step"
      ? `${time} · ${next.event} · (${next.robot.join(", ")})`
      : `${time} · ${next.last_action ?? "move"} → (${next.robot.join(", ")}) · battery ${Math.round((next.battery ?? 0) * 100)}%`;
    setLogs((prev) => [note, ...prev].slice(0, 7));
  }, [snap]);

  useEffect(() => {
    if (!playing) return;
    timer.current = window.setInterval(step, 1000 / speed);
    return () => { if (timer.current) clearInterval(timer.current); };
  }, [playing, speed, step]);

  const fleet = FLEET.filter((f) => models.some((m) => m.id === f.id));
  const active = FLEET.find((f) => f.id === modelId) ?? FLEET[0];
  const battery = snap?.battery ?? null;
  const mission = !snap ? "—"
    : snap.done ? (snap.delivered ? "Delivered ✓" : "Mission failed")
    : snap.carrying ? "Pallet Transfer" : "Parcel Pickup";
  const status = !snap ? "Connecting"
    : snap.done ? (snap.delivered ? "Delivered" : "Failed")
    : playing ? "Active" : "Ready";
  const remaining = snap?.planned_path ? Math.max(0, snap.planned_path.length - 1) : 0;
  const traffic = snap && snap.collisions > 0 ? 0.85
    : remaining > 14 ? 0.62 : remaining > 7 ? 0.45 : 0.28;
  const trafficLabel = traffic > 0.75 ? "High" : traffic > 0.4 ? "Moderate" : "Low";

  return (
    <div className="live-shell">
      <header className="live-top">
        <div className="live-logo">
          <svg className="logo-mark" viewBox="0 0 44 44" aria-hidden="true">
            <rect x="2" y="2" width="40" height="40" rx="12" fill="#17102E"/>
            <path d="M10 29 L22 13 L34 29" fill="none" stroke="#8B7CF6" strokeWidth="3.4" strokeLinecap="round" strokeLinejoin="round"/>
            <circle cx="22" cy="29" r="3.6" fill="#38BDF8"/>
            <path d="M14 34 H30" stroke="#fff" strokeWidth="3" strokeLinecap="round"/>
          </svg>
          WarehouseMind
        </div>
        <nav className="live-nav">
          <span className="live-pill active">▣ Live View</span>
        </nav>
        <div className="live-top-right">
          <span className={`live-dot ${playing ? "on" : ""}`} />
          {status}
        </div>
      </header>

      <main className="live-stage">
        {snap ? <IsoCanvas snap={snap} />
              : <p className="muted live-loading">Connecting… {error}</p>}

        <aside className="glass fleet-panel">
          <div className="panel-head"><strong>Robot Fleet</strong><span>{fleet.length} Robots</span></div>
          {fleet.map((f) => (
            <button key={f.id}
              className={`fleet-row ${f.id === modelId ? "selected" : ""}`}
              onClick={() => { setModelId(f.id); setLogs([]); create(f.id); }}>
              <span className="fleet-thumb">▣</span>
              <span className="fleet-meta"><strong>{f.code}</strong>
                <small>{f.name} · {models.find((m) => m.id === f.id)?.success_rate != null
                  ? `${(models.find((m) => m.id === f.id)!.success_rate! * 100).toFixed(1)}% success`
                  : ""}</small></span>
              <span className={`toggle ${f.id === modelId ? "on" : ""}`}><i /></span>
            </button>
          ))}
          <button className="safety-row" onClick={() => { setSafety(!safety); setLogs([]); create(modelId, layoutSeed, !safety); }}>
            <span>🛡 Safety assist<small>collision veto · loop recovery · battery rescue</small></span>
            <span className={`toggle ${safety ? "on" : ""}`}><i /></span>
          </button>
          <div className="fleet-actions">
            <button onClick={() => { const s = layoutSeed + 1; setLayoutSeed(s); create(modelId, s); }}>
              New layout
            </button>
            <button onClick={() => create()}>New mission</button>
          </div>
        </aside>

        <div className="right-column"><section className="robot-card">
          <div className="robot-card-head">
            <div><strong>{active.code}</strong><small>{active.name}</small></div>
            <span className="active-badge"><i />{status}</span>
          </div>
          <div className="robot-visual">▣</div>
          <div className="battery-row">
            <strong>{battery === null ? "—" : `${Math.round(battery * 100)}%`}</strong>
            <span>Battery</span>
          </div>
          <div className="battery-track">
            <div style={{ width: `${(battery ?? 0) * 100}%`,
              background: (battery ?? 1) < 0.25 ? "#F87171" : "#22C55E" }} />
          </div>
          <p className="mission"><small>▤ Current Mission</small>{mission}</p>
          <p className="robot-meta">
            Measured success {models.find((m) => m.id === modelId)?.success_rate != null
              ? `${(models.find((m) => m.id === modelId)!.success_rate! * 100).toFixed(1)}%`
              : "—"}
            {snap ? ` · safety interventions ${snap.safety.interventions}` : ""}
          </p>
          {snap && (
            <p className="robot-meta">
              ({snap.robot.join(", ")}) · step {snap.steps} · reward {snap.total_reward.toFixed(0)}
              {" "}· collisions {snap.collisions}
            </p>
          )}
        </section>

        <aside className="glass status-panel">
          <div className="panel-head"><strong>Fleet Status</strong>
            <span className="toggle on"><i /></span></div>
          <div className="status-row"><span>▷ Active</span><strong>{playing ? 1 : 0}</strong></div>
          <div className="status-row"><span>❚❚ Idle</span><strong>{playing ? 0 : 1}</strong></div>
          <div className="status-row"><span>⚡ Charging</span>
            <strong>{snap?.event === "charging" ? 1 : 0}</strong></div>
        </aside>

        <aside className="glass traffic-panel">
          <div className="panel-head"><strong>Traffic &amp; Zones</strong>
            <span className="toggle on"><i /></span></div>
          <svg viewBox="0 0 200 110" className="gauge">
            <path d="M20 100 A80 80 0 0 1 180 100" fill="none"
              stroke="#E3E6F2" strokeWidth="16" strokeLinecap="round" />
            <path d="M20 100 A80 80 0 0 1 180 100" fill="none"
              stroke="#8B7CF6" strokeWidth="16" strokeLinecap="round"
              strokeDasharray={`${traffic * 251} 251`} />
          </svg>
          <div className="gauge-label"><strong>{trafficLabel}</strong><span>Traffic · {remaining} steps left</span></div>
          {snap && snap.collisions > 0 && (
            <p className="congestion">⚠ Congestion · {snap.collisions} collision(s)</p>
          )}
        </aside></div>

        <aside className="glass logs-panel">
          <div className="panel-head"><strong>Live Logs</strong><span>{logs.length} events</span></div>
          {logs.length === 0
            ? <p className="log-line muted">Press Play — robot events appear here.</p>
            : logs.map((line, i) => <p key={i} className="log-line">{line}</p>)}
        </aside>

        <div className="glass control-bar">
          <button className="play-btn" disabled={!snap || snap.done}
            onClick={() => setPlaying(!playing)}>
            {playing ? "❚❚ Pause" : "▷ Play"}
          </button>
          <button disabled={!snap || snap.done} onClick={step}>Step</button>
          <label>Speed
            <input type="range" min={1} max={12} value={speed}
              onChange={(e) => setSpeed(Number(e.target.value))} />
            {speed}/s
          </label>
          <span className="floor-label">Floor 1 · Layout {layoutSeed}</span>
        </div>
        {error && <p className="error live-error">{error}</p>}
      </main>
    </div>
  );
}
