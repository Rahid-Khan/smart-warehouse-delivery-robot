import { useCallback, useEffect, useRef, useState } from "react";
import { api } from "../api";
import type { ModelInfo, Snapshot } from "../api";
import { WarehouseCanvas, WarehouseLegend } from "../components/WarehouseCanvas";

export function Simulator({ models }: { models: ModelInfo[] }) {
  const [snap, setSnap] = useState<Snapshot | null>(null);
  const [modelId, setModelId] = useState("dqn-original");
  const [layoutSeed, setLayoutSeed] = useState(336);
  const [shelves, setShelves] = useState(15);
  const [safety, setSafety] = useState(false);
  const [playing, setPlaying] = useState(false);
  const [speed, setSpeed] = useState(4);
  const [editMode, setEditMode] = useState<"none" | "pickup" | "drop">("none");
  const [error, setError] = useState("");
  const [log, setLog] = useState<{ t: string; text: string }[]>([]);
  const startedAt = useRef(Date.now());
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
      startedAt.current = Date.now();
      setLog([{ t: new Date().toLocaleTimeString(),
                text: `Episode started — pickup (${created.pickup.join(", ")}) → drop (${created.drop.join(", ")})` }]);
    } catch (e) {
      setError(String(e));
    }
  }, [modelId, layoutSeed, shelves, safety]);

  useEffect(() => { create(); }, []);

  const step = useCallback(async () => {
    if (!snap || snap.done) { setPlaying(false); return; }
    const next = await api.stepSimulation(snap.id);
    setSnap(next);
    if (["pickup", "delivery", "collision", "charging", "failed"].includes(next.event)
        || next.done) {
      const label = next.done
        ? (next.delivered ? `Delivered in ${next.steps} steps ✓`
                          : `Episode failed (${next.event}) after ${next.steps} steps`)
        : `${next.event} at (${next.robot.join(", ")}) · step ${next.steps}`;
      setLog((prev) => [{ t: new Date().toLocaleTimeString(), text: label },
                         ...prev].slice(0, 8));
    }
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
  const travelled = Math.max(0, snap.executed_path.length - 1);
  const remaining = snap.planned_path ? Math.max(0, snap.planned_path.length - 1) : null;
  const phase = snap.done && snap.delivered ? 3 : snap.carrying ? 1 : 0; // index of current phase; 3 = all done
  const elapsed = Math.max(0, Math.round((Date.now() - startedAt.current) / 1000));
  return (
    <section>
      <h2>Interactive Warehouse Simulator
        <span className={`live-badge ${playing ? "on" : ""}`}>
          <i />{playing ? "LIVE TRACKING" : snap.done ? "EPISODE DONE" : "READY"}
        </span>
      </h2>
      <p className="muted">
        The robot moves only on backend simulation state. Blue line = BFS
        reference plan, green line = executed path. This is a simulation,
        not a physical robot.
      </p>
      {error && <p className="error">{error}</p>}
      <div className="sim-layout">
        <div><WarehouseCanvas snap={snap} onCellClick={onCellClick} /><WarehouseLegend /></div>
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
          <div className="tracker">
            <div className="tracker-head">
              <strong>Live robot tracking</strong>
              <span className="muted small">
                ({snap.robot.join(", ")}) · {elapsed}s elapsed
              </span>
            </div>
            <div className="phases">
              {["To pickup", "Carrying parcel", "Delivered"].map((label, i) => (
                <div key={label}
                     className={`phase ${phase > i ? "done" : phase === i ? "current" : ""}`}>
                  <i>{phase > i ? "✓" : i + 1}</i>{label}
                </div>
              ))}
            </div>
            <div className="tracker-grid">
              <div><span>Distance travelled</span><strong>{travelled} cells</strong></div>
              <div><span>BFS steps remaining</span>
                <strong>{remaining === null ? "—" : remaining}</strong></div>
              <div><span>Battery range</span>
                <strong>{snap.safety.battery
                  ? `${snap.safety.battery.steps_of_battery_left} steps` : "—"}</strong></div>
              <div><span>Heading</span><strong>{snap.last_action ?? "—"}</strong></div>
            </div>
            {log.length > 0 && (
              <ul className="event-log">
                {log.map((entry, i) => (
                  <li key={i}><span>{entry.t}</span>{entry.text}</li>
                ))}
              </ul>
            )}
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
              background: (snap.battery ?? 1) < 0.25 ? "#f87171" : "#16A36A",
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

