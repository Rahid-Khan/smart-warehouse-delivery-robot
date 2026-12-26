import { useCallback, useEffect, useState } from "react";
import { api } from "../api";
import type { Snapshot } from "../api";
import { WarehouseCanvas } from "../components/WarehouseCanvas";

export function Planning() {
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

