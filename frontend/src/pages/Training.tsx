import { useEffect, useState } from "react";
import { api } from "../api";
import { LineChart } from "../components/charts";
import { pct, rolling } from "../utils";

export function Training() {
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
              { label: "Success rate (rolling 100)", points: rolling(successes), color: "#16A36A" },
              { label: "Return (rolling 100, scaled)", points: rolling(returns).map((v) => v / 30), color: "#2563EB" },
            ]} />
          )}
          {status.error && <p className="error">{status.error}</p>}
        </>
      )}
    </section>
  );
}

