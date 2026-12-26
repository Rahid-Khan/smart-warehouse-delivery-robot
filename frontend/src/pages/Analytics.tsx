import { pct } from "../utils";

export function Analytics({ summary }: { summary: any }) {
  const suites = summary?.advanced?.suites ?? {};
  const rows = ["original", "validation", "test", "stress_3_extra_shelves"]
    .filter((s) => suites[s]);
  return (
    <section>
      <h2>Analytics</h2>
      <p className="muted">Original vs advanced, identical suites.</p>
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
      <h3>Export</h3>
      <div className="btn-row">
        <a className="button" href="/api/experiments/export.json">Download JSON</a>
        <a className="button" href="/api/experiments/export.csv">Download CSV</a>
      </div>
    </section>
  );
}

