import { pct } from "../utils";

export function BarChart({ data }: { data: { label: string; value: number }[] }) {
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

export function LineChart({ series }: { series: { label: string; points: number[]; color: string }[] }) {
  const width = 640, height = 220, pad = 28;
  const all = series.flatMap((s) => s.points);
  const min = Math.min(...all, 0), max = Math.max(...all, 1);
  const x = (i: number, n: number) => pad + (i / Math.max(1, n - 1)) * (width - 2 * pad);
  const y = (v: number) => height - pad - ((v - min) / (max - min || 1)) * (height - 2 * pad);
  return (
    <div>
      <svg viewBox={`0 0 ${width} ${height}`} className="chart">
        <line x1={pad} y1={height - pad} x2={width - pad} y2={height - pad} stroke="#CBD5E1" />
        <line x1={pad} y1={pad} x2={pad} y2={height - pad} stroke="#CBD5E1" />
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

