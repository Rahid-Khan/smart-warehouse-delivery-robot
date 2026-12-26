export function Docs() {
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

