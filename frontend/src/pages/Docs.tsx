export function Docs() {
  const docs = [
    "docs/ARCHITECTURE.md — system architecture",
    "docs/AGENT_DESIGN.md — agent design and state representation",
    "docs/TRAINING_PIPELINE.md — training, checkpoints, experiment tracking",
    "docs/API_REFERENCE.md — REST + WebSocket API",
    "docs/EXPERIMENTS.md — benchmark methodology and results",
    "docs/DEMO_GUIDE.md — demo script",
    "docs/FINAL_RELEASE_CHECKLIST.md — release verification",
    "docs/LIMITATIONS.md — honest limitations and future work",
    "VIVA_GUIDE.md — plain-language explanation for the viva",
  ];
  return (
    <section>
      <h2>Documentation</h2>
      <ul className="docs">
        {docs.map((d) => <li key={d}>{d}</li>)}
      </ul>
    </section>
  );
}

