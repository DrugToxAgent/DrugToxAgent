import type { CaseDerived, DrugToxState } from "@/lib/types";
import EmptyState from "@/components/shared/EmptyState";
import RiskBadge from "@/components/shared/RiskBadge";

interface Props {
  state: DrugToxState;
  derived: CaseDerived;
}

const AGENT_HINTS: Record<string, { role: string; capabilities: string[] }> = {
  structure: {
    role: "Structure Agent",
    capabilities: ["toxicophore detection", "molecular descriptors", "3D conformer prep"],
  },
  toxicity: {
    role: "Toxicity Prediction Agent",
    capabilities: ["ADMET prediction", "endpoint aggregation", "risk scoring"],
  },
  literature: {
    role: "Literature Agent",
    capabilities: ["PubMed search", "evidence extraction", "citation tracking"],
  },
  consensus: {
    role: "Swarm Consensus Agent",
    capabilities: ["conflict detection", "debate arbitration", "final ruling"],
  },
  bioisostere: {
    role: "Historical optimization stage",
    capabilities: ["legacy replay status"],
  },
  admetopt: {
    role: "Bioisostere Agent",
    capabilities: ["ADMETopt candidate discovery", "toxicity re-evaluation", "Hybrid Pareto Top-K ranking"],
  },
};

export default function AgentTraceBlock({ state, derived }: Props) {
  const statuses = Object.entries(state.agent_status || {});
  const timeline = derived.timeline || [];
  const hasTimingData = timeline.length > 0;

  return (
    <section id="agent-trace" style={{ borderTop: "var(--hairline)", paddingTop: 16 }}>
      <div className="section-num">02 / Agent Trace</div>
      <h2 style={{ margin: "4px 0 10px", fontSize: 20 }}>Execution Status</h2>
      {statuses.length === 0 ? (
        <EmptyState label="agent status" />
      ) : !hasTimingData ? (
        <div style={{ display: "grid", gap: 10 }}>
          <div style={{ display: "grid", gridTemplateColumns: "repeat(auto-fit, minmax(180px, 1fr))", gap: 10 }}>
            {statuses.map(([agent, item]) => {
              const hint = AGENT_HINTS[agent];
              return (
                <article
                  key={agent}
                  style={{
                    border: "var(--hairline)",
                    background: "var(--bg-subtle)",
                    padding: "10px 12px",
                    display: "grid",
                    gap: 8,
                    alignContent: "start",
                  }}
                >
                  <div style={{ display: "flex", justifyContent: "space-between", gap: 8, alignItems: "start" }}>
                    <div>
                      <strong style={{ fontSize: 13 }}>{agent}</strong>
                      {hint ? (
                        <div className="muted readable-meta" style={{ marginTop: 3 }}>
                          {hint.role}
                        </div>
                      ) : null}
                    </div>
                    <RiskBadge level={item.status || "pending"} />
                  </div>
                  <div className="mono muted readable-meta">
                    {hint?.capabilities[0] || "agent status recorded"}
                  </div>
                </article>
              );
            })}
          </div>
          <div className="muted readable-copy">
            No timing data in this replay artifact - status grid shown.
          </div>
        </div>
      ) : (
        <div style={{ display: "grid", gap: 8 }}>
          {statuses.map(([agent, item]) => {
            const span = timeline.find((entry) => entry.agent === agent);
            const duration = span ? Math.max(0, span.t1 - span.t0) : null;
            return (
              <div
                key={agent}
                style={{
                  display: "grid",
                  gridTemplateColumns: "130px minmax(0, 1fr) auto",
                  gap: 10,
                  alignItems: "center",
                  border: "var(--hairline)",
                  padding: "8px 10px",
                }}
              >
                <div>
                  <strong style={{ fontSize: 13 }}>{agent}</strong>
                  <div className="mono muted readable-meta">
                    {item.started_at || "timestamp unavailable"}
                  </div>
                </div>
                {span ? (
                  <div style={{ height: 8, background: "var(--bg-subtle)", position: "relative" }}>
                    <div
                      style={{
                        height: "100%",
                        width: `${Math.max(8, Math.min(100, duration ?? 0))}%`,
                        background: "var(--accent)",
                      }}
                    />
                  </div>
                ) : (
                  <div className="mono muted readable-meta">
                    No timing data captured in replay artifact
                  </div>
                )}
                <RiskBadge level={item.status || "pending"} />
              </div>
            );
          })}
        </div>
      )}
    </section>
  );
}
