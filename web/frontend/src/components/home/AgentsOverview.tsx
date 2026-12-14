import type { AgentMetadata } from "@/lib/types";
import EmptyState from "@/components/shared/EmptyState";

interface Props {
  agents?: AgentMetadata[];
  isLoading?: boolean;
}

export default function AgentsOverview({ agents = [], isLoading = false }: Props) {
  if (isLoading) {
    return <div className="muted" style={{ padding: "12px 0" }}>Loading agents...</div>;
  }

  if (agents.length === 0) {
    return <EmptyState label="agent" message="Agent metadata is not available from /api/agents." />;
  }

  return (
    <section>
      <div className="section-num" style={{ marginBottom: 8 }}>
        Agent Swarm
      </div>
      <div style={{ display: "grid", gridTemplateColumns: "repeat(auto-fit, minmax(210px, 1fr))", gap: 10 }}>
        {agents.map((agent) => (
          <div key={agent.name} style={{ borderTop: `2px solid ${agent.color}`, background: "var(--bg-subtle)", padding: 12 }}>
            <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between", gap: 8 }}>
              <strong style={{ fontSize: 14 }}>{agent.role}</strong>
              <span className="mono muted readable-meta">{agent.name}</span>
            </div>
            <div className="mono muted readable-meta" style={{ marginTop: 8 }}>
              {agent.capabilities.join(" / ")}
            </div>
          </div>
        ))}
      </div>
    </section>
  );
}
