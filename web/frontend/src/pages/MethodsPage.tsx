import EmptyState from "@/components/shared/EmptyState";
import { useAgents } from "@/lib/api";

export default function MethodsPage() {
  const { data: agents, isLoading } = useAgents();

  return (
    <div style={{ maxWidth: "var(--case-content-max)", margin: "0 auto", padding: "24px" }}>
      <div className="section-num">METHODS</div>
      <h1 style={{ fontSize: 28, margin: "6px 0 12px" }}>DrugToxAgent Architecture</h1>

      <p className="readable-copy">
        DrugToxAgent implements a virtual pharmacologist on LangGraph. Specialized agents
        coordinate through a shared typed state and persist auditable records to a file-backed
        provenance blackboard, while the Swarm Consensus Agent resolves conflicting endpoint
        evidence through structured arbitration and multi-round debate.
      </p>

      <section
        style={{
          margin: "18px 0",
          padding: 22,
          border: "var(--hairline)",
          background: "var(--bg-subtle)",
          textAlign: "center",
        }}
      >
        <div className="section-num">LangGraph DAG</div>
        <div style={{ marginTop: 10, fontSize: 14, color: "var(--text-muted)" }}>
          Entry fans out to Structure and Literature Agents; Structure conditionally routes to the
          Toxicity Prediction Agent; active branches fan in to the Swarm Consensus Agent, review
          checkpoint, and Bioisostere Agent (ADMETopt + Hybrid Pareto Top-K optimization).
        </div>
      </section>

      <section style={{ marginTop: 22 }}>
        <div className="section-num">Specialized Agents</div>
        <h2 style={{ fontSize: 20, margin: "4px 0 10px" }}>Agent Roles</h2>
        {isLoading ? (
          <div className="muted readable-copy">Loading agents...</div>
        ) : agents && agents.length > 0 ? (
          <div style={{ display: "grid", gap: 9 }}>
            {agents.map((agent) => (
              <div key={agent.name} style={{ borderTop: `2px solid ${agent.color}`, padding: "9px 0" }}>
                <div style={{ display: "flex", alignItems: "baseline", gap: 8, flexWrap: "wrap" }}>
                  <strong style={{ fontSize: 14 }}>{agent.role}</strong>
                  <span className="mono muted readable-meta">({agent.name})</span>
                </div>
                <div className="mono muted readable-meta" style={{ marginTop: 3 }}>
                  {agent.capabilities.join(" / ")}
                </div>
              </div>
            ))}
          </div>
        ) : (
          <EmptyState label="agent metadata" />
        )}
      </section>

      <section style={{ marginTop: 24 }}>
        <div className="section-num">Blackboard Pattern</div>
        <h2 style={{ fontSize: 20, margin: "4px 0 8px" }}>Shared State and Provenance</h2>
        <p className="readable-copy">
          Runtime execution passes data through in-memory DrugToxState while concurrently
          persisting structured outputs to blackboard topics: structure, toxicity, literature,
          consensus, debates, and bioisostere. Historical optimization payloads remain readable so
          archived replay artifacts preserve their provenance in the web UI.
        </p>
      </section>
    </div>
  );
}
