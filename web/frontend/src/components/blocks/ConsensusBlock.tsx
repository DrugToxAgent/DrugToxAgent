import type { CaseDerived, DrugToxState } from "@/lib/types";
import EmptyState from "@/components/shared/EmptyState";
import RiskBadge from "@/components/shared/RiskBadge";
import StructuredSummary from "@/components/shared/StructuredSummary";

interface Props {
  state: DrugToxState;
  derived: CaseDerived;
}

interface ScoreFields {
  mean_score?: unknown;
  probability?: unknown;
  risk_score?: unknown;
  score?: unknown;
}

interface FusedEntry {
  fused_score?: unknown;
  strategy?: unknown;
  selected_by?: unknown;
  literature_vote?: unknown;
}

function fusedScoreMap(state: DrugToxState): Map<string, FusedEntry> {
  const raw = state.consensus_adjusted_predictions;
  const map = new Map<string, FusedEntry>();
  if (raw && typeof raw === "object") {
    for (const [endpoint, entry] of Object.entries(raw)) {
      if (entry && typeof entry === "object") map.set(endpoint, entry as FusedEntry);
    }
  }
  return map;
}

export default function ConsensusBlock({ state, derived }: Props) {
  const matrix = derived.debate_matrix;
  const endpoints = matrix?.endpoints || [];
  const advocates = matrix?.advocates || [];
  const narratives = derived.conflict_narratives || [];
  const assessment = state.final_toxicity_assessment;
  const noDebateMatrix = endpoints.length === 0 || advocates.length === 0;
  const fused = fusedScoreMap(state);
  const endpointScores = Object.entries(state.aggregated_predictions || {})
    .sort(([, left], [, right]) => sortScore(right) - sortScore(left))
    .slice(0, 10);

  function numericScore(item: ScoreFields) {
    const value = [item.mean_score, item.probability, item.risk_score, item.score].find(
      (candidate) => typeof candidate === "number" && Number.isFinite(candidate),
    );
    return typeof value === "number" ? value : null;
  }

  function sortScore(item: ScoreFields) {
    return numericScore(item) ?? 0;
  }

  function formattedScore(item: ScoreFields) {
    return (numericScore(item) ?? 0).toFixed(2);
  }

  function scoreColor(score: number) {
    if (score > 0.66) return "var(--risk-high)";
    if (score >= 0.33) return "var(--risk-moderate)";
    return "var(--risk-low)";
  }

  function endpointLabel(endpoint: string, item: { label?: string; display_name?: string }) {
    return item.label || item.display_name || endpoint;
  }

  function endpointClass(item: { endpoint_class?: string }) {
    return item.endpoint_class || "unknown";
  }

  function toolCount(item: { tool_count?: number; predictions?: unknown[] }) {
    return item.tool_count ?? item.predictions?.length ?? 0;
  }

  return (
    <section id="consensus" style={{ borderTop: "var(--hairline)", paddingTop: 16 }}>
      <div className="section-num">05 / Consensus</div>
      <div style={{ display: "flex", justifyContent: "space-between", gap: 12, alignItems: "start" }}>
        <div>
          <h2 style={{ margin: "4px 0 6px", fontSize: 20 }}>Swarm Ruling</h2>
          <StructuredSummary
            text={assessment?.summary || state.arbitration_result?.overall_assessment}
            fallback="No consensus narrative is available."
          />
        </div>
        <RiskBadge level={assessment?.verdict || "inconclusive"} />
      </div>

      <div style={{ marginTop: 14 }}>
        {noDebateMatrix ? (
          <div style={{ display: "grid", gap: 12 }}>
            <div
              style={{
                border: "1px solid var(--accent)",
                background: "rgba(123, 143, 168, 0.12)",
                color: "var(--accent)",
                padding: "10px 12px",
              }}
            >
              <div className="section-num" style={{ marginBottom: 4 }}>
                No Endpoint Conflicts
              </div>
              <strong style={{ fontSize: 13 }}>Consensus reached via heuristic agreement</strong>
            </div>

              <div>
                <div className="section-num" style={{ marginBottom: 6 }}>
                  Per-Endpoint Risk Scores (Top 10 by score)
                </div>
                {endpointScores.length === 0 ? (
                  <EmptyState
                    label="aggregated prediction"
                    message="No per-endpoint prediction scores are available for this replay artifact."
                  />
                ) : (
                  <div style={{ overflowX: "auto" }}>
                    <table className="readable-table">
                      <thead>
                        <tr>
                          <th style={{ textAlign: "left" }}>Endpoint</th>
                          <th style={{ textAlign: "left" }}>Class</th>
                          <th style={{ textAlign: "left" }}>Category</th>
                          <th style={{ textAlign: "right" }}>Fused score</th>
                          <th style={{ textAlign: "left" }}>Fusion</th>
                          <th style={{ textAlign: "right" }}>Tools</th>
                        </tr>
                      </thead>
                      <tbody>
                        {endpointScores.map(([endpoint, item]) => {
                          const fusedEntry = fused.get(endpoint);
                          const hasFused =
                            !!fusedEntry && typeof fusedEntry.fused_score === "number";
                          return (
                            <tr key={endpoint}>
                              <td>
                                <div>{endpointLabel(endpoint, item)}</div>
                                <div className="mono muted readable-meta">{endpoint}</div>
                              </td>
                              <td>{endpointClass(item)}</td>
                              <td>{item.category || "-"}</td>
                              <td
                                className="mono"
                                style={{
                                  textAlign: "right",
                                  color: scoreColor(
                                    hasFused
                                      ? (fusedEntry.fused_score as number)
                                      : sortScore(item),
                                  ),
                                }}
                              >
                                {hasFused
                                  ? (fusedEntry.fused_score as number).toFixed(2)
                                  : formattedScore(item)}
                              </td>
                              <td className="mono readable-meta">
                                {hasFused
                                  ? `lit vote + ${String(fusedEntry.strategy || "fused")}`
                                  : "tools only"}
                              </td>
                              <td className="mono" style={{ textAlign: "right" }}>
                                {toolCount(item)}
                              </td>
                            </tr>
                          );
                        })}
                      </tbody>
                    </table>
                  </div>
                )}
              </div>

            <div className="muted readable-copy">
              Swarm debate was skipped because all advocates agreed on endpoint risk levels.
            </div>
          </div>
        ) : (
          <div style={{ overflowX: "auto" }}>
            <table className="readable-table">
              <thead>
                <tr>
                  <th style={{ textAlign: "left" }}>Endpoint</th>
                  {advocates.map((advocate) => (
                    <th key={advocate} style={{ textAlign: "right" }}>{advocate}</th>
                  ))}
                </tr>
              </thead>
              <tbody>
                {endpoints.map((endpoint) => (
                  <tr key={endpoint}>
                    <td>{endpoint}</td>
                    {advocates.map((advocate) => {
                      const cell = matrix.cells?.[endpoint]?.[advocate];
                      return (
                        <td key={advocate} style={{ textAlign: "right" }}>
                          {cell ? `${cell.score.toFixed(2)} / ev ${cell.ev.toFixed(2)}` : "-"}
                        </td>
                      );
                    })}
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </div>

      {noDebateMatrix ? null : (
        <div style={{ marginTop: 10 }}>
          {narratives.length === 0 ? (
            <EmptyState
              label="conflict narrative"
              message="No conflict narratives were generated because all evidence streams reached consensus."
            />
          ) : (
            <div style={{ display: "grid", gap: 8 }}>
              {narratives.map((item) => (
                <article key={item.endpoint} style={{ border: "var(--hairline)", padding: "8px 10px" }}>
                  <strong>{item.endpoint}</strong>
                  <p className="muted readable-copy">{item.summary}</p>
                  <div className="readable-copy">Ruling: {item.ruling}</div>
                </article>
              ))}
            </div>
          )}
        </div>
      )}
    </section>
  );
}
