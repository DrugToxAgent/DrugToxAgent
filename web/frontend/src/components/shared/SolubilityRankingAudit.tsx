import type {
  DetoxRankingRow,
  OptimizationCandidateAudit,
  SolubilityRunAudit,
} from "@/lib/types";

interface Props {
  audit?: SolubilityRunAudit | null;
  contract?: Record<string, unknown>;
  rows?: DetoxRankingRow[];
  preselectionRoster?: OptimizationCandidateAudit[];
  evaluationCohortCandidateIds?: string[];
}

function formatNumber(value: unknown, digits: number) {
  return typeof value === "number" && Number.isFinite(value) ? value.toFixed(digits) : "-";
}

function AuditJson({ value }: { value: unknown }) {
  return (
    <pre
      className="mono readable-meta"
      style={{ overflowX: "auto", whiteSpace: "pre-wrap", wordBreak: "break-word", marginBottom: 0 }}
    >
      {JSON.stringify(value, null, 2)}
    </pre>
  );
}

export default function SolubilityRankingAudit({
  audit,
  contract = {},
  rows = [],
  preselectionRoster = [],
  evaluationCohortCandidateIds = [],
}: Props) {
  if (!audit) return null;
  const solubilityRows = rows.filter((row) => row.solubility);
  const rankedCandidateIds = new Set(rows.flatMap((row) => row.candidate_id ? [row.candidate_id] : []));
  const excludedCandidates = preselectionRoster.filter(
    (candidate) => candidate.eligibility_status === "excluded"
      || !candidate.candidate_id
      || !rankedCandidateIds.has(candidate.candidate_id),
  );

  return (
    <div style={{ marginTop: 12, marginBottom: 14 }}>
      <div className="section-num" style={{ marginBottom: 6 }}>
        Secondary aqueous solubility
      </div>
      {audit.enabled ? (
        <div style={{ border: "var(--hairline)", padding: 10, background: "var(--bg-subtle)" }}>
          <div className="readable-meta" style={{ display: "grid", gap: 4 }}>
            <div>
              Status: <strong>{audit.status || "unknown"}</strong> / provider: {audit.actual_provider || "unavailable"}
              {audit.fallback_occurred ? " / run-wide fallback" : ""}
            </div>
            <div>{String(contract.pareto_contract || "Solubility is excluded from Pareto objectives.")}</div>
            <div className="mono">
              Solubility weight: {formatNumber(audit.group_weights?.solubility, 3)}; absolute/delta split: {formatNumber(audit.within_group_weights?.absolute_logS, 3)} / {formatNumber(audit.within_group_weights?.delta_logS, 3)}
            </div>
            {audit.fallback_reason ? <div className="muted">Fallback reason: {audit.fallback_reason}</div> : null}
          </div>

          {solubilityRows.length ? (
            <div style={{ overflowX: "auto", marginTop: 8 }}>
              <table className="readable-table">
                <thead>
                  <tr>
                    <th>Candidate</th>
                    <th>Rank</th>
                    <th>logS</th>
                    <th>Delta logS</th>
                    <th>Portfolio score</th>
                    <th>Utility weights</th>
                  </tr>
                </thead>
                <tbody>
                  {solubilityRows.map((row) => {
                    const solubility = row.solubility || {};
                    const delta = solubility.delta_logS;
                    return (
                      <tr key={row.candidate_id}>
                        <td className="mono">{row.candidate_id || "-"}</td>
                        <td>{row.final_rank ?? "-"}</td>
                        <td className="mono">{formatNumber(solubility.candidate_logS, 3)}</td>
                        <td className="mono">{typeof delta === "number" && delta > 0 ? "+" : ""}{formatNumber(delta, 3)}</td>
                        <td className="mono">{formatNumber(row.portfolio_score, 3)}</td>
                        <td className="mono">
                          {formatNumber(row.utility_weights?.["solubility::absolute_logS"], 3)} / {formatNumber(row.utility_weights?.["solubility::delta_logS"], 3)}
                        </td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
          ) : null}

          <details style={{ marginTop: 10 }}>
            <summary className="mono readable-meta">Complete run audit</summary>
            <AuditJson value={{
              solubility: audit,
              ranking_contract: contract,
              preselection_roster: preselectionRoster,
              evaluation_cohort_candidate_ids: evaluationCohortCandidateIds,
            }} />
          </details>
          {rows.map((row) => (
            <details key={`audit-${row.candidate_id}`} style={{ marginTop: 6 }}>
              <summary className="mono readable-meta">
                Complete candidate audit: {row.candidate_id || "unknown"}
              </summary>
              <AuditJson value={row} />
            </details>
          ))}
          {excludedCandidates.map((candidate, index) => (
            <details key={`excluded-${candidate.candidate_id || index}`} style={{ marginTop: 6 }}>
              <summary className="mono readable-meta">
                Complete excluded candidate audit: {candidate.candidate_id || "unknown"}
              </summary>
              <AuditJson value={candidate} />
            </details>
          ))}
          {audit.limitations?.length ? (
            <p className="muted readable-meta" style={{ marginBottom: 0 }}>
              {audit.limitations.join(" ")}
            </p>
          ) : null}
        </div>
      ) : (
        <div>
          <div className="muted readable-copy">
            {audit.status_statement_zh || audit.status_statement || "Not enabled, not calculated, not used in ranking."}
          </div>
          <details style={{ marginTop: 8 }}>
            <summary className="mono readable-meta">Complete run audit</summary>
            <AuditJson value={{
              solubility: audit,
              ranking_contract: contract,
              preselection_roster: preselectionRoster,
              evaluation_cohort_candidate_ids: evaluationCohortCandidateIds,
              ranked_candidates: rows,
            }} />
          </details>
        </div>
      )}
    </div>
  );
}
