import type { CaseDerived, DrugToxState } from "@/lib/types";
import EmptyState from "@/components/shared/EmptyState";
import MoleculeSVG from "@/components/shared/MoleculeSVG";
import RiskBadge from "@/components/shared/RiskBadge";
import SolubilityRankingAudit from "@/components/shared/SolubilityRankingAudit";

interface Props {
  state: DrugToxState;
  derived: CaseDerived;
}

export default function DetoxificationBlock({ state, derived }: Props) {
  const suggestions = state.bioisostere_suggestions || [];
  const svgs = derived.bioisostere_svgs || [];
  const assessment = state.final_toxicity_assessment;
  const toxicophores = state.structure_features?.toxicophores || [];
  const rankingAudit = derived.detox_ranking;

  function truncateSmiles(smiles: string) {
    return smiles.length > 80 ? `${smiles.slice(0, 77)}...` : smiles;
  }

  function formatNumber(value: unknown, digits: number) {
    return typeof value === "number" && Number.isFinite(value) ? value.toFixed(digits) : "-";
  }

  function toxicityReductionColor(value: number) {
    if (value >= 0.3) return "var(--risk-low)";
    if (value >= 0.1) return "var(--risk-moderate)";
    return "var(--risk-high)";
  }

  function validationColor(count: number) {
    if (count <= 0) return "var(--risk-low)";
    if (count === 1) return "var(--risk-moderate)";
    return "var(--risk-high)";
  }

  return (
    <section id="detoxification" style={{ borderTop: "var(--hairline)", paddingTop: 16 }}>
      <div className="section-num">06 / Detoxification</div>
      <h2 style={{ margin: "4px 0 6px", fontSize: 20 }}>Historical Optimization Replay</h2>
      <p className="muted readable-copy" style={{ marginTop: 0 }}>
        Current verdict: <strong>{assessment?.verdict || "inconclusive"}</strong>
      </p>

      <SolubilityRankingAudit
        audit={rankingAudit?.solubility}
        contract={rankingAudit?.contract}
        rows={rankingAudit?.ranked}
        preselectionRoster={rankingAudit?.preselection_roster}
        evaluationCohortCandidateIds={rankingAudit?.evaluation_cohort_candidate_ids}
      />

      <div style={{ marginTop: 12, marginBottom: 14 }}>
        <div className="section-num" style={{ marginBottom: 6 }}>
          Detected Toxicophores ({toxicophores.length} alerts)
        </div>
        {toxicophores.length === 0 ? (
          <EmptyState
            label="toxicophore"
            message="No toxicophore alerts were attached to the original molecule in this replay artifact."
          />
        ) : (
          <div className="detox-toxicophore-list">
            {toxicophores.map((toxicophore, index) => {
              const atoms = toxicophore.atom_indices?.length ? toxicophore.atom_indices.join(",") : "-";
              return (
                <div
                  key={`${toxicophore.name}-${toxicophore.smarts}-${index}`}
                  className="detox-toxicophore-item"
                >
                  <div className="detox-toxicophore-name">
                    <span className="mono" style={{ color: "var(--risk-moderate)", flex: "0 0 auto" }}>
                      !
                    </span>
                    <strong>{toxicophore.name}</strong>
                  </div>
                  <RiskBadge level={toxicophore.severity} />
                  <span className="mono muted readable-meta">
                    atoms {atoms}
                  </span>
                  <span className="mono muted readable-meta">
                    {toxicophore.smarts || "-"}
                  </span>
                </div>
              );
            })}
          </div>
        )}
      </div>

      {suggestions.length === 0 ? (
        <EmptyState
          label="bioisostere"
          message="No historical optimization candidates were stored in this replay artifact."
        />
      ) : (
        <div style={{ display: "grid", gridTemplateColumns: "repeat(auto-fit, minmax(min(360px, 100%), 1fr))", gap: 12 }}>
          {suggestions.map((suggestion, index) => {
            const reduction =
              suggestion.estimated_toxicity_reduction ??
              suggestion.toxicity_reduction ??
              suggestion.predicted_toxicity_reduction ??
              0;
            const efficacy =
              suggestion.efficacy_preservation_score ??
              suggestion.efficacy_score ??
              suggestion.preservation_score ??
              0;
            const validation = suggestion.validation;
            const newToxicophores =
              typeof validation?.new_toxicophores === "number" && Number.isFinite(validation.new_toxicophores)
                ? validation.new_toxicophores
                : 0;
            const title = suggestion.replacement_name ? `Rank ${index + 1}: ${suggestion.replacement_name}` : `Rank ${index + 1}`;
            const originalSmiles = truncateSmiles(suggestion.original_smiles);
            const replacementSmiles = truncateSmiles(suggestion.replacement_smiles);
            const statItems = [
              {
                label: "Toxicity reduction",
                value: `${Math.round(reduction * 100)}%`,
                color: toxicityReductionColor(reduction),
              },
              {
                label: "Efficacy preserved",
                value: formatNumber(efficacy, 2),
              },
              {
                label: "Tanimoto similarity",
                value: formatNumber(suggestion.tanimoto_similarity, 2),
              },
              {
                label: "Synth. accessibility",
                value:
                  typeof suggestion.synthetic_accessibility === "number" && Number.isFinite(suggestion.synthetic_accessibility)
                    ? `${suggestion.synthetic_accessibility.toFixed(1)} / 10`
                    : "-",
              },
            ];

            return (
              <div
                key={`${suggestion.replacement_smiles}-${index}`}
                style={{
                  border: index === 0 ? "1px solid var(--risk-low)" : "var(--hairline)",
                  background: index === 0 ? "rgba(122, 156, 130, 0.07)" : "var(--bg-card)",
                  padding: 12,
                  display: "grid",
                  gap: 10,
                }}
              >
                <div style={{ display: "flex", justifyContent: "space-between", gap: 10, alignItems: "center" }}>
                  <strong style={{ fontSize: 14 }}>{title}</strong>
                  {index === 0 ? (
                    <span
                      className="mono"
                      style={{
                        border: "1px solid var(--risk-low)",
                        color: "var(--risk-low)",
                        borderRadius: "var(--radius-pill)",
                        padding: "2px 7px",
                        fontSize: 12,
                        lineHeight: 1.2,
                        whiteSpace: "nowrap",
                      }}
                    >
                      Best
                    </span>
                  ) : null}
                </div>

                <div style={{ display: "flex", justifyContent: "center" }}>
                  <MoleculeSVG svg={svgs[index]} alt={`Historical optimization candidate ${index + 1}`} maxWidth={340} />
                </div>

                {suggestion.note ? (
                  <div
                    style={{
                      borderLeft: "3px solid var(--accent)",
                      background: "var(--bg-subtle)",
                      padding: "8px 10px",
                      fontSize: 13,
                      lineHeight: 1.6,
                    }}
                  >
                    {suggestion.note}
                  </div>
                ) : null}

                <div className="readable-meta" style={{ display: "grid", gap: 5 }}>
                  <div>
                    <span className="section-num" style={{ marginRight: 6 }}>
                      Original:
                    </span>
                    <span className="mono muted" title={suggestion.original_smiles} style={{ wordBreak: "break-all" }}>
                      {originalSmiles}
                    </span>
                  </div>
                  <div>
                    <span className="section-num" style={{ marginRight: 6 }}>
                      Replacement:
                    </span>
                    <span className="mono muted" title={suggestion.replacement_smiles} style={{ wordBreak: "break-all" }}>
                      {replacementSmiles}
                    </span>
                  </div>
                </div>

                <div style={{ display: "grid", gridTemplateColumns: "repeat(2, minmax(0, 1fr))", gap: 6 }}>
                  {statItems.map((item) => (
                    <div key={item.label} style={{ border: "var(--hairline)", background: "var(--bg-subtle)", padding: "7px 8px" }}>
                      <div className="section-num" style={{ marginBottom: 3 }}>
                        {item.label}
                      </div>
                      <div className="mono" style={{ color: item.color || "var(--text)", fontSize: 13, fontWeight: 700 }}>
                        {item.value}
                      </div>
                    </div>
                  ))}
                </div>

                {validation ? (
                  <div
                    className="mono"
                    style={{
                      color: validationColor(newToxicophores),
                      fontSize: 12,
                    }}
                  >
                    {newToxicophores > 0
                      ? `Introduces ${newToxicophores} new toxicophore${newToxicophores === 1 ? "" : "s"}`
                      : "No new toxicophores introduced"}
                  </div>
                ) : null}

                <div className="mono muted readable-meta">
                  source: {suggestion.source || "unknown"}
                  {suggestion.rescue_iteration ? ` / iteration ${suggestion.rescue_iteration}` : ""}
                </div>
              </div>
            );
          })}
        </div>
      )}
    </section>
  );
}
