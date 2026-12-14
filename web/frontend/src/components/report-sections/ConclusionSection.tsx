import RiskBadge from "@/components/shared/RiskBadge";
import StructuredSummary from "@/components/shared/StructuredSummary";
import type { ReportConclusion } from "@/lib/types";

interface Props {
  conclusion: ReportConclusion;
}

function confidenceLabel(value: number) {
  if (value >= 0.7) return "high";
  if (value >= 0.4) return "moderate";
  return "low";
}

function boundedPercent(value: number) {
  return Math.max(0, Math.min(100, value * 100));
}

function modelConfidenceText(data: ReportConclusion["per_endpoint"][string]) {
  const values = Object.entries(data.model_confidence_by_tool || {});
  if (values.length > 0) {
    return values
      .map(([tool, value]) => `${tool}: ${typeof value === "number" ? value.toFixed(3) : "not reported"}`)
      .join("; ");
  }
  return data.confidence || "not reported";
}

export default function ConclusionSection({ conclusion }: Props) {
  const overallRisk = conclusion.overall_normalized_toxicity_score !== undefined
    ? conclusion.overall_normalized_toxicity_score
    : conclusion.overall_risk_index;
  const riskPercent = typeof overallRisk === "number" ? boundedPercent(overallRisk) : null;
  const confidence = confidenceLabel(conclusion.confidence);
  const ecotoxVerdict = conclusion.ecotox_concern ? conclusion.ecotox_verdict : undefined;

  return (
    <section style={{ marginBottom: 24 }}>
      <div className="section-num">Conclusion</div>
      <div style={{ display: "flex", justifyContent: "space-between", gap: 12, alignItems: "start", flexWrap: "wrap" }}>
        <h2 style={{ fontSize: 20, margin: "4px 0 8px" }}>Toxicity Ruling</h2>
        <div style={{ display: "flex", gap: 8, flexWrap: "wrap", justifyContent: "flex-end" }}>
          <RiskBadge level={conclusion.clinical_verdict || conclusion.verdict} />
          {ecotoxVerdict ? (
            <RiskBadge
              level={ecotoxVerdict}
              label={`Ecotox Concern: ${ecotoxVerdict}`}
            />
          ) : null}
        </div>
      </div>

      <div style={{ display: "grid", gridTemplateColumns: "1fr auto", gap: 12, alignItems: "center", marginBottom: 12 }}>
        <div>
          <div className="readable-meta" style={{ display: "flex", justifyContent: "space-between", marginBottom: 4 }}>
            <span className="muted">Risk index</span>
            <strong>{riskPercent === null ? "NA" : `${riskPercent.toFixed(0)}%`}</strong>
          </div>
          <div style={{ height: 8, background: "var(--bg-subtle)", border: "var(--hairline)" }}>
            <div style={{ width: `${riskPercent ?? 0}%`, height: "100%", background: "var(--accent)" }} />
          </div>
        </div>
        <RiskBadge level={confidence} label={`confidence: ${confidence}`} />
      </div>

      {Object.keys(conclusion.per_endpoint).length > 0 ? (
        <table className="readable-table">
          <thead>
            <tr>
              <th style={{ textAlign: "left" }}>Endpoint</th>
              <th style={{ textAlign: "right" }}>Standardized toxicity risk</th>
              <th style={{ textAlign: "right" }}>Model confidence by tool</th>
            </tr>
          </thead>
          <tbody>
            {Object.entries(conclusion.per_endpoint).map(([endpoint, data]) => {
              const endpointRisk = data.standardized_toxicity_risk ?? data.probability;
              return (
                <tr key={endpoint}>
                  <td>{endpoint}</td>
                  <td style={{ textAlign: "right" }}>
                    {typeof endpointRisk === "number" ? endpointRisk.toFixed(3) : "NA"}
                  </td>
                  <td style={{ textAlign: "right" }}>{modelConfidenceText(data)}</td>
                </tr>
              );
            })}
          </tbody>
        </table>
      ) : null}

      <div style={{ marginTop: 12 }}>
        <StructuredSummary text={conclusion.summary} />
      </div>

      {conclusion.recommendation ? (
        <p className="readable-copy">
          <strong>Recommendation:</strong> {conclusion.recommendation}
        </p>
      ) : null}
    </section>
  );
}
