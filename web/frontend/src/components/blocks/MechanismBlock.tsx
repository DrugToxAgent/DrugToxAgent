import { useEffect, useState } from "react";
import type { CaseDerived, DrugToxState, ToxicityReferenceEvidence } from "@/lib/types";
import EmptyState from "@/components/shared/EmptyState";
import RiskBadge from "@/components/shared/RiskBadge";
import SimgEvidence from "@/components/simg/SimgEvidence";

interface Props {
  caseId: string;
  state: DrugToxState;
  derived: CaseDerived;
}

interface AggregationSourceItem {
  tool?: string;
  source?: string;
  score?: number;
  probability?: number;
  status?: string;
  source_status?: string;
  raw_route?: string;
  outlier_excluded?: boolean;
}

interface ScoreFields {
  mean_score?: unknown;
  probability?: unknown;
  risk_score?: unknown;
  score?: unknown;
}

export default function MechanismBlock({ caseId, state, derived }: Props) {
  void derived;
  const [failedCaseId, setFailedCaseId] = useState<string | null>(null);
  const toxicophores = state.structure_features?.toxicophores || [];
  const simg = state.structure_features?.simg_analysis;
  const predictions = (state.toxicity_predictions || []).filter(
    (prediction) => !(prediction.details && prediction.details.outlier_excluded === true),
  );
  const aggregated = Object.entries(state.aggregated_predictions || {});

  // Reset failure flag when caseId changes
  useEffect(() => {
    setFailedCaseId(null);
  }, [caseId]);

  const dockingUrl = `/api/cases/${encodeURIComponent(caseId)}/docking`;
  const showDocking = failedCaseId !== caseId;

  function endpointLabel(endpoint: string, result: { label?: string; display_name?: string }) {
    return result.label || result.display_name || endpoint;
  }

  function endpointMeta(result: { endpoint_class?: string; category?: string }) {
    return [result.endpoint_class, result.category].filter(Boolean).join(" / ") || "unknown";
  }

  function toolCountLabel(result: { tool_count?: number; predictions?: unknown[] }) {
    const count = result.tool_count ?? result.predictions?.length ?? 0;
    return `${count} ${count === 1 ? "tool" : "tools"}`;
  }

  function statusLabel(item: { status?: string; source_status?: string; raw_route?: string }) {
    const status = item.status || item.source_status;
    return [status, item.raw_route].filter(Boolean).join("/") || "-";
  }

  function scoreText(value: unknown) {
    return typeof value === "number" ? value.toFixed(3) : "-";
  }

  function numericScore(item: ScoreFields) {
    const value = [item.mean_score, item.probability, item.risk_score, item.score].find(
      (candidate) => typeof candidate === "number" && Number.isFinite(candidate),
    );
    return typeof value === "number" ? value : null;
  }

  function formattedAggregateScore(item: ScoreFields) {
    return numericScore(item)?.toFixed(3) ?? "-";
  }

  function isExcludedSource(item: AggregationSourceItem) {
    return item.outlier_excluded === true;
  }

  function normalizedEndpointKey(value: unknown) {
    return typeof value === "string" && value.trim() ? value.trim().toLowerCase() : null;
  }

  function endpointKeys(endpoint: string, result: { endpoint?: string; canonical_endpoint?: string }) {
    return new Set(
      [endpoint, result.endpoint, result.canonical_endpoint]
        .map(normalizedEndpointKey)
        .filter((value): value is string => Boolean(value)),
    );
  }

  function evidenceKeys(item: ToxicityReferenceEvidence) {
    return [item.endpoint, item.raw_endpoint, item.canonical_endpoint]
      .map(normalizedEndpointKey)
      .filter((value): value is string => Boolean(value));
  }

  function referenceEvidence(endpoint: string, result: {
    endpoint?: string;
    canonical_endpoint?: string;
    reference_evidence?: ToxicityReferenceEvidence[];
  }) {
    const keys = endpointKeys(endpoint, result);
    const matchingTopLevelEvidence = (state.reference_evidence || []).filter((item) =>
      evidenceKeys(item).some((key) => keys.has(key)),
    );
    return [...(result.reference_evidence || []), ...matchingTopLevelEvidence].slice(0, 3);
  }

  function evidenceLabel(item: ToxicityReferenceEvidence) {
    return item.title || item.label || item.source || item.tool || "Evidence";
  }

  return (
    <section id="mechanism" style={{ borderTop: "var(--hairline)", paddingTop: 16 }}>
      <div className="section-num">03 / Mechanism</div>
      <h2 style={{ margin: "4px 0 10px", fontSize: 20 }}>Structure Alerts & Endpoint Signals</h2>

      <div style={{ display: "grid", gap: 14 }}>
        <div>
          <div className="section-num" style={{ marginBottom: 6 }}>
            Toxicophores
          </div>
          {toxicophores.length === 0 ? (
            <EmptyState label="toxicophore" message="No structural toxicophore alerts were detected for this molecule." />
          ) : (
            <div className="toxicophore-list">
              {toxicophores.map((item, index) => (
                <div
                  key={`${item.name}-${index}`}
                  className="toxicophore-item"
                >
                  <div className="toxicophore-item__details">
                    <strong>{item.name}</strong>
                    <div className="mono muted readable-meta">
                      {item.smarts} / atoms {(item.atom_indices || []).join(", ") || "-"}
                    </div>
                  </div>
                  <RiskBadge level={item.severity} />
                </div>
              ))}
            </div>
          )}
        </div>

        {simg ? <SimgEvidence simg={simg} /> : null}

        <div>
          <div className="section-num" style={{ marginBottom: 6 }}>
            Aggregated Predictions
          </div>
          {aggregated.length === 0 ? (
            <EmptyState label="aggregated prediction" />
          ) : (
            <div className="aggregated-prediction-grid">
              {aggregated.map(([endpoint, result]) => {
                const componentSources: AggregationSourceItem[] = (result.components || []).filter(
                  (item) => !isExcludedSource(item),
                );
                const predictionSources: AggregationSourceItem[] = (result.predictions || []).filter(
                  (item) => !isExcludedSource(item),
                );
                const sources = [...componentSources, ...predictionSources];
                const evidenceItems = referenceEvidence(endpoint, result);
                return (
                  <div key={endpoint} className="aggregated-prediction-card">
                    <div className="aggregated-prediction-card__header">
                      <div className="aggregated-prediction-card__title">
                        <strong className="aggregated-prediction-card__name">{endpointLabel(endpoint, result)}</strong>
                        <div className="mono muted readable-meta">{endpoint}</div>
                        <div className="muted readable-meta">{endpointMeta(result)}</div>
                      </div>
                      <RiskBadge level={result.risk_level || "inconclusive"} label={toolCountLabel(result)} />
                    </div>
                    <div style={{ fontSize: 22, fontWeight: 700, marginTop: 6 }}>
                      {formattedAggregateScore(result)}
                    </div>
                    <div className="muted readable-meta">
                      {(result.predictions || []).length} source predictions
                    </div>

                    {sources.length > 0 && (
                      <div style={{ borderTop: "var(--hairline)", marginTop: 8, paddingTop: 8 }}>
                        <div className="section-num" style={{ marginBottom: 4 }}>
                          Sources
                        </div>
                        <table className="readable-table">
                          <tbody>
                            {sources.slice(0, 4).map((item, index) => (
                              <tr key={`${endpoint}-source-${index}`}>
                                <td>{item.tool || item.source || "-"}</td>
                                <td className="mono" style={{ textAlign: "right" }}>
                                  {scoreText(item.score ?? item.probability)}
                                </td>
                                <td style={{ textAlign: "right" }}>{statusLabel(item)}</td>
                              </tr>
                            ))}
                          </tbody>
                        </table>
                      </div>
                    )}

                    {evidenceItems.length > 0 && (
                      <div style={{ borderTop: "var(--hairline)", marginTop: 8, paddingTop: 8 }}>
                        <div className="section-num" style={{ marginBottom: 4 }}>
                          Reference Evidence
                        </div>
                        {evidenceItems.map((item, index) => (
                          <div key={`${endpoint}-evidence-${index}`} className="readable-meta">
                            {evidenceLabel(item)}
                          </div>
                        ))}
                      </div>
                    )}

                    {(result.warnings || []).length > 0 && (
                      <div style={{ borderTop: "var(--hairline)", marginTop: 8, paddingTop: 8 }}>
                        {(result.warnings || []).slice(0, 2).map((warning, index) => (
                          <div key={`${endpoint}-warning-${index}`} className="muted readable-meta">
                            {warning}
                          </div>
                        ))}
                      </div>
                    )}
                  </div>
                );
              })}
            </div>
          )}
        </div>

        <div>
          <div className="section-num" style={{ marginBottom: 6 }}>
            Tool-Level Calls
          </div>
          {predictions.length === 0 ? (
            <EmptyState label="toxicity prediction" />
          ) : (
            <div style={{ maxHeight: 300, overflow: "auto" }}>
              <table className="readable-table">
                <thead>
                  <tr>
                    <th style={{ textAlign: "left" }}>Endpoint</th>
                    <th style={{ textAlign: "left" }}>Tool</th>
                    <th style={{ textAlign: "right" }}>Score</th>
                    <th style={{ textAlign: "right" }}>Risk</th>
                  </tr>
                </thead>
                <tbody>
                  {predictions.map((prediction, index) => (
                    <tr key={`${prediction.endpoint}-${prediction.tool}-${index}`}>
                      <td>{prediction.endpoint}</td>
                      <td>{prediction.tool}</td>
                      <td style={{ textAlign: "right" }}>{prediction.score.toFixed(3)}</td>
                      <td style={{ textAlign: "right" }}>
                        <RiskBadge level={prediction.risk} />
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
        </div>

        {showDocking && (
          <div>
            <div className="section-num" style={{ marginBottom: 6 }}>
              Docking Pose
            </div>
            <div
              style={{
                border: "var(--hairline)",
                background: "var(--bg-subtle)",
                padding: 10,
              }}
            >
              <img
                src={dockingUrl}
                alt={`Docking pose for ${caseId}`}
                style={{
                  display: "block",
                  maxWidth: "100%",
                  height: "auto",
                  maxHeight: 600,
                  objectFit: "contain",
                  margin: "0 auto",
                }}
                onError={() => setFailedCaseId(caseId)}
              />
            </div>
            <div className="mono muted readable-meta" style={{ marginTop: 4 }}>
              Source: data/cases/{caseId}_docking.svg
            </div>
          </div>
        )}
      </div>
    </section>
  );
}
