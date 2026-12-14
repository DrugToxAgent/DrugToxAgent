import { Link, useParams } from "react-router-dom";
import StickyOutline from "@/components/layout/StickyOutline";
import AgentTraceBlock from "@/components/blocks/AgentTraceBlock";
import ConsensusBlock from "@/components/blocks/ConsensusBlock";
import DetoxificationBlock from "@/components/blocks/DetoxificationBlock";
import EvidenceBlock from "@/components/blocks/EvidenceBlock";
import MechanismBlock from "@/components/blocks/MechanismBlock";
import OverviewBlock from "@/components/blocks/OverviewBlock";
import ExportButton from "@/components/shared/ExportButton";
import { useCaseSource } from "@/hooks/useCaseSource";

const outlineItems = [
  { id: "overview", label: "Overview", detail: "molecule + verdict" },
  { id: "agent-trace", label: "Agent Trace", detail: "execution status" },
  { id: "mechanism", label: "Mechanism", detail: "features + predictions" },
  { id: "evidence", label: "Evidence", detail: "literature" },
  { id: "consensus", label: "Consensus", detail: "debate matrix" },
  { id: "detoxification", label: "Detoxification", detail: "ADMETopt ranking" },
];

export default function CasePage() {
  const { caseId, runId } = useParams();
  const mode = runId ? "live" : "replay";
  const { caseData, meta, state, derived, isLoading, error, isStreaming } = useCaseSource(runId || caseId, mode);

  if (isLoading) {
    return <div style={{ padding: 24 }} className="muted">Loading case...</div>;
  }

  if (error) {
    return <div style={{ padding: 24 }} className="muted">Failed to load case.</div>;
  }

  if (!caseData || !meta || !state || !derived) {
    return <div style={{ padding: 24 }} className="muted">Case artifact is unavailable.</div>;
  }

  return (
    <div className="case-page-shell">
      <div>
        <div style={{ display: "flex", justifyContent: "space-between", gap: 16, alignItems: "start" }}>
          <div>
            <div className="section-num">Case / {meta.phase}</div>
            <h1 style={{ fontSize: 30, margin: "6px 0 4px" }}>{meta.drug_name}</h1>
            <div className="mono muted readable-meta">
              {meta.run_id}
              {isStreaming ? " / streaming" : ""}
            </div>
          </div>
          <div style={{ display: "flex", gap: 8, alignItems: "center" }}>
            {mode === "replay" ? (
              <Link
                to={`/case/${meta.case_id}/report`}
                className="mono"
                style={{
                  border: "1px solid var(--accent)",
                  color: "var(--accent)",
                  padding: "6px 10px",
                  fontSize: 12,
                  textTransform: "uppercase",
                }}
              >
                View Report
              </Link>
            ) : null}
            <ExportButton filename={`${meta.case_id}.json`} data={caseData} />
          </div>
        </div>

        <div className="case-page-sections">
          <OverviewBlock meta={meta} state={state} derived={derived} />
          <AgentTraceBlock state={state} derived={derived} />
          <MechanismBlock caseId={meta.case_id} state={state} derived={derived} />
          <EvidenceBlock state={state} />
          <ConsensusBlock state={state} derived={derived} />
          <DetoxificationBlock state={state} derived={derived} />
        </div>
      </div>
      <StickyOutline items={outlineItems} />
    </div>
  );
}
