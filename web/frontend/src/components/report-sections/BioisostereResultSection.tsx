import EmptyState from "@/components/shared/EmptyState";
import MoleculeSVG from "@/components/shared/MoleculeSVG";
import SolubilityRankingAudit from "@/components/shared/SolubilityRankingAudit";
import type { ReportBioisostereResult } from "@/lib/types";

interface Props {
  result: ReportBioisostereResult;
}

export default function BioisostereResultSection({ result }: Props) {
  return (
    <section style={{ marginBottom: 24, paddingTop: 16, borderTop: "var(--hairline)" }}>
      <div className="section-num">{result.title}</div>
      <h2 style={{ fontSize: 20, margin: "4px 0 8px" }}>Historical Optimization Replay</h2>
      {result.result_svg ? (
        <MoleculeSVG svg={result.result_svg} alt="Historical optimization comparison" maxWidth={620} />
      ) : (
        <EmptyState
          label="historical optimization figure"
          message="No historical optimization figure was stored in this replay artifact."
        />
      )}
      <p className="readable-copy">{result.summary}</p>
      <SolubilityRankingAudit
        audit={result.solubility_audit}
        contract={result.ranking_contract}
        rows={result.candidate_ranking_results}
        preselectionRoster={result.optimization_candidates}
        evaluationCohortCandidateIds={result.candidate_evaluation_cohort?.flatMap(
          (candidate) => candidate.candidate_id ? [candidate.candidate_id] : [],
        )}
      />
    </section>
  );
}
