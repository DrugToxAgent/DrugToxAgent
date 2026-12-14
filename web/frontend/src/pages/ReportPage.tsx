import { Link, useParams } from "react-router-dom";
import BioisostereResultSection from "@/components/report-sections/BioisostereResultSection";
import ConclusionSection from "@/components/report-sections/ConclusionSection";
import LiteratureSection from "@/components/report-sections/LiteratureSection";
import MultiRoundStepsSection from "@/components/report-sections/MultiRoundStepsSection";
import StructureInterpretationSection from "@/components/report-sections/StructureInterpretationSection";
import { useReport } from "@/lib/api";

export default function ReportPage() {
  const { caseId } = useParams();
  const { data: report, isLoading, error } = useReport(caseId);

  if (isLoading) {
    return <div style={{ padding: 24 }} className="muted">Loading report...</div>;
  }

  if (error) {
    return <div style={{ padding: 24 }} className="muted">Failed to load report.</div>;
  }

  if (!report) {
    return <div style={{ padding: 24 }} className="muted">Report payload is unavailable.</div>;
  }

  return (
    <div style={{ maxWidth: "var(--case-content-max)", margin: "0 auto", padding: "24px" }}>
      <div style={{ marginBottom: 16 }}>
        <Link to={`/case/${caseId}`} className="mono muted readable-meta">
          Back to case
        </Link>
      </div>
      <div className="section-num">Case Report / {report.case_id}</div>
      <h1 style={{ fontSize: 28, margin: "4px 0 18px" }}>Toxicity Report</h1>

      <ConclusionSection conclusion={report.sections.conclusion} />
      <LiteratureSection literature={report.sections.literature} />
      <StructureInterpretationSection structure={report.sections.structure_interpretation} />
      <BioisostereResultSection result={report.sections.bioisostere_result} />
      <MultiRoundStepsSection steps={report.sections.multi_round_steps} />
    </div>
  );
}
