import type { CaseDerived, CaseMeta, DrugToxState } from "@/lib/types";
import MoleculeSVG from "@/components/shared/MoleculeSVG";
import RiskBadge from "@/components/shared/RiskBadge";
import StructuredSummary from "@/components/shared/StructuredSummary";

interface Props {
  meta: CaseMeta;
  state: DrugToxState;
  derived: CaseDerived;
}

export default function OverviewBlock({ meta, state, derived }: Props) {
  const assessment = state.final_toxicity_assessment;
  const descriptors = state.structure_features?.descriptors || {};
  const descriptorItems = [
    ["MW", descriptors.molecular_weight],
    ["LogP", descriptors.logp],
    ["TPSA", descriptors.tpsa],
    ["HBA", descriptors.hbond_acceptors],
    ["HBD", descriptors.hbond_donors],
    ["Rings", descriptors.ring_count],
  ];

  return (
    <section id="overview" style={{ borderTop: "var(--hairline)", paddingTop: 16 }}>
      <div className="section-num">01 / Overview</div>
      <div className="overview-layout">
        <div>
          <MoleculeSVG svg={derived.molecule_svg_highlighted || derived.molecule_svg_original} alt={`${meta.drug_name} structure`} maxWidth="100%" />
        </div>
        <div>
          <div className="overview-title-row">
            <h2 style={{ margin: 0, fontSize: 22 }}>{meta.drug_name}</h2>
            <RiskBadge level={assessment?.verdict || meta.verdict} />
          </div>
          <StructuredSummary
            text={assessment?.summary}
            fallback="Final toxicity assessment summary is not available for this case."
          />
          {assessment?.recommendation ? (
            <p className="readable-copy">
              <strong>Recommendation:</strong> {assessment.recommendation}
            </p>
          ) : null}
          <div className="mono muted readable-meta" style={{ marginTop: 12 }}>
            {meta.smiles}
          </div>
          <div className="descriptor-grid">
            {descriptorItems.map(([label, value]) => (
              <div key={label} style={{ border: "var(--hairline)", padding: "6px 8px" }}>
                <div className="section-num">{label}</div>
                <div style={{ fontSize: 15, fontWeight: 700 }}>
                  {typeof value === "number" ? value.toFixed(value > 20 ? 1 : 2) : "-"}
                </div>
              </div>
            ))}
          </div>
        </div>
      </div>
    </section>
  );
}
