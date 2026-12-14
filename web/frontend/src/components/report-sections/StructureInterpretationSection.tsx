import EmptyState from "@/components/shared/EmptyState";
import MoleculeSVG from "@/components/shared/MoleculeSVG";
import SimgEvidence from "@/components/simg/SimgEvidence";
import type { ReportStructureInterpretation } from "@/lib/types";

interface Props {
  structure: ReportStructureInterpretation;
}

export default function StructureInterpretationSection({ structure }: Props) {
  return (
    <section style={{ marginBottom: 24 }}>
      <div className="section-num">Structure Interpretation</div>
      <h2 style={{ fontSize: 20, margin: "4px 0 8px" }}>Mechanism & Figures</h2>
      {structure.figures.length === 0 ? (
        <EmptyState label="structure figure" />
      ) : (
        <div style={{ display: "grid", gap: 12 }}>
          {structure.figures.map((figure) => (
            <div key={figure.id} style={{ display: "grid", gridTemplateColumns: "minmax(220px, 0.9fr) minmax(0, 1.1fr)", gap: 12 }}>
              <MoleculeSVG svg={figure.svg} alt={figure.title} maxWidth="100%" />
              <div className="readable-copy">
                <div className="section-num">{figure.title}</div>
                <p>{figure.caption || "No caption available."}</p>
              </div>
            </div>
          ))}
        </div>
      )}
      <p className="readable-copy">{structure.narrative}</p>
      {structure.simg ? <SimgEvidence simg={structure.simg} /> : null}
    </section>
  );
}
