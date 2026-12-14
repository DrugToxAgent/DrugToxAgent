import EmptyState from "@/components/shared/EmptyState";
import type { ReportLiterature } from "@/lib/types";

interface Props {
  literature: ReportLiterature;
}

export default function LiteratureSection({ literature }: Props) {
  const total = literature.left_column.length + literature.right_column.length;

  return (
    <section style={{ marginBottom: 24 }}>
      <div className="section-num">Relevant Literature</div>
      <h2 style={{ fontSize: 20, margin: "4px 0 8px" }}>Evidence Summary ({total})</h2>
      {total === 0 ? (
        <EmptyState label="literature" />
      ) : (
        <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 16 }}>
          <div>
            <div className="section-num" style={{ color: "var(--risk-high)", marginBottom: 4 }}>
              Supporting Toxicity
            </div>
            <ul className="readable-copy" style={{ paddingLeft: 16 }}>
              {literature.left_column.map((item, index) => (
                <li key={`${item}-${index}`}>{item}</li>
              ))}
            </ul>
          </div>
          <div>
            <div className="section-num" style={{ color: "var(--risk-low)", marginBottom: 4 }}>
              Mitigating / Opposing
            </div>
            <ul className="readable-copy" style={{ paddingLeft: 16 }}>
              {literature.right_column.map((item, index) => (
                <li key={`${item}-${index}`}>{item}</li>
              ))}
            </ul>
          </div>
        </div>
      )}
    </section>
  );
}
