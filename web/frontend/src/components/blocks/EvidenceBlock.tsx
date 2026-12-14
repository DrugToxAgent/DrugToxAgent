import type { DrugToxState } from "@/lib/types";
import EmptyState from "@/components/shared/EmptyState";

interface Props {
  state: DrugToxState;
}

export default function EvidenceBlock({ state }: Props) {
  const evidence = state.literature_evidence || [];

  return (
    <section id="evidence" style={{ borderTop: "var(--hairline)", paddingTop: 16 }}>
      <div className="section-num">04 / Evidence</div>
      <h2 style={{ margin: "4px 0 10px", fontSize: 20 }}>Literature Evidence</h2>
      {evidence.length === 0 ? (
        <EmptyState label="literature evidence" message="No literature evidence was attached to this replay case." />
      ) : (
        <div style={{ display: "grid", gap: 9 }}>
          {evidence.slice(0, 8).map((item, index) => {
            const findings = item.key_findings || [];
            return (
              <article key={`${item.title}-${index}`} style={{ border: "var(--hairline)", padding: "10px 12px" }}>
                <div style={{ display: "flex", justifyContent: "space-between", gap: 12 }}>
                  <strong style={{ fontSize: 13 }}>{item.title || item.source}</strong>
                  <span className="mono muted readable-meta" style={{ whiteSpace: "nowrap" }}>
                    {item.pmid || item.PMID ? `PMID ${item.pmid || item.PMID}` : item.doi || item.DOI || item.year || "source"}
                  </span>
                </div>
                {findings.length > 0 ? (
                  <ul className="readable-copy" style={{ margin: "6px 0 0", paddingLeft: 16 }}>
                    {findings.slice(0, 3).map((finding, i) => (
                      <li key={i}>{finding}</li>
                    ))}
                  </ul>
                ) : (
                  <p className="muted readable-copy" style={{ margin: "6px 0 0" }}>
                    {item.summary || item.abstract || "No extracted findings available."}
                  </p>
                )}
              </article>
            );
          })}
          {evidence.length > 8 ? (
            <div className="mono muted readable-meta">
              Showing 8 of {evidence.length} evidence records.
            </div>
          ) : null}
        </div>
      )}
    </section>
  );
}
