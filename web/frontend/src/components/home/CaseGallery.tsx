import { Link } from "react-router-dom";
import type { CaseMeta } from "@/lib/types";
import EmptyState from "@/components/shared/EmptyState";
import RiskBadge from "@/components/shared/RiskBadge";

interface Props {
  cases?: CaseMeta[];
  isLoading?: boolean;
}

export default function CaseGallery({ cases = [], isLoading = false }: Props) {
  if (isLoading) {
    return <div className="muted" style={{ padding: "12px 0" }}>Loading cases...</div>;
  }

  if (cases.length === 0) {
    return <EmptyState label="case" message="No baked case artifacts were returned by the backend." />;
  }

  return (
    <section>
      <div className="section-num" style={{ marginBottom: 8 }}>
        Case Gallery
      </div>
      <div style={{ display: "grid", gridTemplateColumns: "repeat(auto-fit, minmax(260px, 1fr))", gap: 12 }}>
        {cases.map((item) => (
          <Link
            key={item.case_id}
            to={`/case/${item.case_id}`}
            style={{
              display: "grid",
              gap: 8,
              border: "var(--hairline)",
              background: "var(--bg-card)",
              padding: 14,
              color: "var(--text)",
              textDecoration: "none",
            }}
          >
            <div style={{ display: "flex", justifyContent: "space-between", gap: 10, alignItems: "start" }}>
              <div>
                <h3 style={{ margin: 0, fontSize: 18 }}>{item.drug_name}</h3>
                <div className="mono muted readable-meta" style={{ marginTop: 2 }}>
                  {item.case_id} / {item.phase}
                </div>
              </div>
              <RiskBadge level={item.verdict} />
            </div>
            <div className="mono muted readable-meta">
              {item.smiles}
            </div>
            <div style={{ display: "flex", gap: 6, flexWrap: "wrap" }}>
              {item.target_endpoints.map((endpoint) => (
                <span
                  key={endpoint}
                  className="mono"
                  style={{
                    border: "var(--hairline)",
                    padding: "2px 6px",
                    fontSize: 12,
                    color: "var(--text-muted)",
                    overflowWrap: "anywhere",
                  }}
                >
                  {endpoint}
                </span>
              ))}
            </div>
          </Link>
        ))}
      </div>
    </section>
  );
}
