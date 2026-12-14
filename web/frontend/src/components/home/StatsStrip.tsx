import type { AgentMetadata, CaseMeta } from "@/lib/types";

interface Props {
  cases?: CaseMeta[];
  agents?: AgentMetadata[];
}

export default function StatsStrip({ cases = [], agents = [] }: Props) {
  const toxicCount = cases.filter((item) => item.verdict === "toxic").length;
  const endpointCount = new Set(cases.flatMap((item) => item.target_endpoints)).size;

  const stats = [
    { label: "Baked cases", value: cases.length },
    { label: "Toxic verdicts", value: toxicCount },
    { label: "Endpoints", value: endpointCount },
    { label: "Agents", value: agents.length },
  ];

  return (
    <section
      style={{
        display: "grid",
        gridTemplateColumns: "repeat(auto-fit, minmax(140px, 1fr))",
        borderTop: "var(--hairline)",
        borderBottom: "var(--hairline)",
      }}
    >
      {stats.map((stat) => (
        <div key={stat.label} style={{ padding: "12px 14px", borderRight: "var(--hairline)" }}>
          <div className="section-num">{stat.label}</div>
          <div style={{ fontSize: 24, fontWeight: 700, marginTop: 2 }}>{stat.value}</div>
        </div>
      ))}
    </section>
  );
}
