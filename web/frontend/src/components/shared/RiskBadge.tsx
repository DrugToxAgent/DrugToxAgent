import type { RiskLevel, Verdict } from "@/lib/types";

type BadgeLevel = RiskLevel | Verdict | "completed" | "failed" | "running" | "pending" | string;

interface Props {
  level: BadgeLevel;
  label?: string;
}

function colorFor(level: BadgeLevel) {
  const normalized = String(level).toLowerCase();
  if (["high", "high_risk", "toxic", "failed"].includes(normalized)) return "var(--risk-high)";
  if (["moderate", "moderate_risk", "requires_modification", "running"].includes(normalized)) {
    return "var(--risk-moderate)";
  }
  if (["low", "low_risk", "non-toxic", "completed"].includes(normalized)) return "var(--risk-low)";
  return "var(--text-muted)";
}

export default function RiskBadge({ level, label }: Props) {
  const color = colorFor(level);

  return (
    <span
      className="mono"
      style={{
        display: "inline-flex",
        alignItems: "center",
        gap: 5,
        border: `1px solid ${color}`,
        color,
        borderRadius: "var(--radius-pill)",
        padding: "3px 8px",
        fontSize: 11,
        lineHeight: 1.2,
        textTransform: "uppercase",
        whiteSpace: "nowrap",
      }}
    >
      <span
        aria-hidden="true"
        style={{
          width: 5,
          height: 5,
          borderRadius: 99,
          background: color,
          display: "inline-block",
        }}
      />
      {label || String(level)}
    </span>
  );
}
