interface Props {
  label: string;
  message?: string;
}

export default function EmptyState({ label, message }: Props) {
  return (
    <div
      style={{
        border: "var(--hairline)",
        background: "rgba(26, 36, 56, 0.55)",
        padding: "12px 14px",
        color: "var(--text-muted)",
      }}
    >
      <div className="section-num" style={{ marginBottom: 4 }}>
        No {label} data
      </div>
      <div className="readable-copy">
        {message || `No ${label} data is available for this replay artifact.`}
      </div>
    </div>
  );
}
