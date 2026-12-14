interface Props {
  endpoints: string[];
}

export default function EndpointChips({ endpoints }: Props) {
  return (
    <div style={{ display: "flex", gap: 7, flexWrap: "wrap" }}>
      {endpoints.map((endpoint) => (
        <span
          key={endpoint}
          className="mono"
          style={{
            border: "1px solid var(--border-strong)",
            color: "var(--accent)",
            borderRadius: "var(--radius-pill)",
            padding: "3px 8px",
            fontSize: 12,
            overflowWrap: "anywhere",
          }}
        >
          {endpoint}
        </span>
      ))}
    </div>
  );
}
