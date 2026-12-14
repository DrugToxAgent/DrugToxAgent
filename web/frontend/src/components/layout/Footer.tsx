export default function Footer() {
  return (
    <footer style={{ borderTop: "var(--hairline)", marginTop: 24 }}>
      <div
        className="mono muted"
        style={{
          maxWidth: "var(--content-max)",
          margin: "0 auto",
          padding: "12px 24px",
          fontSize: 12,
          display: "flex",
          justifyContent: "space-between",
          gap: 12,
          flexWrap: "wrap",
        }}
      >
        <span>DrugToxAgent replay workbench</span>
        <span>FastAPI / React / TanStack Query</span>
      </div>
    </footer>
  );
}
