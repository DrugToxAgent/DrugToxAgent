interface Props {
  filename: string;
  data: unknown;
}

export default function ExportButton({ filename, data }: Props) {
  const handleExport = () => {
    const blob = new Blob([JSON.stringify(data, null, 2)], { type: "application/json" });
    const url = URL.createObjectURL(blob);
    const anchor = document.createElement("a");
    anchor.href = url;
    anchor.download = filename;
    anchor.click();
    URL.revokeObjectURL(url);
  };

  return (
    <button
      type="button"
      onClick={handleExport}
      className="mono"
      style={{
        border: "1px solid var(--accent)",
        background: "transparent",
        color: "var(--accent)",
        borderRadius: "var(--radius-sm)",
        padding: "6px 10px",
        fontSize: 12,
        textTransform: "uppercase",
      }}
    >
      Export JSON
    </button>
  );
}
