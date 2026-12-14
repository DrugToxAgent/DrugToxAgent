export interface OutlineItem {
  id: string;
  label: string;
  detail?: string;
}

interface Props {
  items: OutlineItem[];
}

export default function StickyOutline({ items }: Props) {
  return (
    <aside className="sticky-outline">
      <div className="section-num" style={{ marginBottom: 8 }}>
        Outline
      </div>
      <nav style={{ display: "grid", gap: 7 }}>
        {items.map((item, index) => (
          <a
            key={item.id}
            href={`#${item.id}`}
            style={{
              display: "grid",
              gap: 1,
              color: "var(--text-muted)",
              textDecoration: "none",
            }}
          >
            <span className="mono" style={{ fontSize: 12 }}>
              {String(index + 1).padStart(2, "0")} / {item.label}
            </span>
            {item.detail ? (
              <span style={{ fontSize: 12, color: "var(--text-dim)" }}>{item.detail}</span>
            ) : null}
          </a>
        ))}
      </nav>
    </aside>
  );
}
