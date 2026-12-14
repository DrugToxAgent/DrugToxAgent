interface Props {
  svg?: string | null;
  alt: string;
  maxWidth?: number | string;
}

function normalizeSvg(svg: string): string {
  return svg
    .replace(/<\?xml[^>]*>\s*/i, "")
    .replace(/<rect\b(?=[^>]*fill:\s*#fff(?:fff)?\b)[^>]*>\s*<\/rect>\s*/i, "")
    .replace(/<svg\b([^>]*)>/i, (_match, attrs: string) => {
      let nextAttrs = attrs.replace(/\s(?:width|height)=(["'])[^"']*\1/gi, "");
      const scalingStyle = "max-width:100%;height:auto;display:block;";

      if (/\sstyle=(["'])/i.test(nextAttrs)) {
        nextAttrs = nextAttrs.replace(/\sstyle=(["'])(.*?)\1/i, (_styleMatch, quote: string, styles: string) => {
          const separator = styles.trim().endsWith(";") || styles.trim() === "" ? "" : ";";
          return ` style=${quote}${styles}${separator}${scalingStyle}${quote}`;
        });
      } else {
        nextAttrs += ` style="${scalingStyle}"`;
      }

      return `<svg${nextAttrs}>`;
    });
}

export default function MoleculeSVG({ svg, alt, maxWidth = 360 }: Props) {
  if (!svg) {
    return (
      <div
        role="img"
        aria-label={`${alt} unavailable`}
        className="muted"
        style={{
          minHeight: 180,
          border: "var(--hairline)",
          display: "grid",
          placeItems: "center",
          background: "var(--bg-subtle)",
          fontSize: 13,
        }}
      >
        No structure image available
      </div>
    );
  }

  return (
    <div
      className="molecule-svg-host"
      role="img"
      aria-label={alt}
      style={{
        maxWidth,
        width: "100%",
        overflow: "hidden",
        background: "#f8fafc",
        border: "var(--hairline)",
      }}
      dangerouslySetInnerHTML={{ __html: normalizeSvg(svg) }}
    />
  );
}
