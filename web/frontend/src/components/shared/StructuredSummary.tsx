import RiskBadge from "@/components/shared/RiskBadge";

interface Props {
  text?: string;
  fallback?: string;
}

type MetricItem = {
  key: string;
  value: string;
};

type EndpointRiskItem = {
  endpoint: string;
  risk: string;
  detail?: string;
};

type ParsedSummary = {
  intro: string[];
  metrics: MetricItem[];
  endpoints: EndpointRiskItem[];
  prose: string[];
};

const METRIC_KEYS = new Set([
  "verdict",
  "clinical verdict",
  "ecotox verdict",
  "overall verdict",
  "endpoints",
  "endpoints assessed",
  "conflicts",
  "conflicts detected",
  "confidence",
  "risk index",
]);

function cleanLabel(value: string) {
  return value.trim().replace(/:$/, "");
}

function parseKeyValue(line: string) {
  const match = line.match(/^([^:]{1,90}):\s*(.+)$/);
  if (!match) return null;
  return { key: cleanLabel(match[1]), value: match[2].trim() };
}

function parseRisk(value: string) {
  const match = value.match(/^(high|moderate|low)(?:_risk)?\b/i);
  if (!match) return null;

  const token = match[0].toLowerCase().includes("_risk")
    ? match[0].toLowerCase()
    : `${match[1].toLowerCase()}_risk`;
  const detail = value
    .slice(match[0].length)
    .trim()
    .replace(/^(--|-|:|\(|\))\s*/, "")
    .replace(/\)\s*$/, "")
    .trim();

  return detail ? { risk: token, detail } : { risk: token };
}

export function parseStructuredSummary(text?: string): ParsedSummary {
  const lines = (text || "")
    .replace(/\r\n/g, "\n")
    .split("\n")
    .map((line) => line.trim())
    .filter(Boolean);

  const parsed: ParsedSummary = { intro: [], metrics: [], endpoints: [], prose: [] };

  for (const line of lines) {
    const pair = parseKeyValue(line);
    if (!pair) {
      parsed.prose.push(cleanLabel(line));
      continue;
    }

    const lowerKey = pair.key.toLowerCase();
    const risk = parseRisk(pair.value);
    if (risk && !METRIC_KEYS.has(lowerKey)) {
      parsed.endpoints.push({ endpoint: pair.key, ...risk });
      continue;
    }

    if (METRIC_KEYS.has(lowerKey)) {
      parsed.metrics.push(pair);
      continue;
    }

    parsed.intro.push(`${pair.key}: ${pair.value}`);
  }

  return parsed;
}

export default function StructuredSummary({ text, fallback = "No summary is available." }: Props) {
  const parsed = parseStructuredSummary(text || fallback);
  const hasStructuredContent = parsed.metrics.length > 0 || parsed.endpoints.length > 0;

  return (
    <div className="structured-summary">
      {parsed.prose.length > 0 ? (
        <div className="structured-summary__prose">
          {parsed.prose.map((line, index) => (
            <p key={`${line}-${index}`}>{line}</p>
          ))}
        </div>
      ) : null}

      {parsed.intro.length > 0 ? (
        <div className="structured-summary__prose">
          {parsed.intro.map((line, index) => (
            <p key={`${line}-${index}`}>{line}</p>
          ))}
        </div>
      ) : null}

      {parsed.metrics.length > 0 ? (
        <div className="structured-summary__metrics" aria-label="summary metrics">
          {parsed.metrics.map((item) => (
            <div key={`${item.key}-${item.value}`} className="structured-summary__metric">
              <div className="structured-summary__metric-label">{item.key}</div>
              <div className="structured-summary__metric-value">{item.value}</div>
            </div>
          ))}
        </div>
      ) : null}

      {parsed.endpoints.length > 0 ? (
        <div className="endpoint-risk-grid" data-testid="endpoint-risk-grid">
          {parsed.endpoints.map((item) => (
            <div key={`${item.endpoint}-${item.risk}`} className="endpoint-risk-item" data-testid="endpoint-risk-row">
              <div className="endpoint-risk-name">{item.endpoint}</div>
              <RiskBadge level={item.risk} />
              {item.detail ? <div className="endpoint-risk-detail">{item.detail}</div> : null}
            </div>
          ))}
        </div>
      ) : null}

      {!hasStructuredContent && parsed.prose.length === 0 && parsed.intro.length === 0 ? (
        <p className="readable-copy">{fallback}</p>
      ) : null}
    </div>
  );
}
