import type { SimgAnalysis } from "@/lib/types";
import SimgReferenceFigures from "./SimgReferenceFigures";
import "./simg.css";

interface Props { simg: SimgAnalysis }

export default function SimgEvidence({ simg }: Props) {
  const device = typeof simg.runtime.device === "string" ? simg.runtime.device : "not reported";
  const elapsed = typeof simg.timing.total_ms === "number" ? `${simg.timing.total_ms.toFixed(0)} ms` : "not reported";
  const figureCount = simg.figures?.length ?? 0;

  return (
    <div className="simg-evidence">
      <div className="simg-evidence-head">
        <div>
          <div className="section-num">SIMG* structural evidence</div>
          <h2>Learned stereoelectronic representation</h2>
        </div>
        <span className={`simg-status is-${simg.status}`}>{simg.status}</span>
      </div>

      <div className="simg-audit-strip">
        <span><b>Device</b>{device}</span>
        <span><b>Runtime</b>{elapsed}</span>
        <span><b>Figures</b>{figureCount}/3</span>
      </div>

      {simg.warnings.length > 0 ? (
        <ul className="simg-warnings">
          {simg.warnings.map((warning, index) => <li key={`${warning}-${index}`}>{warning}</li>)}
        </ul>
      ) : null}

      {simg.status === "ready" ? <SimgReferenceFigures figures={simg.figures ?? []} /> : null}

      {simg.status !== "ready" && figureCount === 0 ? (
        <div className="simg-degraded">
          SIMG* evidence is not available for this report. The RDKit and toxicity report sections remain valid independently.
        </div>
      ) : null}

      <details className="simg-provenance">
        <summary>Model provenance</summary>
        <dl>
          <div><dt>Contract</dt><dd>{simg.contract_version}</dd></div>
          <div><dt>Canonical SMILES</dt><dd>{simg.canonical_smiles ?? "not available"}</dd></div>
          <div><dt>Repository commit</dt><dd>{textValue(simg.provenance.repository_commit)}</dd></div>
          <div><dt>LP checkpoint</dt><dd>{checkpointHash(simg.provenance.lp_checkpoint)}</dd></div>
          <div><dt>NBO checkpoint</dt><dd>{checkpointHash(simg.provenance.nbo_checkpoint)}</dd></div>
        </dl>
      </details>
    </div>
  );
}

function textValue(value: unknown): string {
  return typeof value === "string" && value ? value : "not available";
}

function checkpointHash(value: unknown): string {
  if (!value || typeof value !== "object") return "not available";
  return textValue((value as Record<string, unknown>).sha256);
}
