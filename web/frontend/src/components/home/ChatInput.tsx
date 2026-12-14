import { FormEvent, useState } from "react";
import { useNavigate } from "react-router-dom";
import { classifySolubilityIntent, startAnalysis } from "@/lib/api";
import type { SolubilityIntentAudit } from "@/lib/types";

const DEFAULT_ENDPOINTS = ["DILI", "hERG", "Ames"];
const BAKED_CASES: Record<string, string> = {
  fostamatinib: "fostamatinib",
  "fostamatinibtoxicityassessment": "fostamatinib",
};

function normalizeInput(value: string) {
  return value.trim().toLowerCase().replace(/[^a-z0-9]+/g, "");
}

export default function ChatInput() {
  const [value, setValue] = useState("Fostamatinib toxicity assessment");
  const [pendingInput, setPendingInput] = useState("");
  const [preference, setPreference] = useState("");
  const [phase, setPhase] = useState<"query" | "clarify" | "manual">("query");
  const [unclearCount, setUnclearCount] = useState(0);
  const [intentAudits, setIntentAudits] = useState<SolubilityIntentAudit[]>([]);
  const [manualAudit, setManualAudit] = useState<SolubilityIntentAudit | null>(null);
  const [submitting, setSubmitting] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const navigate = useNavigate();

  const createRun = async (enabled: boolean, audit: SolubilityIntentAudit) => {
    const payload = await startAnalysis(pendingInput, DEFAULT_ENDPOINTS, enabled, audit);
    if (!payload.run_id) throw new Error("Analyze response did not include a run_id");
    navigate(`/run/${payload.run_id}`);
  };

  const handleQuerySubmit = (event: FormEvent) => {
    event.preventDefault();
    const input = value.trim();
    if (!input || submitting) return;

    const bakedCase = BAKED_CASES[normalizeInput(input)];
    if (bakedCase) {
      navigate(`/case/${bakedCase}`);
      return;
    }

    setPendingInput(input);
    setPreference("");
    setUnclearCount(0);
    setIntentAudits([]);
    setManualAudit(null);
    setError(null);
    setPhase("clarify");
  };

  const aggregateAudit = (
    attempts: SolubilityIntentAudit[],
    overrides: Partial<SolubilityIntentAudit> = {},
  ): SolubilityIntentAudit => {
    const latest = attempts[attempts.length - 1];
    return {
      ...latest,
      ...(attempts.length > 1 ? { attempts } : {}),
      ...overrides,
    };
  };

  const switchToManual = (
    attempts: SolubilityIntentAudit[],
    audit: SolubilityIntentAudit,
    fallbackReason?: string,
  ) => {
    const fallback = aggregateAudit(attempts, {
      manual_fallback: true,
      fallback_reason: fallbackReason ?? audit.fallback_reason,
      ...(attempts.length ? { attempts } : {}),
    });
    setManualAudit(fallback);
    setPhase("manual");
  };

  const handleClarification = async (event: FormEvent) => {
    event.preventDefault();
    const reply = preference.trim();
    if (!reply || submitting) return;

    setSubmitting(true);
    setError(null);
    try {
      const result = await classifySolubilityIntent(reply);
      const attempts = [...intentAudits, result.audit];
      setIntentAudits(attempts);
      if (result.decision === "enabled" || result.decision === "disabled") {
        try {
          await createRun(result.decision === "enabled", aggregateAudit(attempts));
        } catch (err) {
          setError(err instanceof Error ? err.message : "Live submission failed");
        }
        return;
      }
      if (result.decision === "unclear" && unclearCount === 0) {
        setUnclearCount(1);
        setPreference("");
        return;
      }
      switchToManual(
        attempts,
        result.audit,
        result.decision === "unclear" ? "intent_remained_unclear" : undefined,
      );
    } catch (err) {
      const fallback: SolubilityIntentAudit = {
        prompt_id: "solubility-intent-v1",
        model: "unavailable",
        raw_response: null,
        structured_response: null,
        manual_fallback: true,
        fallback_reason: "intent_endpoint_unavailable",
      };
      switchToManual([...intentAudits, fallback], fallback);
    } finally {
      setSubmitting(false);
    }
  };

  const handleManualChoice = async (enabled: boolean) => {
    if (submitting || !manualAudit) return;
    setSubmitting(true);
    setError(null);
    try {
      await createRun(enabled, {
        ...manualAudit,
        manual_fallback: true,
        manual_decision: enabled ? "enabled" : "disabled",
      });
    } catch (err) {
      setError(err instanceof Error ? err.message : "Live submission failed");
    } finally {
      setSubmitting(false);
    }
  };

  const resetQuery = () => {
    setPhase("query");
    setPendingInput("");
    setPreference("");
    setError(null);
  };

  if (phase === "manual") {
    return (
      <div style={{ display: "grid", gap: 10 }}>
        <div className="section-num">Solubility preference</div>
        <fieldset style={{ border: 0, padding: 0, margin: 0, display: "grid", gap: 8 }}>
          <legend style={{ padding: 0, marginBottom: 8 }}>
            Should this detox optimization consider aqueous solubility?
          </legend>
          <div role="group" aria-label="Solubility choice" style={{ display: "flex", gap: 8 }}>
            <button type="button" disabled={submitting} onClick={() => handleManualChoice(true)}>
              Consider
            </button>
            <button type="button" disabled={submitting} onClick={() => handleManualChoice(false)}>
              Do not consider
            </button>
          </div>
        </fieldset>
        <button type="button" onClick={resetQuery} disabled={submitting} style={{ justifySelf: "start" }}>
          Change query
        </button>
        {error ? <div className="mono readable-meta" style={{ color: "var(--risk-high)" }}>{error}</div> : null}
      </div>
    );
  }

  if (phase === "clarify") {
    return (
      <form onSubmit={handleClarification} style={{ display: "grid", gap: 8 }}>
        <label htmlFor="solubility-preference">
          {unclearCount === 0
            ? "Should this detox optimization consider aqueous solubility?"
            : "Please clarify whether aqueous solubility should be considered."}
        </label>
        <div style={{ display: "flex", gap: 8, alignItems: "stretch" }}>
          <input
            id="solubility-preference"
            aria-label="Solubility preference"
            value={preference}
            onChange={(event) => setPreference(event.target.value)}
            disabled={submitting}
            style={{ flex: 1, minWidth: 0, height: 38 }}
          />
          <button type="submit" disabled={submitting || !preference.trim()}>
            {submitting ? "Checking" : "Continue"}
          </button>
        </div>
        <button type="button" onClick={resetQuery} disabled={submitting} style={{ justifySelf: "start" }}>
          Change query
        </button>
        {error ? <div className="mono readable-meta" style={{ color: "var(--risk-high)" }}>{error}</div> : null}
      </form>
    );
  }

  return (
    <form onSubmit={handleQuerySubmit} style={{ display: "grid", gap: 8 }}>
      <label className="section-num" htmlFor="case-query">
        Live Query
      </label>
      <div style={{ display: "flex", gap: 8, alignItems: "stretch" }}>
        <input
          id="case-query"
          value={value}
          onChange={(event) => setValue(event.target.value)}
          disabled={submitting}
          placeholder="Paste a SMILES or enter a drug name"
          style={{ flex: 1, minWidth: 0, height: 38 }}
        />
        <button
          type="submit"
          className="mono"
          disabled={submitting}
          style={{
            border: "1px solid var(--accent)",
            background: submitting ? "transparent" : "var(--accent)",
            color: submitting ? "var(--accent)" : "var(--bg)",
            padding: "0 12px",
            fontSize: 12,
            textTransform: "uppercase",
            cursor: submitting ? "wait" : "pointer",
          }}
        >
          {submitting ? "Submitting" : "Analyze"}
        </button>
      </div>
      {error ? (
        <div className="mono readable-meta" style={{ color: "var(--risk-high)" }}>
          {error}
        </div>
      ) : null}
    </form>
  );
}
