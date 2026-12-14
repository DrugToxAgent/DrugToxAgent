import { useQuery } from "@tanstack/react-query";
import type {
  AgentMetadata,
  AnalyzeResponse,
  Case,
  CaseMeta,
  ReportPayload,
  SolubilityIntentAudit,
  SolubilityIntentResponse,
} from "./types";

const JSON_HEADERS = { Accept: "application/json" };

async function fetchJson<T>(path: string): Promise<T> {
  const response = await fetch(path, { headers: JSON_HEADERS });

  if (!response.ok) {
    let message = `Request failed (${response.status})`;
    try {
      const payload = (await response.json()) as { detail?: string };
      if (payload.detail) {
        message = payload.detail;
      }
    } catch {
      // Keep the status-based message when the error body is not JSON.
    }
    throw new Error(message);
  }

  return response.json() as Promise<T>;
}

async function postJson<T>(path: string, body: unknown): Promise<T> {
  const response = await fetch(path, {
    method: "POST",
    headers: { "Content-Type": "application/json", Accept: "application/json" },
    body: JSON.stringify(body),
  });
  if (!response.ok) {
    let message = `Request failed (${response.status})`;
    try {
      const payload = (await response.json()) as { detail?: string };
      if (payload.detail) message = payload.detail;
    } catch {
      // Preserve the status-derived message.
    }
    throw new Error(message);
  }
  return response.json() as Promise<T>;
}

export function classifySolubilityIntent(reply: string) {
  return postJson<SolubilityIntentResponse>("/api/analyze/solubility-intent", { reply });
}

export function startAnalysis(
  input: string,
  endpoints: string[],
  solubilityEnabled: boolean,
  intentAudit: SolubilityIntentAudit,
) {
  return postJson<AnalyzeResponse>("/api/analyze", {
    input,
    endpoints,
    optimization_context: {
      solubility_enabled: solubilityEnabled,
      solubility_intent_audit: intentAudit,
    },
  });
}

export function getCases() {
  return fetchJson<CaseMeta[]>("/api/cases");
}

export function getCase(caseId: string) {
  return fetchJson<Case>(`/api/cases/${encodeURIComponent(caseId)}`);
}

export function getRunReport(runId: string) {
  return fetchJson<Case>(`/api/runs/${encodeURIComponent(runId)}/report`);
}

export function getReport(caseId: string) {
  return fetchJson<ReportPayload>(`/api/cases/${encodeURIComponent(caseId)}/report`);
}

export async function fetchDockingSVG(caseId: string): Promise<string | null> {
  const response = await fetch(`/api/cases/${encodeURIComponent(caseId)}/docking`);
  if (!response.ok) {
    if (response.status === 404) {
      return null;
    }
    throw new Error(`Failed to load docking SVG: ${response.status}`);
  }

  return response.text();
}

export function getAgents() {
  return fetchJson<AgentMetadata[]>("/api/agents");
}

export function useCases() {
  return useQuery({
    queryKey: ["cases"],
    queryFn: getCases,
  });
}

export function useCase(caseId?: string) {
  return useQuery({
    queryKey: ["case", caseId],
    queryFn: () => getCase(caseId!),
    enabled: Boolean(caseId),
  });
}

export function useRunReport(runId?: string, enabled = true) {
  return useQuery({
    queryKey: ["run-report", runId],
    queryFn: () => getRunReport(runId!),
    enabled: Boolean(runId) && enabled,
  });
}

export function useReport(caseId?: string) {
  return useQuery({
    queryKey: ["report", caseId],
    queryFn: () => getReport(caseId!),
    enabled: Boolean(caseId),
  });
}

export function useAgents() {
  return useQuery({
    queryKey: ["agents"],
    queryFn: getAgents,
  });
}
