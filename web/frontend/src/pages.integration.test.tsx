import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import { MemoryRouter } from "react-router-dom";
import { beforeEach, expect, test, vi } from "vitest";
import App from "./App";
import type { AgentMetadata, Case, CaseMeta, ReportPayload } from "@/lib/types";

const caseMeta: CaseMeta = {
  case_id: "fostamatinib",
  drug_name: "Fostamatinib",
  smiles: "COC(=O)OCCN1C(=O)c2cc(Nc3ccc(N4CCNCC4)cc3)ccc2C1=O",
  target_endpoints: ["DILI", "hERG", "Ames"],
  verdict: "toxic",
  top_score: 0,
  computed_at: "2026-06-21T17:39:27.498496+00:00",
  run_id: "20260621-173703-fostamat",
  phase: "replay",
};

const casePayload: Case = {
  meta: caseMeta,
  state: {
    run_id: caseMeta.run_id,
    smiles: caseMeta.smiles,
    drug_name: caseMeta.drug_name,
    target_endpoints: caseMeta.target_endpoints,
    agent_status: {
      literature: { status: "completed" },
      structure: { status: "completed" },
      toxicity: { status: "completed" },
      consensus: { status: "completed" },
    },
    structure_features: {
      descriptors: {
        molecular_weight: 424.457,
        logp: 2.2188,
        tpsa: 100.21,
        hbond_acceptors: 8,
        hbond_donors: 2,
        ring_count: 4,
      },
      toxicophores: [
        {
          smarts: "c[NH][C,c]",
          name: "brenk_aryl_amine",
          toxicity_type: "unknown",
          severity: "low",
          atom_indices: [12, 13, 14],
        },
      ],
    },
    toxicity_predictions: [
      { endpoint: "hepatotoxicity", tool: "ADMETlab 3.0", risk: "high", score: 0.999 },
    ],
    aggregated_predictions: {
      hepatotoxicity: { mean_score: 0.72, predictions: [] },
    },
    literature_evidence: [
      {
        source: "PubMed",
        title: "Fostamatinib safety profile",
        pmid: "123",
        key_findings: ["Reported adverse events include hepatic enzyme elevation."],
      },
    ],
    final_toxicity_assessment: {
      verdict: "toxic",
      summary: "Integrated evidence supports a toxic verdict.",
      recommendation: "Use caution.",
    },
    bioisostere_suggestions: [],
  },
  derived: {
    molecule_svg_original: "<svg viewBox='0 0 10 10'></svg>",
    molecule_svg_highlighted: "<svg viewBox='0 0 10 10'></svg>",
    bioisostere_svgs: [],
    timeline: [],
    debate_matrix: { endpoints: [], advocates: [], cells: {} },
    conflict_narratives: [],
    multi_round_steps: [],
  },
};

const reportPayload: ReportPayload = {
  case_id: "fostamatinib",
  sections: {
    conclusion: {
      verdict: "toxic",
      overall_risk_index: 0.72,
      confidence: 0.7,
      overall_probability: 0.72,
      per_endpoint: { hepatotoxicity: { probability: 0.72, confidence: "high" } },
      summary: "Integrated evidence supports a toxic verdict.",
      recommendation: "Use caution.",
    },
    literature: {
      left_column: ["Fostamatinib safety profile [PMID: 123]"],
      right_column: [],
    },
    structure_interpretation: {
      figures: [
        {
          id: "toxicophore",
          title: "Toxicophore alerts (1 matches)",
          svg: "<svg viewBox='0 0 10 10'></svg>",
          caption: "brenk_aryl_amine",
        },
      ],
      narrative: "Structural analysis identified 1 toxicophore alert(s).",
    },
    bioisostere_result: {
      title: "Historical Optimization Replay",
      result_svg: "",
      summary: "No historical optimization candidates were stored in this replay.",
    },
    multi_round_steps: {
      rounds: [],
      debate_matrix: { endpoints: [], advocates: [], cells: {} },
      conflict_narratives: [],
    },
  },
};

const agents: AgentMetadata[] = [
  { name: "structure", role: "Structure Agent", capabilities: ["toxicophore detection"], color: "#2f6f73" },
  { name: "toxicity", role: "Toxicity Prediction Agent", capabilities: ["risk scoring"], color: "#8f4f2f" },
];

const mockFetch = vi.fn();
global.fetch = mockFetch as unknown as typeof fetch;

class MockEventSource {
  url: string;
  close = vi.fn();
  addEventListener = vi.fn();

  constructor(url: string) {
    this.url = url;
  }
}

global.EventSource = MockEventSource as unknown as typeof EventSource;

function renderAt(path: string) {
  const qc = new QueryClient({ defaultOptions: { queries: { retry: false } } });
  return render(
    <QueryClientProvider client={qc}>
      <MemoryRouter initialEntries={[path]}>
        <App />
      </MemoryRouter>
    </QueryClientProvider>
  );
}

beforeEach(() => {
  mockFetch.mockReset();
  mockFetch.mockImplementation((input: RequestInfo | URL) => {
    const url = String(input);
    if (url === "/api/cases") return Promise.resolve({ ok: true, json: async () => [caseMeta] });
    if (url === "/api/cases/fostamatinib") return Promise.resolve({ ok: true, json: async () => casePayload });
    if (url === "/api/cases/fostamatinib/report") return Promise.resolve({ ok: true, json: async () => reportPayload });
    if (url === "/api/agents") return Promise.resolve({ ok: true, json: async () => agents });
    return Promise.resolve({ ok: false, status: 404, json: async () => ({ detail: "missing" }) });
  });
});

test("home renders baked case card and agents", async () => {
  renderAt("/");

  expect(await screen.findByRole("heading", { name: "DrugToxAgent Workbench" })).toBeInTheDocument();
  expect(await screen.findByRole("heading", { level: 3, name: "Fostamatinib" })).toBeInTheDocument();
  expect(await screen.findByText("Structure Agent")).toBeInTheDocument();
});

test("chat input clarifies solubility before creating a live run", async () => {
  mockFetch.mockImplementation((input: RequestInfo | URL, init?: RequestInit) => {
    const url = String(input);
    if (url === "/api/cases") return Promise.resolve({ ok: true, json: async () => [caseMeta] });
    if (url === "/api/agents") return Promise.resolve({ ok: true, json: async () => agents });
    if (url === "/api/analyze/solubility-intent" && init?.method === "POST") {
      return Promise.resolve({
        ok: true,
        json: async () => ({
          decision: "enabled",
          audit: {
            prompt_id: "solubility-intent-v1",
            model: "model",
            raw_response: '{"decision":"enabled"}',
            structured_response: { decision: "enabled" },
            manual_fallback: false,
            fallback_reason: null,
          },
        }),
      });
    }
    if (url === "/api/analyze" && init?.method === "POST") {
      return Promise.resolve({ ok: true, json: async () => ({ run_id: "run-123" }) });
    }
    return Promise.resolve({ ok: false, status: 404, json: async () => ({ detail: "missing" }) });
  });

  renderAt("/");

  const input = await screen.findByLabelText("Live Query");
  fireEvent.change(input, { target: { value: "CCO" } });
  fireEvent.click(screen.getByRole("button", { name: "Analyze" }));

  expect(await screen.findByText("Should this detox optimization consider aqueous solubility?")).toBeInTheDocument();
  expect(mockFetch).not.toHaveBeenCalledWith("/api/analyze", expect.anything());

  fireEvent.change(screen.getByLabelText("Solubility preference"), {
    target: { value: "Yes, consider it" },
  });
  fireEvent.click(screen.getByRole("button", { name: "Continue" }));

  await waitFor(() => {
    const analyzeCall = mockFetch.mock.calls.find(([url]) => String(url) === "/api/analyze");
    expect(analyzeCall).toBeTruthy();
    const body = JSON.parse(String((analyzeCall?.[1] as RequestInit).body));
    expect(body).toEqual({
      input: "CCO",
      endpoints: ["DILI", "hERG", "Ames"],
      optimization_context: {
        solubility_enabled: true,
        solubility_intent_audit: expect.objectContaining({
          prompt_id: "solubility-intent-v1",
          manual_fallback: false,
        }),
      },
    });
  });
});

test("two unclear intent responses fall back to a manual binary choice", async () => {
  mockFetch.mockImplementation((input: RequestInfo | URL, init?: RequestInit) => {
    const url = String(input);
    if (url === "/api/cases") return Promise.resolve({ ok: true, json: async () => [caseMeta] });
    if (url === "/api/agents") return Promise.resolve({ ok: true, json: async () => agents });
    if (url === "/api/analyze/solubility-intent" && init?.method === "POST") {
      return Promise.resolve({
        ok: true,
        json: async () => ({
          decision: "unclear",
          audit: {
            prompt_id: "solubility-intent-v1",
            model: "model",
            raw_response: '{"decision":"unclear"}',
            structured_response: { decision: "unclear" },
            manual_fallback: false,
            fallback_reason: null,
          },
        }),
      });
    }
    if (url === "/api/analyze" && init?.method === "POST") {
      return Promise.resolve({ ok: true, json: async () => ({ run_id: "run-manual" }) });
    }
    return Promise.resolve({ ok: false, status: 404, json: async () => ({ detail: "missing" }) });
  });

  renderAt("/");
  fireEvent.change(await screen.findByLabelText("Live Query"), { target: { value: "CCN" } });
  fireEvent.click(screen.getByRole("button", { name: "Analyze" }));

  fireEvent.change(await screen.findByLabelText("Solubility preference"), { target: { value: "Maybe" } });
  fireEvent.click(screen.getByRole("button", { name: "Continue" }));
  expect(await screen.findByText("Please clarify whether aqueous solubility should be considered.")).toBeInTheDocument();

  fireEvent.change(screen.getByLabelText("Solubility preference"), { target: { value: "Still unsure" } });
  fireEvent.click(screen.getByRole("button", { name: "Continue" }));

  fireEvent.click(await screen.findByRole("button", { name: "Do not consider" }));

  await waitFor(() => {
    const analyzeCall = mockFetch.mock.calls.find(([url]) => String(url) === "/api/analyze");
    expect(analyzeCall).toBeTruthy();
    const body = JSON.parse(String((analyzeCall?.[1] as RequestInit).body));
    expect(body.optimization_context.solubility_enabled).toBe(false);
    expect(body.optimization_context.solubility_intent_audit.manual_fallback).toBe(true);
    expect(body.optimization_context.solubility_intent_audit.attempts).toHaveLength(2);
  });
});

test("intent service failure switches to manual choice without creating a run", async () => {
  mockFetch.mockImplementation((input: RequestInfo | URL, init?: RequestInit) => {
    const url = String(input);
    if (url === "/api/cases") return Promise.resolve({ ok: true, json: async () => [caseMeta] });
    if (url === "/api/agents") return Promise.resolve({ ok: true, json: async () => agents });
    if (url === "/api/analyze/solubility-intent" && init?.method === "POST") {
      return Promise.resolve({ ok: false, status: 503, json: async () => ({ detail: "unavailable" }) });
    }
    if (url === "/api/analyze" && init?.method === "POST") {
      return Promise.resolve({ ok: true, json: async () => ({ run_id: "run-manual" }) });
    }
    return Promise.resolve({ ok: false, status: 404, json: async () => ({ detail: "missing" }) });
  });

  renderAt("/");
  fireEvent.change(await screen.findByLabelText("Live Query"), { target: { value: "CCC" } });
  fireEvent.click(screen.getByRole("button", { name: "Analyze" }));
  fireEvent.change(await screen.findByLabelText("Solubility preference"), { target: { value: "Yes" } });
  fireEvent.click(screen.getByRole("button", { name: "Continue" }));

  expect(await screen.findByRole("button", { name: "Consider" })).toBeInTheDocument();
  expect(mockFetch).not.toHaveBeenCalledWith("/api/analyze", expect.anything());

  fireEvent.click(screen.getByRole("button", { name: "Consider" }));
  await waitFor(() => {
    const analyzeCall = mockFetch.mock.calls.find(([url]) => String(url) === "/api/analyze");
    const body = JSON.parse(String((analyzeCall?.[1] as RequestInit).body));
    expect(body.optimization_context.solubility_enabled).toBe(true);
    expect(body.optimization_context.solubility_intent_audit.fallback_reason).toBe(
      "intent_endpoint_unavailable",
    );
  });
});

test("formal run failure is not misreported as an intent fallback", async () => {
  mockFetch.mockImplementation((input: RequestInfo | URL, init?: RequestInit) => {
    const url = String(input);
    if (url === "/api/cases") return Promise.resolve({ ok: true, json: async () => [caseMeta] });
    if (url === "/api/agents") return Promise.resolve({ ok: true, json: async () => agents });
    if (url === "/api/analyze/solubility-intent" && init?.method === "POST") {
      return Promise.resolve({
        ok: true,
        json: async () => ({
          decision: "enabled",
          audit: {
            prompt_id: "solubility-intent-v1",
            model: "model",
            raw_response: '{"decision":"enabled"}',
            structured_response: { decision: "enabled" },
            manual_fallback: false,
            fallback_reason: null,
          },
        }),
      });
    }
    if (url === "/api/analyze" && init?.method === "POST") {
      return Promise.resolve({
        ok: false,
        status: 503,
        json: async () => ({ detail: "run service unavailable" }),
      });
    }
    return Promise.resolve({ ok: false, status: 404, json: async () => ({ detail: "missing" }) });
  });

  renderAt("/");
  fireEvent.change(await screen.findByLabelText("Live Query"), { target: { value: "CCCl" } });
  fireEvent.click(screen.getByRole("button", { name: "Analyze" }));
  fireEvent.change(await screen.findByLabelText("Solubility preference"), { target: { value: "Yes" } });
  fireEvent.click(screen.getByRole("button", { name: "Continue" }));

  expect(await screen.findByText("run service unavailable")).toBeInTheDocument();
  expect(screen.queryByRole("button", { name: "Consider" })).not.toBeInTheDocument();
  expect(screen.getByLabelText("Solubility preference")).toBeInTheDocument();
});

test("case page renders all six blocks and empty replay states", async () => {
  renderAt("/case/fostamatinib");

  expect(await screen.findByRole("heading", { level: 1, name: "Fostamatinib" })).toBeInTheDocument();
  expect(screen.getByText(/No timing data in this replay artifact/i)).toBeInTheDocument();
  expect(screen.getByText(/No Endpoint Conflicts/i)).toBeInTheDocument();
  expect(screen.getByText(/Per-Endpoint Risk Scores/i)).toBeInTheDocument();
  expect(screen.getByText(/No historical optimization candidates/i)).toBeInTheDocument();
});

test("report page renders five sections and empty debate message", async () => {
  renderAt("/case/fostamatinib/report");

  expect(await screen.findByRole("heading", { name: "Toxicity Report" })).toBeInTheDocument();
  expect(screen.getByText(/Toxicity Ruling/i)).toBeInTheDocument();
  expect(screen.getByText(/Evidence Summary/i)).toBeInTheDocument();
  expect(screen.getByText(/Mechanism & Figures/i)).toBeInTheDocument();
  expect(
    screen.getByText(/No historical optimization figure was stored in this replay artifact/i),
  ).toBeInTheDocument();
  expect(screen.getByText(/No debate rounds were run/i)).toBeInTheDocument();
});

test("methods page renders DAG placeholder and agents", async () => {
  renderAt("/methods");

  expect(await screen.findByRole("heading", { name: "DrugToxAgent Architecture" })).toBeInTheDocument();
  expect(screen.getByText(/Entry fans out to Structure and Literature Agents/i)).toBeInTheDocument();
  await waitFor(() => expect(screen.getByText("Toxicity Prediction Agent")).toBeInTheDocument());
});
