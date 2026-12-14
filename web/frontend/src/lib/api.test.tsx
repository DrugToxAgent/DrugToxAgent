import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { renderHook, waitFor } from "@testing-library/react";
import type { ReactNode } from "react";
import { beforeEach, expect, test, vi } from "vitest";
import {
  fetchDockingSVG,
  getCase,
  useAgents,
  useCase,
  useCases,
  useReport,
  useRunReport,
} from "./api";

const wrapper = ({ children }: { children: ReactNode }) => {
  const qc = new QueryClient({
    defaultOptions: { queries: { retry: false } },
  });

  return <QueryClientProvider client={qc}>{children}</QueryClientProvider>;
};

const mockFetch = vi.fn();
global.fetch = mockFetch as unknown as typeof fetch;

beforeEach(() => {
  mockFetch.mockReset();
});

test("useCases fetches /api/cases", async () => {
  const cases = [
    {
      case_id: "fostamatinib",
      drug_name: "Fostamatinib",
      smiles: "CO",
      target_endpoints: ["DILI"],
      verdict: "toxic",
      top_score: 0.9,
      computed_at: "2026-06-21T00:00:00Z",
      run_id: "run-1",
      phase: "replay",
    },
  ];

  mockFetch.mockResolvedValueOnce({
    ok: true,
    json: async () => cases,
  });

  const { result } = renderHook(() => useCases(), { wrapper });

  await waitFor(() => expect(result.current.isSuccess).toBe(true));
  expect(mockFetch).toHaveBeenCalledWith("/api/cases", {
    headers: { Accept: "application/json" },
  });
  expect(result.current.data).toEqual(cases);
});

test("useCase fetches encoded case id", async () => {
  mockFetch.mockResolvedValueOnce({
    ok: true,
    json: async () => ({ meta: { case_id: "case with space" }, state: {}, derived: {} }),
  });

  const { result } = renderHook(() => useCase("case with space"), { wrapper });

  await waitFor(() => expect(result.current.isSuccess).toBe(true));
  expect(mockFetch).toHaveBeenCalledWith("/api/cases/case%20with%20space", {
    headers: { Accept: "application/json" },
  });
});

test("useRunReport fetches encoded live run report", async () => {
  mockFetch.mockResolvedValueOnce({
    ok: true,
    json: async () => ({ meta: { case_id: "run with space" }, state: {}, derived: {} }),
  });

  const { result } = renderHook(() => useRunReport("run with space"), { wrapper });

  await waitFor(() => expect(result.current.isSuccess).toBe(true));
  expect(mockFetch).toHaveBeenCalledWith("/api/runs/run%20with%20space/report", {
    headers: { Accept: "application/json" },
  });
});

test("useReport fetches report endpoint", async () => {
  mockFetch.mockResolvedValueOnce({
    ok: true,
    json: async () => ({ case_id: "fostamatinib", sections: {} }),
  });

  const { result } = renderHook(() => useReport("fostamatinib"), { wrapper });

  await waitFor(() => expect(result.current.isSuccess).toBe(true));
  expect(mockFetch).toHaveBeenCalledWith("/api/cases/fostamatinib/report", {
    headers: { Accept: "application/json" },
  });
});

test("useAgents fetches agent metadata", async () => {
  const agents = [{ name: "structure", role: "Structure Agent", capabilities: [], color: "#fff" }];
  mockFetch.mockResolvedValueOnce({
    ok: true,
    json: async () => agents,
  });

  const { result } = renderHook(() => useAgents(), { wrapper });

  await waitFor(() => expect(result.current.data).toEqual(agents));
  expect(mockFetch).toHaveBeenCalledWith("/api/agents", {
    headers: { Accept: "application/json" },
  });
});

test("getCase throws backend detail on non-ok response", async () => {
  mockFetch.mockResolvedValueOnce({
    ok: false,
    status: 404,
    json: async () => ({ detail: "Case not found: missing" }),
  });

  await expect(getCase("missing")).rejects.toThrow("Case not found: missing");
});

test("fetchDockingSVG returns raw SVG text", async () => {
  mockFetch.mockResolvedValueOnce({
    ok: true,
    text: async () => "<svg><rect /></svg>",
  });

  await expect(fetchDockingSVG("case with space")).resolves.toBe("<svg><rect /></svg>");
  expect(mockFetch).toHaveBeenCalledWith("/api/cases/case%20with%20space/docking");
});

test("fetchDockingSVG returns null when docking is absent", async () => {
  mockFetch.mockResolvedValueOnce({
    ok: false,
    status: 404,
  });

  await expect(fetchDockingSVG("missing")).resolves.toBeNull();
});

test("fetchDockingSVG throws on non-404 failures", async () => {
  mockFetch.mockResolvedValueOnce({
    ok: false,
    status: 500,
  });

  await expect(fetchDockingSVG("fostamatinib")).rejects.toThrow(
    "Failed to load docking SVG: 500",
  );
});
