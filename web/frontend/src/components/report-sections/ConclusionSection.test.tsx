import { render, screen } from "@testing-library/react";
import { expect, test } from "vitest";

import ConclusionSection from "./ConclusionSection";

test("renders formal toxicity risk separately from per-tool model confidence", () => {
  render(
    <ConclusionSection
      conclusion={{
        verdict: "inconclusive",
        overall_risk_index: null,
        overall_normalized_toxicity_score: null,
        toxicity_summary_status: "incomplete",
        confidence: 0.7,
        overall_probability: null,
        per_endpoint: {
          dili: {
            status: "complete",
            standardized_toxicity_risk: 0.2,
            model_confidence_by_tool: { "ADMETlab 3.0": null, toxCSM: 0.8 },
            final_tool_roster: ["ADMETlab 3.0", "toxCSM"],
            aggregation_method: "median(valid tool risks); minimum_valid_tools=2",
          },
          herg: {
            status: "incomplete",
            standardized_toxicity_risk: null,
            model_confidence_by_tool: {},
            final_tool_roster: [],
            aggregation_method: "median(valid tool risks); minimum_valid_tools=2",
          },
        },
        summary: "Five-endpoint panel is incomplete.",
      }}
    />,
  );

  expect(screen.getByText("Standardized toxicity risk")).toBeInTheDocument();
  expect(screen.getByText("Model confidence by tool")).toBeInTheDocument();
  expect(screen.getByText("0.200")).toBeInTheDocument();
  expect(screen.getAllByText("NA").length).toBeGreaterThan(0);
  expect(screen.getByText(/toxCSM: 0.800/)).toBeInTheDocument();
});
