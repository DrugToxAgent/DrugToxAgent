import { render, screen, within } from "@testing-library/react";
import StructuredSummary, { parseStructuredSummary } from "./StructuredSummary";

const consensusSummary = `Consensus assessment for Fostamatinib:
  Verdict: toxic (no conflicts)
  Endpoints: 41
  acute_oral_ld50_mg_per_kg: low_risk
  acute_toxicity_class: high_risk
  crustacean: moderate_risk`;

test("parses consensus summary metrics separately from endpoint risks", () => {
  const parsed = parseStructuredSummary(consensusSummary);

  expect(parsed.prose).toEqual(["Consensus assessment for Fostamatinib"]);
  expect(parsed.metrics).toEqual([
    { key: "Verdict", value: "toxic (no conflicts)" },
    { key: "Endpoints", value: "41" },
  ]);
  expect(parsed.endpoints).toEqual([
    { endpoint: "acute_oral_ld50_mg_per_kg", risk: "low_risk" },
    { endpoint: "acute_toxicity_class", risk: "high_risk" },
    { endpoint: "crustacean", risk: "moderate_risk" },
  ]);
});

test("renders endpoint risks as separate readable rows", () => {
  render(<StructuredSummary text={consensusSummary} />);

  expect(screen.getByText("Consensus assessment for Fostamatinib")).toBeInTheDocument();
  expect(screen.getByText("toxic (no conflicts)")).toBeInTheDocument();

  const riskGrid = screen.getByTestId("endpoint-risk-grid");
  expect(within(riskGrid).getAllByTestId("endpoint-risk-row")).toHaveLength(3);
  expect(within(riskGrid).getByText("acute_oral_ld50_mg_per_kg")).toBeInTheDocument();
  expect(within(riskGrid).getByText("high_risk")).toBeInTheDocument();
});
