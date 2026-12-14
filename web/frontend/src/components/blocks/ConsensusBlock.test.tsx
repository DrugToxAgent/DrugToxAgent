import { render, screen } from "@testing-library/react";
import { expect, test } from "vitest";
import ConsensusBlock from "./ConsensusBlock";
import type { CaseDerived, DrugToxState } from "@/lib/types";

const derived: CaseDerived = {
  molecule_svg_original: "",
  molecule_svg_highlighted: "",
  bioisostere_svgs: [],
  timeline: [],
  debate_matrix: { endpoints: [], advocates: [], cells: {} },
  conflict_narratives: [],
  multi_round_steps: [],
};

test("renders registry metadata in the top endpoint table", () => {
  const state: DrugToxState = {
    run_id: "run-1",
    smiles: "CCO",
    drug_name: "Fostamatinib",
    target_endpoints: ["DILI"],
    final_toxicity_assessment: { verdict: "toxic", summary: "test" },
    aggregated_predictions: {
      hepatotoxicity_i: {
        mean_score: 0.77,
        tool_count: 2,
        label: "Hepatotoxicity I",
        category: "organ_toxicity",
        endpoint_class: "primary",
      },
    },
  };

  render(<ConsensusBlock state={state} derived={derived} />);

  expect(screen.getByText("Hepatotoxicity I")).toBeInTheDocument();
  expect(screen.getByText("primary")).toBeInTheDocument();
  expect(screen.getByText("organ_toxicity")).toBeInTheDocument();
  expect(screen.getByText("2")).toBeInTheDocument();
});

test("renders registry metadata when mean score is missing", () => {
  const state: DrugToxState = {
    run_id: "run-1",
    smiles: "CCO",
    drug_name: "Fostamatinib",
    target_endpoints: ["DILI"],
    final_toxicity_assessment: { verdict: "toxic", summary: "test" },
    aggregated_predictions: {
      hepatotoxicity_i: {
        tool_count: 2,
        label: "Hepatotoxicity I",
        category: "organ_toxicity",
        endpoint_class: "primary",
      },
    },
  };

  render(<ConsensusBlock state={state} derived={derived} />);

  expect(screen.getByText("Hepatotoxicity I")).toBeInTheDocument();
  expect(screen.getByText("primary")).toBeInTheDocument();
  expect(screen.getByText("organ_toxicity")).toBeInTheDocument();
  expect(screen.getByText("0.00")).toBeInTheDocument();
  expect(screen.getByText("2")).toBeInTheDocument();
});
