import { render, screen } from "@testing-library/react";
import { expect, test } from "vitest";
import DetoxificationBlock from "./DetoxificationBlock";
import type { CaseDerived, DrugToxState } from "@/lib/types";

test("renders the complete secondary solubility ranking contract", () => {
  const state: DrugToxState = {
    run_id: "sol-run",
    smiles: "CCO",
    drug_name: "ethanol",
    target_endpoints: ["DILI"],
    final_toxicity_assessment: { verdict: "toxic", summary: "test" },
    bioisostere_suggestions: [],
  };
  const derived: CaseDerived = {
    molecule_svg_original: "",
    molecule_svg_highlighted: "",
    bioisostere_svgs: [],
    timeline: [],
    debate_matrix: { endpoints: [], advocates: [], cells: {} },
    conflict_narratives: [],
    multi_round_steps: [],
    detox_ranking: {
      solubility: {
        enabled: true,
        status: "complete",
        actual_provider: "rdkit_esol",
        fallback_occurred: true,
        fallback_reason: "admetSAR contract failure",
        group_weights: { solubility: 0.05 },
        within_group_weights: { absolute_logS: 0.8, delta_logS: 0.2 },
        limitations: ["Model-derived estimates; not measured values."],
      },
      contract: { pareto_contract: "Solubility is excluded from Pareto objectives." },
      preselection_roster: [
        { candidate_id: "cand-1", eligibility_status: "selected_for_evaluation" },
        {
          candidate_id: "cand-excluded",
          eligibility_status: "excluded",
          eligibility_failures: ["parent_similarity_below_minimum"],
        },
      ],
      evaluation_cohort_candidate_ids: ["cand-1"],
      ranked: [
        {
          candidate_id: "cand-1",
          pareto_front: 1,
          utility: 0.42,
          final_rank: 1,
          portfolio_score: 0.37,
          constraint_violations: [],
          decision_status: "eligible",
          solubility: {
            provider: "rdkit_esol",
            candidate_logS: -0.8,
            delta_logS: 0.2,
          },
          utility_weights: {
            "solubility::absolute_logS": 0.04,
            "solubility::delta_logS": 0.01,
          },
        },
      ],
    },
  };

  render(<DetoxificationBlock state={state} derived={derived} />);

  expect(screen.getByText("Secondary aqueous solubility")).toBeInTheDocument();
  expect(screen.getAllByText(/rdkit_esol/).length).toBeGreaterThan(0);
  expect(screen.getAllByText(/excluded from Pareto objectives/).length).toBeGreaterThan(0);
  expect(screen.getByText("0.040 / 0.010")).toBeInTheDocument();
  expect(screen.getByText("-0.800")).toBeInTheDocument();
  expect(screen.getByText("+0.200")).toBeInTheDocument();
  expect(screen.getByText("Complete excluded candidate audit: cand-excluded")).toBeInTheDocument();
  expect(screen.getAllByText(/parent_similarity_below_minimum/).length).toBeGreaterThan(0);
});

test("disabled solubility still exposes the complete choice audit", () => {
  const state: DrugToxState = {
    run_id: "sol-disabled",
    smiles: "CCO",
    drug_name: "ethanol",
    target_endpoints: ["DILI"],
  };
  const derived: CaseDerived = {
    molecule_svg_original: "",
    molecule_svg_highlighted: "",
    bioisostere_svgs: [],
    timeline: [],
    debate_matrix: { endpoints: [], advocates: [], cells: {} },
    conflict_narratives: [],
    multi_round_steps: [],
    detox_ranking: {
      solubility: {
        enabled: false,
        status: "disabled",
        status_statement_zh: "未启用、未计算、未参与排序",
        intent_audit: { prompt_id: "api-solubility-choice-v1" },
      },
      contract: {},
      ranked: [],
    },
  };

  render(<DetoxificationBlock state={state} derived={derived} />);

  expect(screen.getByText("未启用、未计算、未参与排序")).toBeInTheDocument();
  expect(screen.getByText("Complete run audit")).toBeInTheDocument();
  expect(screen.getByText(/api-solubility-choice-v1/)).toBeInTheDocument();
});
