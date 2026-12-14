import { render, screen } from "@testing-library/react";
import { expect, test } from "vitest";
import BioisostereResultSection from "./BioisostereResultSection";

test("renders the solubility audit in the formal report", () => {
  render(
    <BioisostereResultSection
      result={{
        title: "Optimization",
        result_svg: "",
        summary: "One candidate ranked.",
        solubility_audit: {
          enabled: true,
          status: "complete",
          actual_provider: "admetsar2",
          group_weights: { solubility: 0.05 },
          within_group_weights: { absolute_logS: 0.8, delta_logS: 0.2 },
        },
        ranking_contract: {
          pareto_contract: "Solubility is excluded from Pareto objectives.",
        },
        optimization_candidates: [
          { candidate_id: "candidate-formal-1", eligibility_status: "selected_for_evaluation" },
          {
            candidate_id: "candidate-formal-excluded",
            eligibility_status: "excluded",
            eligibility_failures: ["sa_above_maximum"],
          },
        ],
        candidate_evaluation_cohort: [{ candidate_id: "candidate-formal-1" }],
        candidate_ranking_results: [
          {
            candidate_id: "candidate-formal-1",
            final_rank: 1,
            solubility: { candidate_logS: -1.2, delta_logS: 0.1 },
            utility_weights: {
              "solubility::absolute_logS": 0.04,
              "solubility::delta_logS": 0.01,
            },
            raw_objectives: { "toxicity::DILI": 0.3 },
          },
        ],
      }}
    />,
  );

  expect(screen.getByText("Secondary aqueous solubility")).toBeInTheDocument();
  expect(screen.getAllByText(/admetsar2/).length).toBeGreaterThan(0);
  expect(screen.getAllByText(/candidate-formal-1/).length).toBeGreaterThan(0);
  expect(screen.getByText(/Complete candidate audit:/)).toBeInTheDocument();
  expect(
    screen.getByText("Complete excluded candidate audit: candidate-formal-excluded"),
  ).toBeInTheDocument();
});
