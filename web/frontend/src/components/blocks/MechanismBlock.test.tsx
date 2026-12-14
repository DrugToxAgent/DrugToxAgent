import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import { expect, test } from "vitest";
import MechanismBlock from "./MechanismBlock";
import type { CaseDerived, DrugToxState } from "@/lib/types";

const state: DrugToxState = {
  run_id: "run-1",
  smiles: "CCO",
  drug_name: "Fostamatinib",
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
};

test("renders docking image endpoint when available", async () => {
  render(<MechanismBlock caseId="fostamatinib" state={state} derived={derived} />);

  expect(await screen.findByText("Docking Pose")).toBeInTheDocument();
  expect(screen.getByAltText("Docking pose for fostamatinib")).toHaveAttribute(
    "src",
    "/api/cases/fostamatinib/docking",
  );
  expect(screen.getByText("Source: data/cases/fostamatinib_docking.svg")).toBeInTheDocument();
});

test("omits docking subsection when image fails to load", async () => {
  render(<MechanismBlock caseId="missing" state={state} derived={derived} />);

  fireEvent.error(screen.getByAltText("Docking pose for missing"));

  await waitFor(() => expect(screen.queryByText("Docking Pose")).not.toBeInTheDocument());
});

test("renders SIMG evidence from the live case state", () => {
  const liveState: DrugToxState = {
    ...state,
    structure_features: {
      simg_analysis: {
        contract_version: "1.0",
        status: "unavailable",
        input_smiles: "CCO",
        canonical_smiles: null,
        atoms: [],
        connectivity: [],
        runtime: {},
        provenance: {},
        warnings: ["worker unavailable; toxicity report continues"],
        errors: [{ code: "worker_unavailable" }],
        timing: {},
      },
    },
  };

  render(<MechanismBlock caseId="live" state={liveState} derived={derived} />);

  expect(screen.getByText("SIMG* structural evidence")).toBeInTheDocument();
  expect(screen.getByText("unavailable")).toBeInTheDocument();
  expect(screen.getByText("worker unavailable; toxicity report continues")).toBeInTheDocument();
});

test("renders registry aggregation details when available", () => {
  const richState: DrugToxState = {
    ...state,
    aggregated_predictions: {
      hepatotoxicity_i: {
        mean_score: 0.77,
        tool_count: 2,
        label: "Hepatotoxicity I",
        category: "organ_toxicity",
        endpoint_class: "primary",
        source_status: "live",
        raw_route: "web",
        components: [{ tool: "ProTox-3.0", score: 0.81, status: "live", raw_route: "web" }],
        predictions: [{ endpoint: "hepatotoxicity_i", tool: "toxCSM", risk: "high", score: 0.73 }],
        reference_evidence: [{ source: "ProTox", title: "Hepatotoxicity model label" }],
        warnings: ["API enqueue failed; web fallback succeeded"],
      },
    },
    toxicity_predictions: [],
  };

  render(<MechanismBlock caseId="fostamatinib" state={richState} derived={derived} />);

  expect(screen.getByText("Hepatotoxicity I")).toBeInTheDocument();
  expect(screen.getByText("primary / organ_toxicity")).toBeInTheDocument();
  expect(screen.getByText("2 tools")).toBeInTheDocument();
  expect(screen.getByText("ProTox-3.0")).toBeInTheDocument();
  expect(screen.getByText("live/web")).toBeInTheDocument();
  expect(screen.getByText("Hepatotoxicity model label")).toBeInTheDocument();
  expect(screen.getByText("API enqueue failed; web fallback succeeded")).toBeInTheDocument();
});

test("renders registry aggregation details when mean score is missing", () => {
  const richState: DrugToxState = {
    ...state,
    aggregated_predictions: {
      hepatotoxicity_i: {
        tool_count: 2,
        label: "Hepatotoxicity I",
        category: "organ_toxicity",
        endpoint_class: "primary",
        components: [{ tool: "ProTox-3.0", score: 0.81, status: "live", raw_route: "web" }],
      },
    },
    toxicity_predictions: [],
  };

  render(<MechanismBlock caseId="fostamatinib" state={richState} derived={derived} />);

  expect(screen.getByText("Hepatotoxicity I")).toBeInTheDocument();
  expect(screen.getByText("primary / organ_toxicity")).toBeInTheDocument();
  expect(screen.getByText("2 tools")).toBeInTheDocument();
  expect(screen.getByText("-")).toBeInTheDocument();
  expect(screen.getByText("ProTox-3.0")).toBeInTheDocument();
});

test("renders matching top-level reference evidence with caps", () => {
  const richState: DrugToxState = {
    ...state,
    aggregated_predictions: {
      hepatotoxicity_i: {
        mean_score: 0.77,
        tool_count: 2,
        label: "Hepatotoxicity I",
        category: "organ_toxicity",
        endpoint_class: "primary",
        warnings: ["warning one", "warning two", "warning three"],
      },
    },
    reference_evidence: [
      {
        endpoint: "hepatotoxicity_i",
        tool: "ProTox",
        status: "live",
        label: "Top-level hepatotoxicity label",
        value: "positive",
        unit: "class",
        confidence: 0.91,
        note: "matched endpoint",
      },
      {
        raw_endpoint: "HEPATOTOXICITY_I",
        tool: "toxCSM",
        status: "live",
        label: "Raw endpoint hepatotoxicity label",
      },
      {
        canonical_endpoint: "hepatotoxicity_i",
        tool: "ADMETlab",
        status: "cached",
        label: "Canonical hepatotoxicity label",
      },
      {
        endpoint: "hepatotoxicity_i",
        tool: "Hidden",
        status: "live",
        label: "Fourth hepatotoxicity label",
      },
      {
        endpoint: "ames_mutagenicity",
        tool: "Ames",
        status: "live",
        label: "Unmatched Ames label",
      },
    ],
    toxicity_predictions: [],
  };

  render(<MechanismBlock caseId="fostamatinib" state={richState} derived={derived} />);

  expect(screen.getByText("Top-level hepatotoxicity label")).toBeInTheDocument();
  expect(screen.getByText("Raw endpoint hepatotoxicity label")).toBeInTheDocument();
  expect(screen.getByText("Canonical hepatotoxicity label")).toBeInTheDocument();
  expect(screen.queryByText("Fourth hepatotoxicity label")).not.toBeInTheDocument();
  expect(screen.queryByText("Unmatched Ames label")).not.toBeInTheDocument();
  expect(screen.getByText("warning one")).toBeInTheDocument();
  expect(screen.getByText("warning two")).toBeInTheDocument();
  expect(screen.queryByText("warning three")).not.toBeInTheDocument();
});

test("caps combined aggregation sources at four rows", () => {
  const richState: DrugToxState = {
    ...state,
    aggregated_predictions: {
      hepatotoxicity_i: {
        mean_score: 0.77,
        tool_count: 5,
        label: "Hepatotoxicity I",
        category: "organ_toxicity",
        endpoint_class: "primary",
        components: [
          { tool: "Source One", score: 0.91 },
          { tool: "Source Two", score: 0.82 },
          { tool: "Source Three", score: 0.73 },
        ],
        predictions: [
          { endpoint: "hepatotoxicity_i", tool: "Source Four", risk: "high", score: 0.64 },
          { endpoint: "hepatotoxicity_i", tool: "Source Five", risk: "moderate", score: 0.55 },
        ],
      },
    },
    toxicity_predictions: [],
  };

  render(<MechanismBlock caseId="fostamatinib" state={richState} derived={derived} />);

  expect(screen.getByText("Source One")).toBeInTheDocument();
  expect(screen.getByText("Source Two")).toBeInTheDocument();
  expect(screen.getByText("Source Three")).toBeInTheDocument();
  expect(screen.getByText("Source Four")).toBeInTheDocument();
  expect(screen.queryByText("Source Five")).not.toBeInTheDocument();
});

test("hides outlier-excluded predictions and aggregation sources", () => {
  const richState: DrugToxState = {
    ...state,
    aggregated_predictions: {
      hepatotoxicity_i: {
        mean_score: 0.5,
        tool_count: 1,
        label: "Hepatotoxicity I",
        category: "organ_toxicity",
        endpoint_class: "primary",
        components: [
          { tool: "ProTox-3.0", score: 0.81, outlier_excluded: true },
          { tool: "ADMETlab 3.0", score: 0.2 },
        ],
      },
    },
    toxicity_predictions: [
      {
        endpoint: "hepatotoxicity_i",
        tool: "ProTox-3.0",
        risk: "high",
        score: 0.81,
        details: { outlier_excluded: true },
      },
      {
        endpoint: "hepatotoxicity_i",
        tool: "toxCSM",
        risk: "low",
        score: 0.2,
      },
    ],
  };

  render(<MechanismBlock caseId="fostamatinib" state={richState} derived={derived} />);

  expect(screen.getByText("ADMETlab 3.0")).toBeInTheDocument();
  expect(screen.getByText("toxCSM")).toBeInTheDocument();
  expect(screen.queryByText("ProTox-3.0")).not.toBeInTheDocument();
});
