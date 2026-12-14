import { render, screen } from "@testing-library/react";
import { describe, expect, test } from "vitest";

import StructureInterpretationSection from "./StructureInterpretationSection";
import type { SimgAnalysis, SimgFigure } from "@/lib/types";

const png = "iVBORw0KGgo=";

function makeFigure(figure_id: SimgFigure["figure_id"], title: string): SimgFigure {
  return {
    figure_id,
    title,
    mime_type: "image/png",
    data_base64: png,
    byte_length: 8,
    sha256: "0".repeat(64),
    width: 1000,
    height: 700,
    plotter: "simg.worker.reference-v1",
  };
}

const readySimg: SimgAnalysis = {
  contract_version: "1.0.0",
  status: "ready",
  input_smiles: "CCO",
  canonical_smiles: "CCO",
  atoms: [],
  connectivity: [],
  figures: [
    makeFigure("interaction_matrix", "Interaction matrix"),
    makeFigure("atomic_charge_graph", "Atomic charge graph"),
    makeFigure("element_simg_graph", "Element and SIMG graph"),
  ],
  runtime: { device: "cpu", worker_version: "0.1.0" },
  provenance: {
    repository_commit: "8667245c",
    lp_checkpoint: { sha256: "lp-hash" },
    nbo_checkpoint: { sha256: "nbo-hash" },
  },
  warnings: ["SIMG* is a learned approximation and requires independent validation."],
  errors: [],
  timing: { total_ms: 120 },
};

describe("StructureInterpretationSection SIMG* reference figures", () => {
  test("renders the three canonical reference figures when ready", () => {
    render(
      <StructureInterpretationSection
        structure={{ figures: [], narrative: "Structure complete.", simg: readySimg }}
      />,
    );

    const images = screen.getAllByRole("img");
    expect(images.map((image) => image.getAttribute("alt"))).toEqual([
      "Interaction matrix",
      "Atomic charge graph",
      "Element and SIMG graph",
    ]);
    expect(images[0]).toHaveAttribute("src", `data:image/png;base64,${png}`);
    expect(screen.getAllByRole("button", { name: /download original png/i })).toHaveLength(3);
  });

  test("does not render any interactive node or matrix views", () => {
    render(
      <StructureInterpretationSection
        structure={{ figures: [], narrative: "Structure complete.", simg: readySimg }}
      />,
    );

    expect(screen.queryByRole("heading", { name: "SIMG graph" })).not.toBeInTheDocument();
    expect(screen.queryByLabelText("Matrix probability threshold")).not.toBeInTheDocument();
    expect(
      screen.queryByRole("img", { name: "Directed SIMG interaction probability matrix" }),
    ).not.toBeInTheDocument();
    expect(screen.queryByRole("button", { name: "Export SIMG graph as SVG" })).not.toBeInTheDocument();
  });

  test("degraded worker status remains visible without reference figures", () => {
    render(
      <StructureInterpretationSection
        structure={{
          figures: [],
          narrative: "Structure complete.",
          simg: { ...readySimg, status: "timeout", figures: [], warnings: ["worker timeout"] },
        }}
      />,
    );

    expect(screen.getByText("timeout", { selector: ".simg-status" })).toBeInTheDocument();
    expect(screen.getByText("worker timeout")).toBeInTheDocument();
    expect(screen.getByText(/SIMG\* evidence is not available/)).toBeInTheDocument();
  });
});
