import { fireEvent, render, screen } from "@testing-library/react";
import { describe, expect, it } from "vitest";

import type { SimgFigure } from "@/lib/types";
import SimgReferenceFigures from "./SimgReferenceFigures";

const png = "iVBORw0KGgo=";
const figures: SimgFigure[] = [
  makeFigure("interaction_matrix", "Interaction matrix"),
  makeFigure("atomic_charge_graph", "Atomic charge graph"),
  makeFigure("element_simg_graph", "Element and SIMG graph"),
];

describe("SimgReferenceFigures", () => {
  it("shows all three canonical worker figures in order", () => {
    render(<SimgReferenceFigures figures={figures} />);

    const images = screen.getAllByRole("img");
    expect(images.map((image) => image.getAttribute("alt"))).toEqual([
      "Interaction matrix",
      "Atomic charge graph",
      "Element and SIMG graph",
    ]);
    expect(images[0]).toHaveAttribute("src", `data:image/png;base64,${png}`);
    expect(screen.getAllByRole("button", { name: /download original png/i })).toHaveLength(3);
  });

  it("supports independent zoom and reset controls", () => {
    render(<SimgReferenceFigures figures={[figures[0]]} />);

    const image = screen.getByRole("img");
    fireEvent.click(screen.getByRole("button", { name: /zoom in interaction matrix/i }));
    expect(image).toHaveStyle({ transform: "translate(0px, 0px) scale(1.2)" });
    fireEvent.click(screen.getByRole("button", { name: /reset interaction matrix/i }));
    expect(image).toHaveStyle({ transform: "translate(0px, 0px) scale(1)" });
  });

  it("does not render a placeholder when no canonical figures are available", () => {
    const { container } = render(<SimgReferenceFigures figures={[]} />);
    expect(container).toBeEmptyDOMElement();
  });
});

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
