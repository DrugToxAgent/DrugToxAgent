import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import type { SimgFigure } from "@/lib/types";
import { decodePngFigure, downloadPngFigure, figureDataUrl } from "./pngAsset";

const bytes = Uint8Array.from([137, 80, 78, 71, 13, 10, 26, 10]);
const figure: SimgFigure = {
  figure_id: "interaction_matrix",
  title: "Interaction matrix",
  mime_type: "image/png",
  data_base64: "iVBORw0KGgo=",
  byte_length: bytes.length,
  sha256: "0".repeat(64),
  width: 1,
  height: 1,
  plotter: "simg.worker.reference-v1",
};

describe("PNG asset transport", () => {
  beforeEach(() => {
    vi.useFakeTimers();
    vi.stubGlobal("URL", {
      ...URL,
      createObjectURL: vi.fn(() => "blob:simg-png"),
      revokeObjectURL: vi.fn(),
    });
  });

  afterEach(() => {
    vi.runOnlyPendingTimers();
    vi.useRealTimers();
    vi.restoreAllMocks();
    vi.unstubAllGlobals();
  });

  it("decodes the exact worker bytes without canvas re-encoding", () => {
    expect(Array.from(decodePngFigure(figure))).toEqual(Array.from(bytes));
  });

  it("builds an unmodified PNG data URL", () => {
    expect(figureDataUrl(figure)).toBe("data:image/png;base64,iVBORw0KGgo=");
  });

  it("rejects a byte-length mismatch", () => {
    expect(() => decodePngFigure({ ...figure, byte_length: 99 })).toThrow("byte length");
  });

  it("downloads the original PNG bytes through a mounted temporary anchor", () => {
    const click = vi.spyOn(HTMLAnchorElement.prototype, "click").mockImplementation(function (this: HTMLAnchorElement) {
      expect(this.isConnected).toBe(true);
      expect(this.download).toBe("simg-interaction_matrix.png");
    });

    downloadPngFigure(figure);

    expect(click).toHaveBeenCalledOnce();
    expect(document.querySelector('a[download="simg-interaction_matrix.png"]')).toBeNull();
    const blob = vi.mocked(URL.createObjectURL).mock.calls[0][0] as Blob;
    expect(blob.type).toBe("image/png");
    expect(blob.size).toBe(bytes.length);
    vi.runAllTimers();
    expect(vi.mocked(URL.revokeObjectURL)).toHaveBeenCalledWith("blob:simg-png");
  });
});
