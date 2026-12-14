import type { SimgFigure } from "@/lib/types";

export function figureDataUrl(figure: SimgFigure): string {
  return `data:${figure.mime_type};base64,${figure.data_base64}`;
}

export function decodePngFigure(figure: SimgFigure): Uint8Array {
  const binary = window.atob(figure.data_base64);
  const bytes = Uint8Array.from(binary, (character) => character.charCodeAt(0));
  if (bytes.byteLength !== figure.byte_length) {
    throw new Error(`PNG byte length mismatch for ${figure.figure_id}`);
  }
  return bytes;
}

export function downloadPngFigure(figure: SimgFigure): void {
  const bytes = decodePngFigure(figure);
  const buffer = new ArrayBuffer(bytes.byteLength);
  new Uint8Array(buffer).set(bytes);
  const blob = new Blob([buffer], { type: "image/png" });
  const url = URL.createObjectURL(blob);
  const link = document.createElement("a");
  link.href = url;
  link.download = `simg-${figure.figure_id}.png`;
  link.style.display = "none";
  document.body.appendChild(link);
  link.click();
  link.remove();
  window.setTimeout(() => URL.revokeObjectURL(url), 0);
}
