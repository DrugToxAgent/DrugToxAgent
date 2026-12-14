import { useMemo, useState } from "react";

import type { SimgFigure } from "@/lib/types";
import { downloadPngFigure, figureDataUrl } from "./pngAsset";

interface Props {
  figures: SimgFigure[];
}

const ORDER: SimgFigure["figure_id"][] = [
  "interaction_matrix",
  "atomic_charge_graph",
  "element_simg_graph",
];

export default function SimgReferenceFigures({ figures }: Props) {
  const orderedFigures = useMemo(
    () => ORDER.map((figureId) => figures.find((figure) => figure.figure_id === figureId)).filter(Boolean) as SimgFigure[],
    [figures],
  );

  if (orderedFigures.length === 0) return null;

  return (
    <section className="simg-reference" aria-labelledby="simg-reference-heading">
      <div className="simg-reference-heading">
        <div>
          <div className="section-num">Reference figures</div>
          <h3 id="simg-reference-heading">SIMG* output figures</h3>
        </div>
        <span>{orderedFigures.length}/3 available</span>
      </div>
      <div className="simg-reference-list">
        {orderedFigures.map((figure) => <ReferenceFigure key={figure.figure_id} figure={figure} />)}
      </div>
    </section>
  );
}

function ReferenceFigure({ figure }: { figure: SimgFigure }) {
  const [scale, setScale] = useState(1);
  const [offset, setOffset] = useState({ x: 0, y: 0 });
  const [drag, setDrag] = useState<{ x: number; y: number } | null>(null);
  const imageStyle = {
    transform: `translate(${offset.x}px, ${offset.y}px) scale(${scale})`,
  };

  const zoom = (delta: number) => {
    setScale((value) => Math.max(0.5, Math.min(4, Number((value + delta).toFixed(2)))));
  };
  const reset = () => {
    setScale(1);
    setOffset({ x: 0, y: 0 });
  };

  return (
    <article className="simg-reference-figure">
      <header className="simg-reference-figure-head">
        <div>
          <h4>{figure.title}</h4>
          <span>{figure.width} x {figure.height} px - {figure.plotter}</span>
        </div>
        <div className="simg-chart-actions" aria-label={`${figure.title} tools`}>
          <button type="button" title="Zoom in" aria-label={`Zoom in ${figure.title}`} onClick={() => zoom(0.2)}>+</button>
          <button type="button" title="Zoom out" aria-label={`Zoom out ${figure.title}`} onClick={() => zoom(-0.2)}>-</button>
          <button type="button" title="Reset view" aria-label={`Reset ${figure.title}`} onClick={reset}>1:1</button>
          <button type="button" aria-label={`Download original PNG for ${figure.title}`} onClick={() => downloadPngFigure(figure)}>PNG</button>
        </div>
      </header>
      <div
        className="simg-reference-canvas"
        onPointerDown={(event) => {
          event.currentTarget.setPointerCapture(event.pointerId);
          setDrag({ x: event.clientX - offset.x, y: event.clientY - offset.y });
        }}
        onPointerMove={(event) => {
          if (!drag) return;
          setOffset({ x: event.clientX - drag.x, y: event.clientY - drag.y });
        }}
        onPointerUp={() => setDrag(null)}
        onPointerCancel={() => setDrag(null)}
        onDoubleClick={reset}
        onWheel={(event) => {
          event.preventDefault();
          zoom(event.deltaY < 0 ? 0.1 : -0.1);
        }}
      >
        <img
          className="simg-reference-image"
          src={figureDataUrl(figure)}
          alt={figure.title}
          draggable={false}
          style={imageStyle}
        />
      </div>
    </article>
  );
}
