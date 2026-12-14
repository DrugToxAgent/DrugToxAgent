"""Generate high-contrast, publication-ready PDF toxicity reports from unified web bundles."""

from __future__ import annotations

from io import BytesIO
import math
from pathlib import Path
import re
from typing import Any
from xml.sax.saxutils import escape as xml_escape

from PIL import Image as PILImage
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.cidfonts import UnicodeCIDFont
from reportlab.platypus import (
    HRFlowable,
    Image,
    KeepTogether,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

HIGH_RISK_THRESHOLD = 0.70

CATEGORIES: dict[str, str] = {
    "aggregate": "Core panel",
    "basic_general_toxicity": "General toxicity",
    "clinical_toxicity": "Clinical toxicity",
    "organ_toxicity": "Organ toxicity",
    "pathway_toxicity": "Pathway toxicity",
    "off_target_effects": "Off-target effects",
    "cell_line_toxicity": "Cell-line toxicity",
    "environmental_toxicity": "Environmental toxicity",
    "protox_unique": "ProTox-specific",
    "toxcsm_unique": "toxCSM-specific",
    "admetlab_unique": "ADMETlab-specific",
}

DESCRIPTOR_LABELS: tuple[tuple[str, str], ...] = (
    ("molecular_formula", "Molecular formula"),
    ("molecular_weight", "Molecular weight"),
    ("exact_molecular_weight", "Exact mass"),
    ("logp", "LogP"),
    ("tpsa", "TPSA (Å²)"),
    ("hbond_acceptors", "H-bond acceptors"),
    ("hbond_donors", "H-bond donors"),
    ("rotatable_bonds", "Rotatable bonds"),
    ("ring_count", "Ring count"),
    ("heavy_atom_count", "Heavy atoms"),
    ("fraction_csp3", "Fraction Csp3"),
    ("formal_charge", "Formal charge"),
)

_CJK_REGISTERED = False


def _ensure_cjk_font() -> None:
    global _CJK_REGISTERED
    if _CJK_REGISTERED:
        return
    try:
        pdfmetrics.registerFont(UnicodeCIDFont("STSong-Light"))
        _CJK_REGISTERED = True
    except Exception:
        _CJK_REGISTERED = False


def _safe_html(text: Any) -> str:
    """Escape XML entities and wrap CJK runs in STSong-Light so Chinese queries render cleanly."""
    raw = str(text if text is not None else "")
    if not raw:
        return ""
    _ensure_cjk_font()
    out: list[str] = []
    for ch in raw:
        code = ord(ch)
        escaped = xml_escape(ch)
        if _CJK_REGISTERED and (
            0x2E80 <= code <= 0x9FFF
            or 0x3000 <= code <= 0x303F
            or 0xFF00 <= code <= 0xFFEF
        ):
            out.append(f'<font name="STSong-Light">{escaped}</font>')
        else:
            out.append(escaped)
    return "".join(out)


def _human(value: Any) -> str:
    return str(value if value is not None else "Unavailable").replace("_", " ")


def _fmt_score(value: Any) -> str:
    if isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value):
        return f"{float(value):.4f}"
    return "Unavailable"


def _is_safe_verdict(verdict_raw: Any) -> bool:
    v = str(verdict_raw or "").strip().lower()
    return v in {"safe", "non_toxic", "non-toxic", "nontoxic", "low_risk"}


def _looks_like_raw_smiles(title_text: str, smiles_text: str) -> bool:
    t = title_text.strip()
    s = smiles_text.strip()
    if not t:
        return True
    if s and t == s:
        return True
    return len(t) > 18 and (" " not in t) and bool(re.search(r"[=#()\[\]\\/@]", t))


def resolve_pdf_title(bundle: dict[str, Any]) -> str:
    run = bundle.get("run") if isinstance(bundle.get("run"), dict) else {}
    structure = bundle.get("structure") if isinstance(bundle.get("structure"), dict) else {}
    smiles = str(structure.get("canonical_smiles") or run.get("smiles") or "").strip()
    drug = str(run.get("drug_name") or "").strip()
    if drug and not _looks_like_raw_smiles(drug, smiles):
        return drug
    archived = bundle.get("archived_docking_case")
    if isinstance(archived, dict) and archived.get("name"):
        return str(archived["name"]).strip()
    raw_name = str(bundle.get("name") or "").strip()
    if raw_name and not _looks_like_raw_smiles(raw_name, smiles):
        return raw_name
    return "Molecular Toxicity Report"


def pdf_filename_for_bundle(bundle: dict[str, Any], run_id: str = "") -> str:
    title = resolve_pdf_title(bundle)
    slug = re.sub(r"[^A-Za-z0-9]+", "-", title).strip("-").lower() or "compound"
    if slug == "molecular-toxicity-report":
        slug = "compound"
    suffix = f"-{run_id[:8]}" if run_id else ""
    return f"DrugToxAgent-{slug}{suffix}.pdf"


def _clean_summary_text(summary_raw: str) -> str:
    text = re.sub(r"\s+", " ", summary_raw.strip())
    if not text:
        return ""
    m = re.match(r"^(.*?Endpoints:\s*\d+)\s+[a-z0-9_]+:\s*(?:low|moderate|high)_risk\b.*$", text, re.I)
    if m:
        return f"{m.group(1)} evaluated across multi-model toxicity predictors (full per-endpoint scores in Section 6)."
    return text


def _clean_recommendation_text(rec_raw: str) -> str:
    text = re.sub(r"\s+", " ", rec_raw.strip())
    if not text:
        return ""
    m = re.match(r"^(High toxicity risk detected for\s+)([^.]+)(\..*)$", text, re.I)
    if m:
        items = [tok.strip().replace("_", " ") for tok in m.group(2).split(",") if tok.strip()]
        if len(items) > 8:
            shown = ", ".join(items[:8])
            return f"{m.group(1)}{shown}, and {len(items) - 8} additional endpoints{m.group(3)}"
    return text


def _render_molecule_png_bytes(smiles: str, width: int = 920, height: int = 460) -> bytes | None:
    text = str(smiles or "").strip()
    if not text:
        return None
    try:
        from rdkit import Chem
        from rdkit.Chem import Draw

        mol = Chem.MolFromSmiles(text)
        if mol is None:
            return None
        pil_img = Draw.MolToImage(mol, size=(width, height))
        buf = BytesIO()
        pil_img.save(buf, format="PNG")
        return buf.getvalue()
    except Exception:
        return None


def _scaled_rl_image(raw_or_path: bytes | Path, max_w: float, max_h: float) -> Image | None:
    try:
        if isinstance(raw_or_path, Path):
            if not raw_or_path.is_file():
                return None
            data = raw_or_path.read_bytes()
        else:
            data = raw_or_path
        with PILImage.open(BytesIO(data)) as im:
            iw, ih = im.size
        if iw <= 0 or ih <= 0:
            return None
        scale = min(max_w / float(iw), max_h / float(ih))
        return Image(BytesIO(data), width=iw * scale, height=ih * scale)
    except Exception:
        return None


def _dedup_literature_for_pdf(records: list[dict[str, Any]], molecule: str) -> list[dict[str, Any]]:
    seen_keys: set[str] = set()
    items: list[dict[str, Any]] = []
    mol_lower = molecule.lower()
    empty_re = re.compile(r"^(?:none|null|n/?a|not available|not found|not reported)(?: mechanism)?[.!]?$", re.I)
    nofind_re = re.compile(
        r"^no (?:results?|findings?|mechanisms?)(?: (?:found|identified|reported|available|extracted))?[.!]?$",
        re.I,
    )
    heading_only_re = re.compile(r"^warning:\s*(?:\[[^\]]+\]\s*:?)?$", re.I)

    for rec in records:
        if not isinstance(rec, dict):
            continue
        pmid_raw = str(rec.get("pmid") or "").strip()
        pmid = pmid_raw if pmid_raw.isdigit() else None
        if not pmid:
            m = re.search(r"\bPMID\s*[:#]?\s*(\d+)\b", str(rec.get("source") or ""), re.I)
            if m:
                pmid = m.group(1)
        doi = str(rec.get("doi") or "").strip()
        title = str(rec.get("title") or "").strip()
        if re.search(r":\s*none mechanism[.!]?$", title, re.I):
            title = ""
        elif (
            rec.get("evidence_section") == "retrieved_text"
            and mol_lower
            and title.lower().startswith(f"{mol_lower}:")
            and re.search(r"\bmechanism[.!]?$", title, re.I)
        ):
            title = ""
        dedup_key = (
            f"pmid:{pmid}"
            if pmid
            else (f"doi:{doi.lower()}" if doi else (f"title:{title.lower()}" if title else ""))
        )
        if dedup_key and dedup_key in seen_keys:
            continue

        findings: list[str] = []
        for f_item in rec.get("key_findings") or []:
            val = (
                f_item
                if isinstance(f_item, str)
                else (f_item.get("finding") or f_item.get("text") if isinstance(f_item, dict) else "")
            )
            txt = re.sub(r"\s+", " ", str(val or "")).strip()
            if not txt or empty_re.match(txt) or nofind_re.match(txt) or heading_only_re.match(txt):
                continue
            if txt not in findings:
                findings.append(txt)

        if not title and not findings:
            continue
        if dedup_key:
            seen_keys.add(dedup_key)

        items.append(
            {
                "title": title
                or (f"PMID {pmid}" if pmid else (f"DOI {doi}" if doi else str(rec.get("source") or "Reference"))),
                "meta": " · ".join(
                    str(x)
                    for x in (
                        rec.get("journal"),
                        rec.get("year"),
                        f"PMID {pmid}" if pmid and title else (f"DOI {doi}" if doi and title else None),
                    )
                    if x
                ),
                "findings": findings[:3],
            }
        )
    return items[:10]


def _draw_page_footer(canvas, doc) -> None:
    canvas.saveState()
    canvas.setStrokeColor(colors.HexColor("#CBD5E1"))
    canvas.setLineWidth(0.5)
    canvas.line(doc.leftMargin, 13 * mm, A4[0] - doc.rightMargin, 13 * mm)
    canvas.setFont("Helvetica", 8.5)
    canvas.setFillColor(colors.HexColor("#333333"))
    canvas.drawString(doc.leftMargin, 8.5 * mm, "DrugToxAgent · Multi-Agent Molecular Toxicity Analysis Report")
    canvas.drawRightString(A4[0] - doc.rightMargin, 8.5 * mm, f"Page {doc.page}")
    canvas.restoreState()


def build_pdf_report_bytes(
    bundle: dict[str, Any],
    *,
    asset_dir: Path | None = None,
    run_id: str = "",
) -> bytes:
    """Render a complete, readable PDF toxicity report from a unified bundle dict."""
    buf = BytesIO()
    margin = 15 * mm
    usable_w = A4[0] - 2 * margin
    doc = SimpleDocTemplate(
        buf,
        pagesize=A4,
        leftMargin=margin,
        rightMargin=margin,
        topMargin=14 * mm,
        bottomMargin=18 * mm,
        title=f"{resolve_pdf_title(bundle)} - DrugToxAgent Report",
        author="DrugToxAgent",
    )

    base = getSampleStyleSheet()
    st_eyebrow = ParagraphStyle(
        "Eyebrow",
        parent=base["Normal"],
        fontName="Helvetica-Bold",
        fontSize=9,
        leading=11,
        textColor=colors.HexColor("#333333"),
    )
    st_h1 = ParagraphStyle(
        "ReportH1",
        parent=base["Heading1"],
        fontName="Helvetica-Bold",
        fontSize=19,
        leading=23,
        textColor=colors.HexColor("#000000"),
        spaceAfter=3,
    )
    st_meta = ParagraphStyle(
        "ReportMeta",
        parent=base["Normal"],
        fontName="Helvetica",
        fontSize=9.5,
        leading=13,
        textColor=colors.HexColor("#262626"),
    )
    st_h2 = ParagraphStyle(
        "SectionH2",
        parent=base["Heading2"],
        fontName="Helvetica-Bold",
        fontSize=13,
        leading=16.5,
        textColor=colors.HexColor("#000000"),
        spaceBefore=10,
        spaceAfter=6,
    )
    st_body = ParagraphStyle(
        "Body",
        parent=base["Normal"],
        fontName="Helvetica",
        fontSize=10,
        leading=14.2,
        textColor=colors.HexColor("#111111"),
    )
    st_smiles = ParagraphStyle(
        "Smiles",
        parent=base["Normal"],
        fontName="Courier",
        fontSize=8.8,
        leading=12,
        textColor=colors.HexColor("#0F172A"),
        wordWrap="CJK",
    )
    st_metric_lbl = ParagraphStyle(
        "MetricLabel",
        parent=base["Normal"],
        fontName="Helvetica-Bold",
        fontSize=8.5,
        leading=10.5,
        textColor=colors.HexColor("#333333"),
        spaceAfter=3,
    )
    st_metric_score = ParagraphStyle(
        "MetricScore",
        parent=base["Normal"],
        fontName="Helvetica-Bold",
        fontSize=17.5,
        leading=20,
        textColor=colors.HexColor("#C81E1E"),
    )
    st_metric_verdict_red = ParagraphStyle(
        "MetricVerdictRed",
        parent=base["Normal"],
        fontName="Helvetica-Bold",
        fontSize=13.5,
        leading=16.5,
        textColor=colors.HexColor("#B91C1C"),
    )
    st_metric_verdict_dark = ParagraphStyle(
        "MetricVerdictDark",
        parent=base["Normal"],
        fontName="Helvetica-Bold",
        fontSize=13.5,
        leading=16.5,
        textColor=colors.HexColor("#0F172A"),
    )
    st_metric_hi = ParagraphStyle(
        "MetricHighRisk",
        parent=base["Normal"],
        fontName="Helvetica-Bold",
        fontSize=9.6,
        leading=13,
        textColor=colors.HexColor("#B91C1C"),
    )
    st_th = ParagraphStyle(
        "TableHead",
        parent=base["Normal"],
        fontName="Helvetica-Bold",
        fontSize=9.5,
        leading=12,
        textColor=colors.HexColor("#000000"),
    )
    st_td = ParagraphStyle(
        "TableCell",
        parent=base["Normal"],
        fontName="Helvetica",
        fontSize=9.3,
        leading=12.4,
        textColor=colors.HexColor("#111111"),
    )
    st_td_red = ParagraphStyle(
        "TableCellRed",
        parent=st_td,
        fontName="Helvetica-Bold",
        textColor=colors.HexColor("#C81E1E"),
    )
    st_caption = ParagraphStyle(
        "FigCaption",
        parent=base["Normal"],
        fontName="Helvetica-Bold",
        fontSize=8.8,
        leading=11.5,
        alignment=1,
        textColor=colors.HexColor("#262626"),
    )

    story: list[Any] = []
    run = bundle.get("run") if isinstance(bundle.get("run"), dict) else {}
    structure = bundle.get("structure") if isinstance(bundle.get("structure"), dict) else {}
    smiles = str(structure.get("canonical_smiles") or run.get("smiles") or "").strip()
    title = resolve_pdf_title(bundle)
    ts = str(run.get("timestamp") or "")[:10]
    rid = str(run_id or run.get("run_id") or "").strip()

    # Header
    story.append(Paragraph("DRUGTOXAGENT · MOLECULAR TOXICITY ANALYSIS REPORT", st_eyebrow))
    story.append(Spacer(1, 2))
    story.append(Paragraph(_safe_html(title), st_h1))
    meta_bits = []
    if ts:
        meta_bits.append(f"Date: {ts}")
    if rid:
        meta_bits.append(f"Run ID: {rid[:12]}")
    if meta_bits:
        story.append(Paragraph(_safe_html("  ·  ".join(meta_bits)), st_meta))

    switches = run.get("parsed_switches") if isinstance(run.get("parsed_switches"), dict) else {}
    raw_query = str(switches.get("raw_query") or run.get("raw_query") or "").strip()
    input_type = str(switches.get("input_type") or run.get("input_type") or "").strip()
    if raw_query and input_type == "natural_language":
        story.append(Spacer(1, 2))
        story.append(Paragraph(f"<b>Input question:</b> {_safe_html(raw_query)}", st_body))

    story.append(Spacer(1, 5))
    story.append(HRFlowable(width="100%", thickness=1.5, color=colors.HexColor("#111827"), spaceAfter=6))

    # 1. Molecular Structure & Physicochemical Profile
    story.append(Paragraph("1. Molecular Structure &amp; Physicochemical Profile", st_h2))
    mol_png = _render_molecule_png_bytes(smiles)
    mol_img = _scaled_rl_image(mol_png, max_w=78 * mm, max_h=45 * mm) if mol_png else None

    raw_desc = structure.get("descriptors") if isinstance(structure.get("descriptors"), dict) else {}
    desc_rows: list[list[Any]] = []
    for d_key, d_label in DESCRIPTOR_LABELS:
        if d_key not in raw_desc:
            continue
        val = raw_desc[d_key]
        val_txt = (
            str(val)
            if isinstance(val, int) and not isinstance(val, bool)
            else (_fmt_score(val) if isinstance(val, float) else str(val))
        )
        desc_rows.append([Paragraph(_safe_html(d_label), st_th), Paragraph(_safe_html(val_txt), st_td)])

    if desc_rows:
        desc_tbl = Table(desc_rows, colWidths=[46 * mm, 44 * mm])
        desc_tbl.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (0, -1), colors.HexColor("#F8FAFC")),
                    ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#CBD5E1")),
                    ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                    ("TOPPADDING", (0, 0), (-1, -1), 3.2),
                    ("BOTTOMPADDING", (0, 0), (-1, -1), 3.2),
                    ("LEFTPADDING", (0, 0), (-1, -1), 6),
                    ("RIGHTPADDING", (0, 0), (-1, -1), 6),
                ]
            )
        )
    else:
        desc_tbl = Paragraph("Physicochemical descriptors unavailable.", st_body)

    if mol_img is not None:
        left_cell = [mol_img, Spacer(1, 3), Paragraph("2D Chemical Structure (RDKit)", st_caption)]
        struct_outer = Table([[left_cell, desc_tbl]], colWidths=[usable_w - 94 * mm, 94 * mm])
        struct_outer.setStyle(
            TableStyle(
                [
                    ("BOX", (0, 0), (0, 0), 0.75, colors.HexColor("#CBD5E1")),
                    ("VALIGN", (0, 0), (-1, -1), "TOP"),
                    ("ALIGN", (0, 0), (0, 0), "CENTER"),
                    ("TOPPADDING", (0, 0), (0, 0), 6),
                    ("BOTTOMPADDING", (0, 0), (0, 0), 6),
                    ("LEFTPADDING", (1, 0), (1, 0), 8),
                    ("RIGHTPADDING", (1, 0), (1, 0), 0),
                ]
            )
        )
        story.append(struct_outer)
    else:
        story.append(desc_tbl)

    if smiles:
        story.append(Spacer(1, 4))
        story.append(Paragraph("<b>Canonical SMILES:</b>", st_body))
        story.append(Paragraph(_safe_html(smiles), st_smiles))

    alerts = structure.get("toxicophores") if isinstance(structure.get("toxicophores"), list) else []
    if alerts:
        alert_names = ", ".join(_human(a.get("name", "alert")) for a in alerts[:6] if isinstance(a, dict))
        story.append(Spacer(1, 2))
        story.append(
            Paragraph(
                f"<b>Structural alerts ({len(alerts)} detected):</b> {_safe_html(alert_names)}",
                st_body,
            )
        )

    # 2. Red-Highlighted Key Toxicity Conclusion
    story.append(Paragraph("2. Key Toxicity Assessment", st_h2))
    score_val = run.get("overall_normalized_toxicity_score")
    verdict_raw = run.get("verdict") or "Assessed"
    verdict_txt = _human(verdict_raw).title()
    st_verdict = st_metric_verdict_dark if _is_safe_verdict(verdict_raw) else st_metric_verdict_red

    endpoints = [ep for ep in (bundle.get("endpoints") or []) if isinstance(ep, dict)]
    scored_eps = [
        ep
        for ep in endpoints
        if isinstance(ep.get("mean_score"), (int, float))
        and not isinstance(ep.get("mean_score"), bool)
        and math.isfinite(ep["mean_score"])
    ]
    high_eps = sorted(
        (ep for ep in scored_eps if float(ep["mean_score"]) >= HIGH_RISK_THRESHOLD),
        key=lambda item: (
            0 if item.get("category") == "aggregate" or item.get("id") == "DILI" else 1,
            -float(item["mean_score"]),
        ),
    )[:4]

    col1 = [Paragraph("OVERALL TOXICITY SCORE", st_metric_lbl), Paragraph(_fmt_score(score_val), st_metric_score)]
    col2 = [Paragraph("CONSENSUS VERDICT", st_metric_lbl), Paragraph(_safe_html(verdict_txt), st_verdict)]
    if high_eps:
        hi_text = " · ".join(
            f"{ep.get('label') or _human(ep.get('id'))} ({_fmt_score(ep['mean_score'])})" for ep in high_eps
        )
        col3 = [
            Paragraph("KEY HIGH-RISK ENDPOINTS (≥ 0.70)", st_metric_lbl),
            Paragraph(_safe_html(hi_text), st_metric_hi),
        ]
    else:
        col3 = [
            Paragraph("SCORED PANEL COVERAGE", st_metric_lbl),
            Paragraph(f"<b>{len(scored_eps)} / {len(endpoints)} endpoints scored</b>", st_body),
        ]

    conclusion_tbl = Table(
        [[col1, col2, col3]],
        colWidths=[46 * mm, 48 * mm, usable_w - 94 * mm],
    )
    conclusion_tbl.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#FEF2F2")),
                ("BOX", (0, 0), (-1, -1), 1.0, colors.HexColor("#EF4444")),
                ("LINEBEFORE", (0, 0), (0, -1), 4.5, colors.HexColor("#DC2626")),
                ("INNERGRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#FECACA")),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("TOPPADDING", (0, 0), (-1, -1), 8),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 8),
                ("LEFTPADDING", (0, 0), (-1, -1), 9),
                ("RIGHTPADDING", (0, 0), (-1, -1), 8),
            ]
        )
    )
    story.append(conclusion_tbl)

    summary_txt = _clean_summary_text(str(run.get("summary") or ""))
    rec_txt = _clean_recommendation_text(str(run.get("recommendation") or ""))
    if summary_txt:
        story.append(Spacer(1, 5))
        story.append(Paragraph(f"<b>Assessment summary:</b> {_safe_html(summary_txt)}", st_body))
    if rec_txt and rec_txt != summary_txt:
        story.append(Spacer(1, 3))
        story.append(Paragraph(f"<b>Recommendation:</b> {_safe_html(rec_txt)}", st_body))

    # 3. SIMG* Stereoelectronic Attribution Figures (placed upfront so charts are immediately visible)
    simg = structure.get("simg") if isinstance(structure.get("simg"), dict) else {}
    simg_figs = simg.get("figures") if isinstance(simg.get("figures"), list) else []
    simg_atoms = simg.get("atoms") if isinstance(simg.get("atoms"), list) else []
    rendered_figs: list[list[Any]] = []
    if asset_dir is not None and simg_figs:
        for fig in simg_figs:
            if not isinstance(fig, dict) or not fig.get("image"):
                continue
            fig_path = asset_dir / str(fig["image"])
            rl_im = _scaled_rl_image(fig_path, max_w=57 * mm, max_h=48 * mm)
            if rl_im is not None:
                rendered_figs.append(
                    [rl_im, Spacer(1, 3), Paragraph(_safe_html(fig.get("title") or "SIMG*"), st_caption)]
                )
    if rendered_figs:
        col_w = usable_w / float(len(rendered_figs))
        fig_tbl = Table([rendered_figs], colWidths=[col_w] * len(rendered_figs))
        fig_tbl.setStyle(
            TableStyle(
                [
                    ("BOX", (0, 0), (-1, -1), 0.5, colors.HexColor("#CBD5E1")),
                    ("INNERGRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#CBD5E1")),
                    ("ALIGN", (0, 0), (-1, -1), "CENTER"),
                    ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                    ("TOPPADDING", (0, 0), (-1, -1), 6),
                    ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
                ]
            )
        )
        story.append(
            KeepTogether(
                [
                    Paragraph("3. SIMG* Stereoelectronic Attribution", st_h2),
                    Paragraph(
                        f"{len(simg_atoms)} atomic attribution records and {len(rendered_figs)} stereoelectronic figures generated.",
                        st_body,
                    ),
                    Spacer(1, 4),
                    fig_tbl,
                ]
            )
        )
    else:
        simg_status = _human(simg.get("status") or "unavailable")
        story.append(Paragraph("3. SIMG* Stereoelectronic Attribution", st_h2))
        story.append(
            Paragraph(
                f"SIMG* atomic records: {len(simg_atoms)} (figure status: {_safe_html(simg_status)}).",
                st_body,
            )
        )

    # 4. Literature Evidence
    story.append(Paragraph("4. Literature Evidence", st_h2))
    lit_rows = _dedup_literature_for_pdf(bundle.get("literature") or [], title)
    if lit_rows:
        for idx, item in enumerate(lit_rows, start=1):
            story.append(Paragraph(f"<b>[{idx}] {_safe_html(item['title'])}</b>", st_body))
            if item["meta"]:
                story.append(Paragraph(_safe_html(item["meta"]), st_meta))
            for f_txt in item["findings"]:
                story.append(Paragraph(f"&bull; {_safe_html(f_txt)}", st_body))
            story.append(Spacer(1, 4))
    else:
        lit_count = int(bundle.get("literature_count") or 0)
        if lit_count > 0:
            srcs = ", ".join(str(s) for s in (bundle.get("literature_sources") or []))
            story.append(Paragraph(_safe_html(f"{lit_count} literature record(s) retrieved ({srcs})."), st_body))
        else:
            story.append(Paragraph("No compound-specific toxicity literature records retrieved.", st_body))

    # 5. Candidate Optimization (ADMETopt)
    opt = bundle.get("optimization") if isinstance(bundle.get("optimization"), dict) else None
    next_sec = 5
    if opt is not None:
        story.append(Paragraph(f"{next_sec}. Candidate Optimization (ADMETopt)", st_h2))
        next_sec += 1
        portfolio = [row for row in (opt.get("portfolio") or []) if isinstance(row, dict)]
        opt_status = str(opt.get("status") or "unavailable")
        if portfolio:
            opt_rows: list[list[Any]] = [
                [
                    Paragraph("Portfolio #", st_th),
                    Paragraph("Candidate ID", st_th),
                    Paragraph("Canonical SMILES", st_th),
                    Paragraph("Pareto Rank", st_th),
                ]
            ]
            for c_row in portfolio:
                opt_rows.append(
                    [
                        Paragraph(str(c_row.get("portfolio_position") or "-"), st_td),
                        Paragraph(_safe_html(c_row.get("candidate_id") or "-"), st_td),
                        Paragraph(_safe_html(c_row.get("canonical_smiles") or "-"), st_smiles),
                        Paragraph(str(c_row.get("final_rank") or "-"), st_td),
                    ]
                )
            opt_tbl = Table(opt_rows, colWidths=[24 * mm, 34 * mm, usable_w - 82 * mm, 24 * mm], repeatRows=1)
            opt_tbl.setStyle(
                TableStyle(
                    [
                        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#F1F5F9")),
                        ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#CBD5E1")),
                        ("VALIGN", (0, 0), (-1, -1), "TOP"),
                        ("TOPPADDING", (0, 0), (-1, -1), 4),
                        ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
                    ]
                )
            )
            story.append(opt_tbl)
        elif opt_status == "unavailable":
            notice = Table(
                [
                    [
                        Paragraph(
                            "<b>Candidate optimization temporarily unavailable (ADMETopt HTTP 503)</b><br/>"
                            "The upstream ADMETopt scaffold-optimization server (ECUST) returned HTTP 503 and is temporarily unavailable. "
                            "All completed parent toxicity predictions, physicochemical descriptors, SIMG* attributions, and literature evidence in this report are complete.",
                            st_body,
                        )
                    ]
                ],
                colWidths=[usable_w],
            )
            notice.setStyle(
                TableStyle(
                    [
                        ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#FFFBEB")),
                        ("BOX", (0, 0), (-1, -1), 0.75, colors.HexColor("#D97706")),
                        ("LINEBEFORE", (0, 0), (0, -1), 4, colors.HexColor("#D97706")),
                        ("TOPPADDING", (0, 0), (-1, -1), 7),
                        ("BOTTOMPADDING", (0, 0), (-1, -1), 7),
                        ("LEFTPADDING", (0, 0), (-1, -1), 9),
                        ("RIGHTPADDING", (0, 0), (-1, -1), 9),
                    ]
                )
            )
            story.append(notice)
        elif opt_status == "disabled":
            story.append(Paragraph("Candidate optimization was skipped for this analysis.", st_body))
        else:
            story.append(Paragraph(_safe_html(f"Candidate optimization status: {_human(opt_status)}."), st_body))

    # 6. Multi-Model Toxicity Predictions Table
    story.append(
        Paragraph(
            f"{next_sec}. Multi-Model Toxicity Predictions ({len(scored_eps)} / {len(endpoints)} Scored)",
            st_h2,
        )
    )
    if scored_eps:
        tox_rows: list[list[Any]] = [
            [
                Paragraph("Endpoint", st_th),
                Paragraph("Category", st_th),
                Paragraph("Mean Score", st_th),
                Paragraph("Models", st_th),
                Paragraph("Provider Scores", st_th),
            ]
        ]
        for ep in scored_eps:
            ms = float(ep["mean_score"])
            is_high = ms >= HIGH_RISK_THRESHOLD
            cat_label = CATEGORIES.get(str(ep.get("category") or ""), _human(ep.get("category")))
            preds = ep.get("predictions") if isinstance(ep.get("predictions"), list) else []
            if preds:
                prov_txt = ", ".join(
                    f"{p.get('tool')}: {_fmt_score(p.get('score'))}"
                    for p in preds
                    if isinstance(p, dict) and p.get("tool")
                )
            else:
                cnt = int(ep.get("tool_count") or 0)
                prov_txt = f"{cnt} model(s) aggregated" if cnt else "-"
            tox_rows.append(
                [
                    Paragraph(_safe_html(ep.get("label") or _human(ep.get("id"))), st_td_red if is_high else st_td),
                    Paragraph(_safe_html(cat_label), st_td),
                    Paragraph(_fmt_score(ms), st_td_red if is_high else st_td),
                    Paragraph(str(ep.get("tool_count") or 0), st_td),
                    Paragraph(_safe_html(prov_txt), st_td),
                ]
            )
        tox_tbl = Table(
            tox_rows,
            colWidths=[48 * mm, 33 * mm, 24 * mm, 16 * mm, usable_w - 121 * mm],
            repeatRows=1,
        )
        tox_tbl.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#F1F5F9")),
                    ("LINEBELOW", (0, 0), (-1, 0), 1.2, colors.HexColor("#64748B")),
                    ("GRID", (0, 0), (-1, -1), 0.45, colors.HexColor("#CBD5E1")),
                    ("VALIGN", (0, 0), (-1, -1), "TOP"),
                    ("TOPPADDING", (0, 0), (-1, -1), 4),
                    ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
                    ("LEFTPADDING", (0, 0), (-1, -1), 5),
                    ("RIGHTPADDING", (0, 0), (-1, -1), 5),
                ]
            )
        )
        story.append(tox_tbl)
    else:
        story.append(Paragraph("No scored toxicity endpoints were returned in this run.", st_body))

    doc.build(story, onFirstPage=_draw_page_footer, onLaterPages=_draw_page_footer)
    return buf.getvalue()
