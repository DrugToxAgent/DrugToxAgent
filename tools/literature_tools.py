from __future__ import annotations
"""
Wrapper functions for literature and database retrieval.

Provides programmatic access to:
- PubMed (Entrez E-utilities)
- Europe PMC (REST API)
- PubChem (PUG REST API)
- OptimusKG (local Parquet graph)
- DrugBank (stub — pending license)

All functions return standardized dicts with keys:
    status : "success" | "error"
    data   : list[dict]  (the actual results)
    error  : str | None
"""

import json
import re
import time
import hashlib
import html
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any, Optional
import os
from urllib.parse import quote

import requests

# ═══════════════════════════════════════════════════
# Configuration
# ═══════════════════════════════════════════════════

PUBMED_BASE = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils"
EUROPE_PMC_BASE = "https://www.ebi.ac.uk/europepmc/webservices/rest"
PUBCHEM_BASE = "https://pubchem.ncbi.nlm.nih.gov/rest/pug"
CHEMBL_BASE = "https://www.ebi.ac.uk/chembl/api/data"
DRUGCENTRAL_BASE = "https://drugcentral.org/rest/api"
OPTIMUSKG_EDGE_LIMITS = {
    "DRG-PHE": 12,
    "DRG-GEN": 15,
    "DRG-DIS": 15,
    "DRG-DRG": 8,
    "DRG-BPO": 5,
}


OPTIMUSKG_RELATION_PRIORITY = {
    "ADVERSE_DRUG_REACTION": 0,
    "CONTRAINDICATION": 1,
    "TARGET": 10,
    "INHIBITOR": 3,
    "ANTAGONIST": 4,
    "AGONIST": 5,
    "BLOCKER": 6,
    "ACTIVATOR": 7,
    "TRANSPORTER": 8,
    "ENZYME": 9,
    "CARRIER": 10,
    "OFF_LABEL_USE": 11,
    "INDICATION": 12,
    "ASSOCIATED_WITH": 13,
    "SYNERGISTIC_INTERACTION": 14,
}



# NCBI requires an email for rate limiting (>3 req/s without one)
NCBI_EMAIL = os.getenv("NCBI_EMAIL", "")


def _require_ncbi_email() -> str:
    """Return the configured NCBI email or raise a clear error."""
    email = NCBI_EMAIL.strip()
    if not email or email == "drugtoxagent@example.com":
        raise RuntimeError(
            "NCBI_EMAIL is not configured. "
            "Set the NCBI_EMAIL environment variable to your real email address. "
            "NCBI requires this for rate limiting: "
            "https://www.ncbi.nlm.nih.gov/books/NBK25497/"
        )
    return email

# Polite delay between API calls (seconds)
REQUEST_DELAY = 0.34   # ~3 req/s for NCBI

_session = requests.Session()
_session.headers.update({
    "User-Agent": "DrugToxAgent/0.1"
})


def _clean_literature_text(value: object) -> str:
    """Strip HTML markup and common broken highlight fragments from source text."""
    if value is None:
        return ""

    text = html.unescape(str(value)).replace("\xa0", " ")
    # Some APIs return escaped highlight tags, and some downstream paths can
    # leave malformed fragments such as ``b>word<b>`` or ``</b:``.
    text = re.sub(r"(?i)<\s*/\s*b\s*:", ":", text)
    text = re.sub(r"(?is)<\s*/?\s*(?:b|strong|i|em|sub|sup|span)\b[^>]*>", "", text)
    text = re.sub(r"(?is)<[^>]+>", "", text)
    text = re.sub(r"(?i)(?<![A-Za-z0-9])/?\s*b\s*>", "", text)
    text = re.sub(r"(?i)<\s*/?\s*b\b\s*", "", text)
    text = re.sub(r"[ \t\r\f\v]+", " ", text)
    text = re.sub(r"\n\s+", "\n", text)
    return text.strip()


# ═══════════════════════════════════════════════════
# PubMed (Entrez E-utilities)
# ═══════════════════════════════════════════════════

def query_pubmed_api(query: str, max_results: int = 5) -> dict:
    """
    Searches PubMed using the NCBI Entrez E-utilities and returns
    paper metadata + abstracts.

    Two-step workflow:
      1. esearch  — find PMIDs matching the query
      2. efetch   — retrieve title / abstract / metadata for those PMIDs

    Args:
        query:       PubMed search query (supports full Entrez syntax).
        max_results: Maximum number of papers to return (1-20).

    Returns:
        {"status": "success", "data": [...], "error": None}
        Each data entry: {"pmid", "title", "abstract", "journal", "year", "authors", "doi"}
    """
    if max_results < 1:
        max_results = 1
    if max_results > 50:
        max_results = 50

    # Fail soft so a missing NCBI_EMAIL cannot abort the caller before the
    # Europe PMC fallback in search_pubmed() gets a chance to run.
    try:
        ncbi_email = _require_ncbi_email()
    except RuntimeError as exc:
        return {"status": "error", "data": [], "error": str(exc)}

    # ── Step 1: esearch ──────────────────────────
    try:
        search_url = f"{PUBMED_BASE}/esearch.fcgi"
        params = {
            "db":      "pubmed",
            "term":    query,
            "retmax":  max_results,
            "retmode": "xml",
            "sort":    "relevance",
            "email":   ncbi_email,
        }
        resp = _session.get(search_url, params=params, timeout=15)
        resp.raise_for_status()
        time.sleep(REQUEST_DELAY)

        root = ET.fromstring(resp.text)
        pmids = [elem.text for elem in root.findall(".//Id") if elem.text]
        if not pmids:
            return {"status": "success", "data": [], "error": None}

    except ET.ParseError as exc:
        return {"status": "error", "data": [], "error": f"PubMed esearch returned malformed XML: {exc}"}
    except requests.RequestException as exc:
        return {"status": "error", "data": [], "error": f"PubMed esearch failed: {exc}"}

    # ── Step 2: efetch ───────────────────────────
    try:
        fetch_url = f"{PUBMED_BASE}/efetch.fcgi"
        params = {
            "db":       "pubmed",
            "id":       ",".join(pmids),
            "rettype":  "abstract",
            "retmode":  "xml",
            "email":    ncbi_email,
        }
        resp = _session.get(fetch_url, params=params, timeout=20)
        resp.raise_for_status()
        time.sleep(REQUEST_DELAY)

        root = ET.fromstring(resp.text)
        articles = _parse_pubmed_articles(root)

    except ET.ParseError as exc:
        return {"status": "error", "data": [], "error": f"PubMed efetch returned malformed XML: {exc}"}
    except requests.RequestException as exc:
        return {"status": "error", "data": [], "error": f"PubMed efetch failed: {exc}"}

    return {"status": "success", "data": articles, "error": None}


def _parse_pubmed_articles(root: ET.Element) -> list[dict]:
    """Parse PubMed efetch XML response into a list of article dicts."""
    articles = []
    for article_elem in root.findall(".//PubmedArticle"):
        try:
            medline = article_elem.find("MedlineCitation")
            article = medline.find("Article") if medline is not None else None
            if article is None:
                continue

            # Title
            title_elem = article.find("ArticleTitle")
            title = _clean_literature_text("".join(title_elem.itertext())) if title_elem is not None else ""

            # Abstract
            abstract_parts = []
            abstract_elem = article.find("Abstract")
            if abstract_elem is not None:
                for abs_text in abstract_elem.findall("AbstractText"):
                    label = _clean_literature_text(abs_text.get("Label", ""))
                    text = _clean_literature_text("".join(abs_text.itertext()))
                    abstract_parts.append(f"{label}: {text}" if label else text)
            abstract = "\n".join(abstract_parts)

            # Journal
            journal_elem = article.find("Journal")
            journal = ""
            year = ""
            if journal_elem is not None:
                title_elem = journal_elem.find("Title")
                journal = _clean_literature_text(title_elem.text) if title_elem is not None else ""
                # Try to get year from JournalIssue
                ji = journal_elem.find("JournalIssue")
                if ji is not None:
                    pub_date = ji.find("PubDate")
                    if pub_date is not None:
                        y = pub_date.find("Year")
                        year = y.text if y is not None else ""

            # Authors (first 5)
            authors = []
            author_list = article.find("AuthorList")
            if author_list is not None:
                for author in author_list.findall("Author")[:5]:
                    last = author.find("LastName")
                    fore = author.find("ForeName")
                    if last is not None:
                        name = _clean_literature_text(last.text)
                        if fore is not None:
                            name = f"{_clean_literature_text(fore.text)} {name}"
                        authors.append(name)

            # DOI
            doi = ""
            for eid in article.findall(".//ELocationID"):
                if eid.get("EIdType") == "doi":
                    doi = eid.text or ""
                    break

            # PMID
            pmid_elem = medline.find("PMID") if medline is not None else None
            pmid = pmid_elem.text if pmid_elem is not None else ""

            articles.append({
                "pmid":     pmid,
                "title":    _clean_literature_text(title),
                "abstract": _clean_literature_text(abstract),
                "journal":  journal,
                "year":     year,
                "authors":  authors,
                "doi":      doi,
            })
        except Exception:
            continue

    return articles


# ═══════════════════════════════════════════════════
# Europe PMC
# ═══════════════════════════════════════════════════

def query_europe_pmc(query: str, max_results: int = 5) -> dict:
    """
    Searches Europe PMC for open-access full texts and abstracts.

    Europe PMC indexes life-science literature and often provides
    direct access to full-text XML when available.

    Args:
        query:       Search query string.
        max_results: Maximum number of results (1-25).

    Returns:
        {"status": "success", "data": [...], "error": None}
        Each data entry: {"pmid", "pmcid", "title", "abstract", "journal",
                          "year", "authors", "doi", "is_open_access"}
    """
    if max_results < 1:
        max_results = 1
    if max_results > 25:
        max_results = 25

    try:
        search_url = f"{EUROPE_PMC_BASE}/search"
        params = {
            "query":    query,
            "format":   "json",
            "pageSize": max_results,
            "resultType": "core",
        }
        resp = _session.get(search_url, params=params, timeout=15)
        resp.raise_for_status()
        payload = resp.json()

        results = payload.get("resultList", {}).get("result", [])
        articles = []
        for r in results:
            articles.append({
                "pmid":    r.get("pmid", ""),
                "pmcid":   r.get("pmcid", ""),
                "title":   _clean_literature_text(r.get("title")),
                "abstract": _clean_literature_text(r.get("abstractText")),
                "journal":  _clean_literature_text(r.get("journalTitle")),
                "year":     r.get("pubYear", ""),
                "authors":  _split_authors(r.get("authorString", "")),
                "doi":      r.get("doi", ""),
                "is_open_access": r.get("isOpenAccess") == "Y",
            })

        return {"status": "success", "data": articles, "error": None}

    except ValueError as exc:
        return {"status": "error", "data": [], "error": f"Europe PMC returned invalid JSON: {exc}"}
    except requests.RequestException as exc:
        return {"status": "error", "data": [], "error": f"Europe PMC search failed: {exc}"}


IGNORED_FULL_TEXT_SECTIONS = {
    "references",
    "author contributions",
    "conflict of interest statement",
    "acknowledgements",
    "acknowledgments",
    "data availability statement",
    "associated data",
}


def _element_text(element: ET.Element | None) -> str:
    if element is None:
        return ""
    return _clean_literature_text(" ".join("".join(element.itertext()).split()))


def _parse_full_text_xml(root: ET.Element) -> list[dict]:
    sections: list[dict] = []

    for abstract in root.findall(".//abstract"):
        text = _element_text(abstract)
        if text:
            sections.append({"section": "abstract", "text": text})

    for sec in root.findall(".//body//sec"):
        title = _element_text(sec.find("title")) or "body"
        if title.strip().lower() in IGNORED_FULL_TEXT_SECTIONS:
            continue
        paragraphs = []
        for paragraph in sec.findall("./p"):
            para_text = _element_text(paragraph)
            if para_text:
                paragraphs.append(para_text)
        if paragraphs:
            sections.append({"section": title, "text": "\n".join(paragraphs)})

    return sections


def query_europe_pmc_full_text(pmcid: str) -> dict:
    """Fetch and parse Europe PMC open-access full-text XML by PMCID."""
    cleaned = (pmcid or "").strip()
    if not cleaned:
        return {"status": "error", "data": {"sections": []}, "error": "PMCID is required"}
    try:
        url = f"{EUROPE_PMC_BASE}/{quote(cleaned, safe='')}/fullTextXML"
        resp = _session.get(url, timeout=20)
        resp.raise_for_status()
        root = ET.fromstring(resp.text)
        return {
            "status": "success",
            "data": {"pmcid": cleaned, "sections": _parse_full_text_xml(root)},
            "error": None,
        }
    except ET.ParseError as exc:
        return {
            "status": "error",
            "data": {"sections": []},
            "error": f"Europe PMC full text returned malformed XML: {exc}",
        }
    except requests.RequestException as exc:
        return {
            "status": "error",
            "data": {"sections": []},
            "error": f"Europe PMC full text failed: {exc}",
        }


def _split_authors(author_string: str) -> list[str]:
    """Split a comma/semicolon-separated author string into a list."""
    author_string = _clean_literature_text(author_string)
    if not author_string:
        return []
    # Try semicolon first (author separator), then comma
    if ";" in author_string:
        return [a.strip() for a in author_string.split(";") if a.strip()]
    return [a.strip() for a in author_string.split(",") if a.strip()]


# ═══════════════════════════════════════════════════
# PubChem (PUG REST)
# ═══════════════════════════════════════════════════

def search_pubchem(smiles_or_name: str) -> dict:
    """
    Retrieves compound summaries and toxicity annotations from PubChem.

    Tries resolving by SMILES first; falls back to name lookup.

    Args:
        smiles_or_name: A SMILES string or common drug/compound name.

    Returns:
        {"status": "success", "data": [...], "error": None}
        Each data entry: {"cid", "name", "smiles", "mw", "logp",
                          "toxicity_summary", "pharmacology_summary"}
    """
    # ── Determine if input looks like a SMILES ──
    is_smiles = _looks_like_smiles(smiles_or_name)

    # ── Step 1: Resolve to CID ────────────────────
    try:
        if is_smiles:
            # PUG REST needs URL-encoded SMILES
            cid_url = f"{PUBCHEM_BASE}/compound/smiles/{quote(smiles_or_name, safe='')}/cids/JSON"
        else:
            cid_url = f"{PUBCHEM_BASE}/compound/name/{quote(smiles_or_name, safe='')}/cids/JSON"

        resp = _session.get(cid_url, timeout=15)
        resp.raise_for_status()
        cid_data = resp.json()

        cids = (cid_data.get("IdentifierList", {}) or {}).get("CID", [])
        if not cids:
            return {"status": "success", "data": [], "error": None}

    except requests.RequestException as exc:
        return {"status": "error", "data": [], "error": f"PubChem CID lookup failed: {exc}"}

    # Take up to 3 top CIDs
    cids = cids[:3]
    compounds = []

    for cid in cids:
        compound = {"cid": cid}
        time.sleep(REQUEST_DELAY)

        try:
            # ── Step 2: Fetch compound properties ──
            props_url = f"{PUBCHEM_BASE}/compound/cid/{cid}/property/MolecularWeight,XLogP,CanonicalSMILES,IUPACName/JSON"
            pr = _session.get(props_url, timeout=15)
            pr.raise_for_status()
            props = pr.json()
            prop_table = (props.get("PropertyTable", {}) or {}).get("Properties", [{}])[0]

            compound.update({
                "name":   _pubchem_preferred_name(smiles_or_name, is_smiles, prop_table),
                "smiles": prop_table.get("CanonicalSMILES", ""),
                "mw":     prop_table.get("MolecularWeight", ""),
                "logp":   prop_table.get("XLogP", ""),
            })

            # ── Step 3: Fetch toxicity summary ─────
            compound["toxicity_summary"] = _fetch_pubchem_toxicity(cid)

            # ── Step 4: Fetch pharmacology summary ─
            compound["pharmacology_summary"] = _fetch_pubchem_pharmacology(cid)

        except Exception:
            compound.update({
                "name":                compound.get("name", ""),
                "smiles":              "",
                "mw":                  "",
                "logp":                "",
                "toxicity_summary":    "",
                "pharmacology_summary": "",
            })

        compounds.append(compound)

    return {"status": "success", "data": compounds, "error": None}


_INORGANIC_PATTERNS = re.compile(
    r"^(H2O|NaCl|KCl|CaCl2|MgCl2|NaOH|KOH|HCl|H2SO4|HNO3|"
    r"Na|K|Ca|Mg|Fe|Zn|Cu|Ag|Au|Pt|Pd|Li|Cl2|Br2|I2|O2|N2|"
    r"CO2|CO|NO|NO2|SO2|NH3)$"
)


def _looks_like_smiles(s: str) -> bool:
    """Heuristic to guess whether a string is a SMILES."""
    s_stripped = s.strip()
    if _INORGANIC_PATTERNS.match(s_stripped):
        return False
    smiles_chars = set("()[]=#@+-/\\%CNBOPSFIOHcnbops0123456789")
    if not all(c in smiles_chars for c in s if not c.isspace()):
        return False
    if not s or s.isalpha():
        return False
    has_ring_or_bracket = bool(re.search(r"[0-9\[\(\)]", s))
    has_bond = bool(re.search(r"[=#@/\\]", s))
    has_atom_pattern = bool(re.search(r"[CNOPSFI][cnops]|\([A-Za-z]", s))
    return has_ring_or_bracket or has_bond or has_atom_pattern


def _pubchem_preferred_name(original: str, is_smiles: bool, props: dict) -> str:
    """Return the best available compound name."""
    if not is_smiles:
        return original
    return props.get("IUPACName") or original


def _fetch_pubchem_toxicity(cid: int) -> str:
    """Retrieve toxicity-related annotations for a PubChem compound."""
    try:
        tox_url = f"{PUBCHEM_BASE}/compound/cid/{cid}/annotations/JSON"
        resp = _session.get(tox_url, timeout=15)
        resp.raise_for_status()
        data = resp.json()

        tox_entries = []
        annotations = data.get("Annotations", {}) or {}
        for annotation in annotations.get("Annotation", []):
            heading = (annotation.get("Name") or "").lower()
            if not any(kw in heading for kw in (
                "toxicity", "toxic", "ld50", "mutagen", "carcinogen",
                "hepatotox", "nephrotox", "adverse", "side effect", "safety",
            )):
                continue

            values = []
            data_items = annotation.get("Data", [])
            if isinstance(data_items, list):
                for item in data_items:
                    if not isinstance(item, dict):
                        continue
                    value_block = item.get("Value", {})
                    if isinstance(value_block, dict):
                        value = value_block.get("String") or value_block.get("StringValue", "")
                        if value:
                            cleaned = _clean_literature_text(value)
                            if cleaned:
                                values.append(cleaned)

            if not values:
                comment = annotation.get("Comment", [])
                if isinstance(comment, list):
                    values = [cleaned for cleaned in (_clean_literature_text(value) for value in comment) if cleaned]
                elif isinstance(comment, str):
                    cleaned = _clean_literature_text(comment)
                    values = [cleaned] if cleaned else []

            if values:
                tox_entries.append("; ".join(str(value) for value in values))

        return "\n".join(tox_entries[:3]) if tox_entries else ""
    except Exception:
        return ""


def _extract_classification_name(info: dict) -> str:
    """Extract a plain-text name from a PubChem classification Information block."""
    name = info.get("Name", {})
    if isinstance(name, str):
        return _clean_literature_text(name)
    swm = name.get("StringWithMarkup") if isinstance(name, dict) else None
    if isinstance(swm, dict):
        return _clean_literature_text(swm.get("String", ""))
    if isinstance(swm, list) and swm:
        first = swm[0]
        return _clean_literature_text(first.get("String", "")) if isinstance(first, dict) else _clean_literature_text(first)
    return ""


def _fetch_pubchem_pharmacology(cid: int) -> str:
    """Retrieve pharmacology-related annotations for a PubChem compound."""
    try:
        pharm_url = f"{PUBCHEM_BASE}/compound/cid/{cid}/classification/JSON?classification_type=simple"
        resp = _session.get(pharm_url, timeout=15)
        resp.raise_for_status()
        data = resp.json()

        hierarchies = data.get("Hierarchies", {}) or {}
        descs = []
        for hierarchy in hierarchies.get("Hierarchy", []):
            for node in hierarchy.get("Node", []):
                if not node.get("Match"):
                    continue
                label = _extract_classification_name(node.get("Information", {}))
                if label:
                    descs.append(label)
                if len(descs) >= 5:
                    break
            if len(descs) >= 5:
                break

        return "; ".join(descs) if descs else ""
    except Exception:
        return ""


def _optimuskg_data_dir() -> tuple[Optional[Path], Optional[str]]:
    """Locate unified OptimusKG Parquet files without coupling them to Git."""
    configured = os.getenv("OPTIMUSKG_DATA_DIR", "").strip()
    project_root = Path(__file__).resolve().parents[1]
    candidates = (
        [Path(configured).expanduser()] if configured else [
            project_root / "data" / "optimuskg",
            project_root.parent / f"{project_root.name}_data" / "optimuskg",
        ]
    )
    for candidate in candidates:
        nodes = candidate / "nodes.parquet"
        edges = candidate / "edges.parquet"
        if nodes.is_file() and edges.is_file():
            return candidate.resolve(), None

    expected = str(candidates[0]) if candidates else ""
    return None, (
        "OptimusKG data files were not found. Set OPTIMUSKG_DATA_DIR to a directory "
        f"containing nodes.parquet and edges.parquet (checked: {expected})."
    )


def _json_value(value: object, fallback: Any) -> Any:
    if value is None:
        return fallback
    if isinstance(value, (dict, list, bool, int, float)):
        return value
    try:
        parsed = json.loads(str(value))
    except (TypeError, ValueError, json.JSONDecodeError):
        return fallback
    return parsed


def _json_list(value: object) -> list[str]:
    parsed = _json_value(value, [])
    if not isinstance(parsed, list):
        return []
    return [str(item).strip() for item in parsed if str(item).strip()]


def _normalize_entity_term(value: object) -> str:
    return " ".join(re.sub(r"[^a-z0-9]+", " ", str(value or "").casefold()).split())


def _duckdb_parquet_source(path: Path) -> str:
    escaped = str(path).replace("\\", "/").replace("'", "''")
    return f"read_parquet('{escaped}')"


def _select_optimuskg_drug(
    connection: Any,
    nodes_source: str,
    drug_name: str,
    smiles: str,
) -> Optional[dict[str, Any]]:
    name_key = drug_name.strip().casefold()
    smiles_key = smiles.strip()
    quoted_name = f'%"{name_key}"%' if name_key else ""
    rows = connection.execute(
        f"""
        WITH drugs AS (
            SELECT
                id,
                COALESCE(json_extract_string(properties, '$.name'), '') AS name,
                CAST(json_extract(properties, '$.synonyms') AS VARCHAR) AS synonyms,
                CAST(json_extract(properties, '$.trade_names') AS VARCHAR) AS trade_names,
                CAST(json_extract(properties, '$.source_ids') AS VARCHAR) AS source_ids,
                COALESCE(json_extract_string(properties, '$.description'), '') AS description,
                COALESCE(json_extract_string(properties, '$.canonical_smiles'), '') AS canonical_smiles,
                COALESCE(json_extract_string(properties, '$.inchi_key'), '') AS inchi_key,
                COALESCE(json_extract_string(properties, '$.type'), '') AS drug_type,
                json_extract(properties, '$.is_approved')::BOOLEAN AS is_approved,
                json_extract(properties, '$.has_been_withdrawn')::BOOLEAN AS has_been_withdrawn,
                json_extract(properties, '$.black_box_warning')::BOOLEAN AS black_box_warning,
                json_extract(properties, '$.year_of_first_approval')::BIGINT AS year_of_first_approval,
                json_extract(properties, '$.maximum_clinical_trial_phase')::DOUBLE AS maximum_clinical_trial_phase,
                CAST(json_extract(properties, '$.sources') AS VARCHAR) AS sources
            FROM {nodes_source}
            WHERE label = 'DRG'
        )
        SELECT * FROM drugs
        WHERE
            (? <> '' AND (
                lower(name) = ? OR lower(id) = ? OR
                lower(COALESCE(synonyms, '')) LIKE ? OR
                lower(COALESCE(trade_names, '')) LIKE ? OR
                lower(COALESCE(source_ids, '')) LIKE ?
            )) OR
            (? <> '' AND canonical_smiles = ?)
        LIMIT 50
        """,
        [
            name_key, name_key, name_key, quoted_name, quoted_name, quoted_name,
            smiles_key, smiles_key,
        ],
    ).fetchall()

    query_term = _normalize_entity_term(drug_name)
    candidates: list[tuple[int, dict[str, Any]]] = []
    for row in rows:
        (
            node_id, name, synonyms_json, trade_names_json, source_ids_json,
            description, canonical_smiles, inchi_key, drug_type, is_approved,
            has_been_withdrawn, black_box_warning, year_of_first_approval,
            maximum_clinical_trial_phase, sources_json,
        ) = row
        synonyms = _json_list(synonyms_json)
        trade_names = _json_list(trade_names_json)
        source_ids = _json_list(source_ids_json)
        score = 0
        matched_by = ""
        if query_term and query_term in {
            _normalize_entity_term(node_id),
            *(_normalize_entity_term(value) for value in source_ids),
        }:
            score, matched_by = 110, "identifier"
        elif query_term and query_term == _normalize_entity_term(name):
            score, matched_by = 100, "name"
        elif query_term and query_term in {
            _normalize_entity_term(value) for value in synonyms
        }:
            score, matched_by = 95, "synonym"
        elif query_term and query_term in {
            _normalize_entity_term(value) for value in trade_names
        }:
            score, matched_by = 90, "trade_name"
        elif smiles_key and smiles_key == canonical_smiles:
            score, matched_by = 85, "canonical_smiles"
        if not score:
            continue
        candidates.append((score, {
            "id": str(node_id),
            "label": "DRG",
            "name": str(name or node_id),
            "synonyms": synonyms[:20],
            "trade_names": trade_names[:20],
            "source_ids": source_ids,
            "description": str(description or ""),
            "canonical_smiles": str(canonical_smiles or ""),
            "inchi_key": str(inchi_key or ""),
            "type": str(drug_type or ""),
            "is_approved": is_approved,
            "has_been_withdrawn": has_been_withdrawn,
            "black_box_warning": black_box_warning,
            "year_of_first_approval": year_of_first_approval,
            "maximum_clinical_trial_phase": maximum_clinical_trial_phase,
            "sources": _json_value(sources_json, {}),
            "matched_by": matched_by,
        }))

    if not candidates:
        return None
    candidates.sort(
        key=lambda item: (
            -item[0],
            -int(item[1].get("is_approved") is True),
            item[1]["id"],
        )
    )
    return candidates[0][1]


def _load_optimuskg_relations(
    connection: Any,
    nodes_source: str,
    edges_source: str,
    drug: dict[str, Any],
) -> list[dict[str, Any]]:
    node_id = drug["id"]
    edge_labels = ", ".join(f"'{label}'" for label in OPTIMUSKG_EDGE_LIMITS)
    rows = connection.execute(
        f"""
        WITH relevant AS (
            SELECT
                e."from" AS source_id,
                e."to" AS target_id,
                e.label AS edge_type,
                e.relation,
                e.undirected,
                e.properties,
                CASE WHEN e."from" = ? THEN e."to" ELSE e."from" END AS neighbor_id
            FROM {edges_source} AS e
            WHERE (e."from" = ? OR e."to" = ?)
              AND e.label IN ({edge_labels})
        )
        SELECT
            r.source_id,
            r.target_id,
            r.edge_type,
            r.relation,
            r.undirected,
            r.properties,
            r.neighbor_id,
            n.label AS neighbor_type,
            COALESCE(
                json_extract_string(n.properties, '$.name'),
                json_extract_string(n.properties, '$.symbol'),
                r.neighbor_id
            ) AS neighbor_name
        FROM relevant AS r
        LEFT JOIN {nodes_source} AS n ON n.id = r.neighbor_id
        """,
        [node_id, node_id, node_id],
    ).fetchall()

    relations: list[dict[str, Any]] = []
    for row in rows:
        (
            source_id, target_id, edge_type, relation, undirected,
            properties_json, neighbor_id, neighbor_type, neighbor_name,
        ) = row
        properties = _json_value(properties_json, {})
        if not isinstance(properties, dict):
            properties = {}
        source_info = properties.get("sources") or {}
        provenance = []
        if isinstance(source_info, dict):
            for key in ("direct", "indirect"):
                values = source_info.get(key) or []
                if isinstance(values, list):
                    provenance.extend(str(value) for value in values if value)
        details = {
            key: properties[key]
            for key in (
                "interaction_description",
                "reference_ids",
                "source_ids",
                "source_urls",
                "mechanisms_of_action",
                "highest_clinical_trial_phase",
                "score",
                "evidence",
            )
            if properties.get(key) not in (None, "", [])
        }
        direction = "undirected"
        if not undirected:
            direction = "outgoing" if source_id == node_id else "incoming"
        relations.append({
            "edge_type": str(edge_type or ""),
            "relation": str(relation or ""),
            "direction": direction,
            "neighbor": {
                "id": str(neighbor_id or ""),
                "label": str(neighbor_type or ""),
                "name": str(neighbor_name or neighbor_id or ""),
            },
            "sources": list(dict.fromkeys(provenance)),
            "properties": details,
        })

    def relation_sort_key(item: dict[str, Any]) -> tuple[Any, ...]:
        relation = item["relation"]
        phase = item["properties"].get("highest_clinical_trial_phase")
        try:
            phase_rank = -float(phase)
        except (TypeError, ValueError):
            phase_rank = 0.0
        return (
            OPTIMUSKG_RELATION_PRIORITY.get(relation, 100),
            item["edge_type"],
            phase_rank,
            item["neighbor"]["name"].casefold(),
        )

    selected: list[dict[str, Any]] = []
    per_type_count: dict[str, int] = {}
    for relation in sorted(relations, key=relation_sort_key):
        edge_type = relation["edge_type"]
        if per_type_count.get(edge_type, 0) >= OPTIMUSKG_EDGE_LIMITS[edge_type]:
            continue
        per_type_count[edge_type] = per_type_count.get(edge_type, 0) + 1
        selected.append(relation)
    return selected


def _format_optimuskg_fact(drug: dict[str, Any], relation: dict[str, Any]) -> str:
    drug_name = drug.get("name") or drug.get("id") or "drug"
    neighbor = relation["neighbor"]
    relation_name = relation.get("relation") or "RELATED_TO"
    edge_type = relation.get("edge_type") or "DRG-UNKNOWN"
    direction = relation.get("direction")
    if direction == "outgoing":
        connector = f"--[{relation_name}; {edge_type}]-->"
    elif direction == "incoming":
        connector = f"<--[{relation_name}; {edge_type}]--"
    else:
        connector = f"--[{relation_name}; {edge_type}]--"
    fact = (
        f"{drug_name} {connector} {neighbor.get('name') or neighbor.get('id')} "
        f"({neighbor.get('label')}:{neighbor.get('id')})"
    )
    details = relation.get("properties") or {}
    description = details.get("interaction_description")
    if description:
        fact += f". Evidence detail: {description}"
    mechanisms = details.get("mechanisms_of_action") or []
    if isinstance(mechanisms, str):
        mechanisms = [mechanisms]
    if mechanisms:
        fact += f". Mechanism: {'; '.join(str(value) for value in mechanisms[:3])}"
    source_ids = details.get("source_ids") or []
    if source_ids:
        fact += f". Evidence IDs: {', '.join(str(value) for value in source_ids[:5])}"
    source_urls = details.get("source_urls") or []
    if source_urls:
        fact += f". Evidence URLs: {', '.join(str(value) for value in source_urls[:3])}"
    phase = details.get("highest_clinical_trial_phase")
    if phase is not None:
        fact += f". Highest clinical trial phase: {phase}"
    references = details.get("reference_ids") or []
    if references:
        fact += f". References: {', '.join(str(value) for value in references[:5])}"
    sources = relation.get("sources") or []
    if sources:
        fact += f". Provenance: {', '.join(sources)}"
    return fact


def search_optimuskg(
    drug_name: str = "",
    smiles: str = "",
) -> dict[str, Any]:
    """Retrieve a drug node and bounded one-hop evidence from local OptimusKG."""
    if not drug_name.strip() and not smiles.strip():
        return {"status": "success", "data": {}, "error": None}

    data_dir, path_error = _optimuskg_data_dir()
    if data_dir is None:
        return {"status": "error", "data": {}, "error": path_error}

    try:
        import duckdb
    except ImportError:
        return {
            "status": "error",
            "data": {},
            "error": (
                "DuckDB is required for local OptimusKG retrieval. "
                "Install duckdb>=1.0 in the DrugToxAgent runtime."
            ),
        }

    nodes_source = _duckdb_parquet_source(data_dir / "nodes.parquet")
    edges_source = _duckdb_parquet_source(data_dir / "edges.parquet")
    connection = None
    try:
        connection = duckdb.connect(database=":memory:")
        drug = _select_optimuskg_drug(
            connection, nodes_source, drug_name, smiles,
        )
        if drug is None:
            return {
                "status": "success",
                "data": {
                    "matched": False,
                    "query": {"drug_name": drug_name, "smiles": smiles},
                    "relations": [],
                    "facts": [],
                },
                "error": None,
            }
        relations = _load_optimuskg_relations(
            connection, nodes_source, edges_source, drug,
        )
        facts = [_format_optimuskg_fact(drug, item) for item in relations]
        return {
            "status": "success",
            "data": {
                "matched": True,
                "drug": drug,
                "relations": relations,
                "facts": facts,
            },
            "error": None,
        }
    except Exception as exc:
        return {
            "status": "error",
            "data": {},
            "error": f"OptimusKG local retrieval failed: {exc}",
        }
    finally:
        if connection is not None:
            connection.close()


# Backward-compatible stub retained for callers outside Literature Agent.
# ═══════════════════════════════════════════════════
# DrugBank (stub — pending academic license)
# ═══════════════════════════════════════════════════

def search_drugbank(drug_name: str) -> dict:
    """
    Retrieves drug information from DrugBank.

    NOTE (2026-05-22): DrugBank requires an academic license.
    This function is stubbed; implement once credentials are available.

    When implemented, should query either:
      - Local DrugBank XML download (drugbank.xml), or
      - DrugBank REST API (https://go.drugbank.com/).

    Args:
        drug_name: Name of the drug to look up.

    Returns:
        {"status": "stub", "data": [], "error": "DrugBank license not configured"}
    """
    return {
        "status": "stub",
        "data": [],
        "error": "DrugBank integration pending — requires academic license (https://go.drugbank.com/). "
                 "Set DRUGBANK_USER and DRUGBANK_PASS in .env, then un-stub this function."
    }


# ═══════════════════════════════════════════════════
# DrugBank (stub — pending academic license)
# ═══════════════════════════════════════════════════

# ═══════════════════════════════════════════════════
# ChEMBL (free - no license required)
# ═══════════════════════════════════════════════════

def search_chembl(query: str, max_results: int = 5) -> dict:
    """Search ChEMBL for compound bioactivity, mechanism, and drug warning data."""
    try:
        search_url = f"{CHEMBL_BASE}/molecule/search"
        params = {"q": query, "format": "json", "limit": max_results}
        resp = _session.get(search_url, params=params, timeout=15)
        resp.raise_for_status()
        data = resp.json()
        molecules = data.get("molecules", [])
        if not molecules:
            return {"status": "success", "data": [], "error": None}
        results = []
        for mol in molecules[:max_results]:
            chembl_id = mol.get("molecule_chembl_id", "")
            structures = mol.get("molecule_structures") or {}
            properties = mol.get("molecule_properties") or {}
            entry = {
                "chembl_id": chembl_id,
                "pref_name": mol.get("pref_name", ""),
                "smiles": structures.get("canonical_smiles", ""),
                "mw": properties.get("full_mwt", ""),
                "max_phase": mol.get("max_phase", ""),
                "mechanisms": [],
                "warnings": [],
            }
            if chembl_id:
                time.sleep(REQUEST_DELAY)
                try:
                    mech_url = f"{CHEMBL_BASE}/mechanism"
                    mr = _session.get(mech_url, params={"molecule_chembl_id": chembl_id, "format": "json", "limit": 5}, timeout=15)
                    mr.raise_for_status()
                    for m in (mr.json().get("mechanisms", []) or []):
                        entry["mechanisms"].append(f"{m.get('action_type', '')} on {m.get('target_pref_name', '')}: {m.get('mechanism_of_action', '')}")
                except Exception:
                    pass
                time.sleep(REQUEST_DELAY)
                try:
                    dw_url = f"{CHEMBL_BASE}/drug_warning"
                    dw = _session.get(dw_url, params={"molecule_chembl_id": chembl_id, "format": "json", "limit": 5}, timeout=15)
                    dw.raise_for_status()
                    for w in (dw.json().get("drug_warnings", []) or []):
                        entry["warnings"].append(f"[{w.get('warning_class', '')}] {w.get('toxicity', '')}: {w.get('description', '')}")
                except Exception:
                    pass
            results.append(entry)
        return {"status": "success", "data": results, "error": None}
    except Exception as exc:
        return {"status": "error", "data": [], "error": f"ChEMBL failed: {exc}"}


# ═══════════════════════════════════════════════════
# DrugCentral (free - no license required)
# ═══════════════════════════════════════════════════

def search_drugcentral(drug_name: str) -> dict:
    """Search DrugCentral for pharmacology, adverse effects, and toxicity data."""
    try:
        search_url = f"{DRUGCENTRAL_BASE}/v1/drug/search"
        resp = _session.get(search_url, params={"q": drug_name, "limit": 3}, timeout=15)
        resp.raise_for_status()
        items = resp.json().get("rows", [])
        if not items:
            return {"status": "success", "data": {}, "error": None}
        drug = items[0]
        drug_id = drug.get("id", "")
        result = {
            "drugcentral_id": drug_id,
            "name": drug.get("name", ""),
            "indication": drug.get("indication", ""),
            "mechanism": drug.get("mechanism_of_action", ""),
            "toxicity": drug.get("toxicity_summary", ""),
            "adverse_effects": [],
        }
        if drug_id:
            time.sleep(REQUEST_DELAY)
            try:
                ae_url = f"{DRUGCENTRAL_BASE}/v1/drug/{drug_id}/adverse_effects"
                ae_resp = _session.get(ae_url, timeout=15)
                ae_resp.raise_for_status()
                for ae in (ae_resp.json().get("rows", []) or [])[:10]:
                    result["adverse_effects"].append(f"{ae.get('name', '')} (severity={ae.get('severity', '')})")
            except Exception:
                pass
        return {"status": "success", "data": result, "error": None}
    except Exception as exc:
        return {"status": "error", "data": {}, "error": f"DrugCentral failed: {exc}"}
