"""Official reference evidence, kept separate from predictive probabilities.

FDA exposes complete DILIrank/DILIst tables, rather than a per-drug API.
LiverTox chapters are resolved through NCBI Bookshelf E-utilities and retrieved
as official OAI full-text XML. No synthetic labels, fuzzy drug matching, or
numerical probabilities are produced here.
"""
from __future__ import annotations

from copy import deepcopy
import hashlib
from html.parser import HTMLParser
import json
import os
from pathlib import Path
import re
import tempfile
import threading
import time
from datetime import datetime, timezone
from typing import Any
from urllib.parse import urlencode
from xml.etree import ElementTree as ET

import requests

FDA_ROOT = "https://www.fda.gov/science-research/liver-toxicity-knowledge-base-ltkb/"
SOURCES = {
    "DILIrank": (FDA_ROOT + "drug-induced-liver-injury-rank-dilirank-20-dataset", "DILIrank 2.0"),
    "LTKB": (FDA_ROOT + "drug-induced-liver-injury-severity-and-toxicity-dilist-dataset", "LTKB / DILIst (2020)"),
    "LiverTox": ("https://www.ncbi.nlm.nih.gov/books/NBK547852/", "LiverTox"),
}
EUTILS = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/"
BOOKS_OAI = "https://api.ncbi.nlm.nih.gov/lit/oai/books/"
# Name equivalence only; these aliases contain no toxicity annotations.
NAME_ALIASES = {"paracetamol": "acetaminophen"}
_NCBI_LOCK = threading.Lock()
_NCBI_LAST_REQUEST = 0.0


def _name(value: str) -> str:
    return " ".join(str(value or "").casefold().split())


class _HTML(HTMLParser):
    """Extract table cells and paragraph text without optional HTML dependencies."""
    def __init__(self, html: str):
        super().__init__(convert_charrefs=True)
        self.rows: list[list[str]] = []
        self.paragraphs: list[str] = []
        self._row = None
        self._cell = None
        self._paragraph = None
        self.feed(html)

    def handle_starttag(self, tag, attrs):
        if tag == "tr":
            self._row = []
        if tag in {"th", "td"}:
            self._cell = []
        if tag == "p":
            self._paragraph = []

    def handle_data(self, data):
        if self._cell is not None:
            self._cell.append(data)
        if self._paragraph is not None:
            self._paragraph.append(data)

    def handle_endtag(self, tag):
        if tag in {"td", "th"} and self._cell is not None:
            if self._row is not None:
                self._row.append(" ".join("".join(self._cell).split()))
            self._cell = None
        if tag == "tr" and self._row is not None:
            self.rows.append(self._row)
            self._row = None
        if tag == "p" and self._paragraph is not None:
            self.paragraphs.append(" ".join("".join(self._paragraph).split()))
            self._paragraph = None


def _table_records(html: str, tool: str) -> list[dict[str, str]]:
    headers = None
    records = []
    name_key = "CompoundName" if tool == "DILIrank" else "Compound Name"
    label_key = "vDILI-Concern" if tool == "DILIrank" else "DILIst Classification"
    for row in _HTML(html).rows:
        if name_key in row and label_key in row:
            headers = row
            continue
        if headers and len(row) == len(headers):
            record = dict(zip(headers, row))
            label = record[label_key]
            valid = bool(re.search(r"(?:most|less|no|ambiguous)-DILI-concern", label, re.I)) if tool == "DILIrank" else label in {"0", "1"}
            if record[name_key] and valid:
                records.append(record)
    if not records:
        raise ValueError("Official toxicity table missing or unrecognized; response may be a challenge page.")
    return records


def _get(url: str, settings: dict, **kwargs):
    global _NCBI_LAST_REQUEST
    if url.startswith((EUTILS, BOOKS_OAI)):
        # Share conservative NCBI request pacing across these adapters.
        with _NCBI_LOCK:
            time.sleep(max(0.0, 0.35 - (time.monotonic() - _NCBI_LAST_REQUEST)))
            _NCBI_LAST_REQUEST = time.monotonic()
    response = requests.get(url, timeout=settings["timeout_s"], headers={"User-Agent": "DrugToxAgent/0.1 reference-evidence"}, **kwargs)
    response.raise_for_status()
    return response


def _fetch_fda(tool: str, settings: dict) -> dict:
    url, dataset = SOURCES[tool]
    response = _get(url, settings)
    return {"records": _table_records(response.text, tool), "source_url": url,
            "dataset": dataset, "response_sha256": hashlib.sha256(response.content).hexdigest()}


def _livertox_xml_paragraphs(content: bytes, accession: str, query: str) -> list[str]:
    """Accept only the requested LiverTox chapter in an OAI full-text record."""
    root = ET.fromstring(content)
    oai = "{http://www.openarchives.org/OAI/2.0/}"
    if root.tag != oai + "OAI-PMH":
        raise ValueError("Response is not Bookshelf OAI XML.")
    errors = root.findall(oai + "error")
    if errors:
        raise ValueError("Bookshelf OAI error: " + "; ".join(
            f"{e.get('code')}: {e.text or ''}" for e in errors))
    records = root.findall(f"{oai}GetRecord/{oai}record")
    if len(records) != 1:
        raise ValueError("Expected one Bookshelf OAI record.")
    record = records[0]
    header = record.find(oai + "header")
    expected_id = f"oai:books.ncbi.nlm.nih.gov:{accession[3:]}"
    if (header is None or header.get("status") == "deleted"
            or header.findtext(oai + "identifier", "").strip() != expected_id):
        raise ValueError("Bookshelf OAI record identity does not match the chapter.")
    metadata = record.find(oai + "metadata")
    if metadata is None or len(metadata) != 1:
        raise ValueError("Missing or ambiguous Bookshelf full-text metadata.")
    wrapper = metadata[0]
    if wrapper.tag.split("}")[-1] != "book-part-wrapper":
        raise ValueError("Expected a Bookshelf full-text chapter wrapper.")
    ns = wrapper.tag.rsplit("}", 1)[0] + "}" if wrapper.tag.startswith("{") else ""
    book = wrapper.find(f"{ns}book-meta/{ns}book-id[@book-id-type='pmcid']")
    parts = wrapper.findall(ns + "book-part")
    if book is None or _name(book.text) != "livertox" or len(parts) != 1:
        raise ValueError("Full-text record is not a single LiverTox chapter.")
    part = parts[0]
    chapter_id = part.find(f"{ns}book-part-meta/{ns}book-part-id[@book-part-id-type='art-access-id']")
    title = part.find(f"{ns}book-part-meta/{ns}title-group/{ns}title")
    if (chapter_id is None or (chapter_id.text or "").strip() != accession
            or title is None or _name("".join(title.itertext())) != query):
        raise ValueError("Full-text chapter accession or title does not match the drug.")
    return [" ".join("".join(p.itertext()).split()) for p in part.findall(f"{ns}body//{ns}p")]


def _fetch_livertox(query: str, settings: dict) -> dict:
    # Strict title match and parent-book validation prevent use of unrelated
    # chapters, combination products, or drug-class assessments as drug evidence.
    params = {"db": "books", "retmode": "json", "tool": "DrugToxAgent"}
    if os.getenv("NCBI_EMAIL"):
        params["email"] = os.environ["NCBI_EMAIL"]
    search = _get(EUTILS + "esearch.fcgi", settings, params={**params, "term": f'"{query}"[Title] AND livertox[Book]', "retmax": 20}).json()
    search_result = search.get("esearchresult", {})
    if search.get("error") or search_result.get("errorlist") or "idlist" not in search_result:
        raise ValueError("NCBI search returned an error or an unrecognized response.")
    ids = search_result["idlist"]
    raw = {"dataset": "LiverTox", "source_url": SOURCES["LiverTox"][0], "search_response": search, "records": []}
    if not ids:
        return raw
    summaries = _get(EUTILS + "esummary.fcgi", settings, params={**params, "id": ",".join(ids)}).json()
    result = summaries.get("result", {})
    if "uids" not in result:
        raise ValueError("NCBI summary returned an unrecognized response.")
    matches = [result[uid] for uid in result["uids"] if _name(result[uid].get("title")) == query
               and result[uid].get("bookaccessionid") == "NBK547852"]
    raw["summary_response"] = summaries
    if not matches:
        return raw
    if len(matches) != 1:
        raise ValueError("Multiple exact LiverTox chapters matched; no automatic selection was made.")
    summary = matches[0]
    accession = summary.get("chapteraccessionid", "")
    if not re.fullmatch(r"NBK\d+", accession):
        raise ValueError("Invalid NCBI Bookshelf accession.")
    raw["source_url"] = f"https://www.ncbi.nlm.nih.gov/books/{accession}/"
    raw["records"] = [{"title": summary["title"], "accession": accession}]
    fulltext_params = {"verb": "GetRecord", "identifier": f"oai:books.ncbi.nlm.nih.gov:{accession[3:]}",
                       "metadataPrefix": "nbk_ftext"}
    raw["fulltext_url"] = BOOKS_OAI + "?" + urlencode(fulltext_params)
    raw["fulltext_format"] = "oai_xml"
    try:
        chapter = _get(BOOKS_OAI, settings, params=fulltext_params)
        raw["response_sha256"] = hashlib.sha256(chapter.content).hexdigest()
        paragraphs = _livertox_xml_paragraphs(chapter.content, accession, query)
        excerpts = [p for p in paragraphs if re.match(r"likelihood\s+score\s*:", p, re.I)]
        raw["likelihood_excerpts"] = excerpts
        # Drug-class pages can report several different likelihood scores.
        labels = [m.group(1).upper() for p in excerpts for m in re.finditer(
            r"likelihood\s+score\s*:\s*(A\[HD\]|[ABCDEGX]\*?)(?=\s|[(:;,.]|$)", p, re.I)]
        if len(labels) == 1:
            raw["records"][0]["likelihood"] = labels[0]
        else:
            raw["retrieval_warning"] = "Chapter identified, but a single likelihood score could not be extracted (possibly blocked or unscored)."
    except (requests.RequestException, ET.ParseError, ValueError) as exc:
        raw["retrieval_warning"] = f"Chapter identified, but full-text retrieval or verification failed: {exc}"
    return raw


def _settings(config: dict | None) -> dict:
    cfg = (config or {}).get("reference_evidence", {})
    return {
        "allow_network": cfg.get("allow_network", os.getenv("TOXICITY_REFERENCE_ALLOW_NETWORK", "true").lower() in {"true", "1", "yes"}),
        "timeout_s": float(cfg.get("timeout_s", 15)),
        "cache_ttl_s": float(cfg.get("cache_ttl_s", 86400)),
        "cache_dir": Path(cfg.get("cache_dir", os.getenv("TOXICITY_REFERENCE_CACHE_DIR", str(Path(__file__).resolve().parents[1] / "data" / "reference_evidence_cache")))),
    }


def _load(tool: str, query: str, settings: dict) -> dict:
    version = "v2-oai" if tool == "LiverTox" else "v1"
    key = hashlib.sha256(f"{version}|{tool}|{query if tool == 'LiverTox' else 'complete-table'}".encode()).hexdigest()
    path = settings["cache_dir"] / f"{key}.json"
    try:
        cached = json.loads(path.read_text(encoding="utf-8"))
        age = time.time() - cached["cached_at"]
        records = cached.get("records")
        valid_records = isinstance(records, list) and all(isinstance(row, dict) for row in records)
        if tool != "LiverTox":
            name_key = "CompoundName" if tool == "DILIrank" else "Compound Name"
            valid_records = valid_records and bool(records) and all(name_key in row for row in records)
        if valid_records and 0 <= age <= settings["cache_ttl_s"] and cached["source_url"].startswith(SOURCES[tool][0] if tool != "LiverTox" else "https://www.ncbi.nlm.nih.gov/books/"):
            cached["retrieval_mode"] = "cache"
            return cached
    except (OSError, ValueError, KeyError, TypeError):
        pass
    if not settings["allow_network"]:
        raise PermissionError("Network disabled and no fresh official-source cache is available.")
    data = _fetch_livertox(query, settings) if tool == "LiverTox" else _fetch_fda(tool, settings)
    data.update(cached_at=time.time(), retrieved_at=datetime.now(timezone.utc).isoformat(), retrieval_mode="network")
    # A blocked chapter must be retried on the next call, not cached as absence.
    if not data.get("retrieval_warning"):
        temp_name = None
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, suffix=".tmp", encoding="utf-8", delete=False) as stream:
                temp_name = stream.name
                json.dump(data, stream, ensure_ascii=False)
            os.replace(temp_name, path)
        except OSError as exc:
            data["cache_warning"] = f"Evidence retrieved but cache could not be written: {exc}"
        finally:
            if temp_name and Path(temp_name).exists():
                Path(temp_name).unlink(missing_ok=True)
    return data


def lookup_reference(tool: str, drug_name: str, config: dict[str, Any] | None = None) -> dict[str, Any]:
    """Return exact-name reference evidence; absence is never a negative label."""
    query = _name(drug_name)
    resolved = NAME_ALIASES.get(query, query)
    url, dataset = SOURCES[tool]
    output = {"tool": tool, "status": "skipped", "input_smiles": "", "canonical_smiles": None,
              "endpoint_predictions": {}, "warnings": [],
              "raw": {"drug_name": drug_name, "normalized_name": query, "query_name": resolved,
                      "source_url": url, "dataset": dataset, "lookup_status": "missing_name"}}
    raw = output["raw"]
    if not query:
        output["warnings"].append("Reference lookup skipped: drug_name is missing.")
        return output
    if tool == "LTKB":
        output["warnings"].append("LTKB uses its DILIst dataset, which incorporates DILIrank; these are not independent evidence sources.")
    try:
        data = deepcopy(_load(tool, resolved, _settings(config)))
        records = data.pop("records")
        name_key = "CompoundName" if tool == "DILIrank" else "Compound Name"
        matches = records if tool == "LiverTox" else [r for r in records if _name(r[name_key]) == resolved]
        raw.update(data, matched_records=matches, dataset_record_count=len(records))
        output["status"] = "live"
        raw["lookup_status"] = "found" if matches else "not_found"
        if data.get("cache_warning"):
            output["warnings"].append(data["cache_warning"])
        if not matches:
            output["warnings"].append("No exact drug-name match in this source; absence does not establish safety. Salts, synonyms and combination products are not inferred.")
            return output
        if len(matches) != 1:
            raw["lookup_status"] = "ambiguous_match"
            output["warnings"].append("Multiple source records matched; retained without selecting a label.")
            return output
        record = matches[0]
        key = {"DILIrank": "vDILI-Concern", "LTKB": "DILIst Classification", "LiverTox": "likelihood"}[tool]
        label = record.get(key)
        if label is None:
            raw["lookup_status"] = "found_unscored"
            output["warnings"].append(data.get("retrieval_warning", "Matched record has no extractable reference label."))
            return output
        output["endpoint_predictions"] = {"hepatotoxicity": {
            "label": label, "value": None, "unit": "reference_category", "confidence": None,
            "note": f"{dataset} reported category; reference evidence, not a predicted probability.",
            "source_url": raw["source_url"], "source_record": record,
        }}
    except PermissionError as exc:
        raw["lookup_status"] = "disabled"
        output["warnings"].append(str(exc))
    except Exception as exc:
        output["status"] = "error"
        raw["lookup_status"] = "retrieval_error"
        output["warnings"].append(f"{tool} reference retrieval failed: {exc}")
    return output
