from __future__ import annotations
"""
Literature Agent node for dynamic RAG and evidence retrieval.

Workflow
--------
1. Receive state (smiles, drug_name, target_endpoints).
2. Construct search queries targeting specific toxicity endpoints.
3. Retrieve evidence in parallel:
   - search_pubmed()     → PubMed + Europe PMC abstracts
   - search_databases()  -> PubChem + ChEMBL + DrugCentral + local OptimusKG
4. Extract structured mechanistic evidence via LLM.
5. Publish results to the provenance blackboard.
6. Return updated state with literature_evidence.
"""

from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
import json
import logging
import os
import re
from typing import Any

from utils.tool_cache import read_tool_cache, write_tool_cache

from tools.literature_tools import (
    query_pubmed_api,
    query_europe_pmc,
    query_europe_pmc_full_text,
    search_pubchem,
    search_optimuskg,
    search_chembl,
    search_drugcentral,
)
from utils.prompts import get_literature_agent_prompt
from utils.logger import log_agent_execution, record_provenance
from utils.error_handling import safe_call
from utils.blackboard import publish, TOPIC_LITERATURE
from models.llm_client import get_llm_client
from .state import DrugToxState

logger = logging.getLogger(__name__)

# ═══════════════════════════════════════════════════
# Constants
# ═══════════════════════════════════════════════════

ENDPOINT_QUERY_MAP = {
    "dili":   '"drug induced liver injury" OR hepatotoxicity',
    "herg":   '"hERG channel block" OR cardiotoxicity OR "QT prolongation"',
    "ames":   '"Ames test" OR mutagenicity OR genotoxicity',
    "carcinogenicity": "carcinogenicity OR tumorigenicity",
    "nephrotoxicity":  'nephrotoxicity OR "kidney toxicity"',
    "neurotoxicity":   'neurotoxicity OR "CNS toxicity"',
}

DEFAULT_ENDPOINT_QUERY = "toxicity OR adverse effect OR safety"

EVIDENCE_EXTRACTION_BATCH_SIZE = 5

# Set to disable quantitative-evidence extraction (ablation: remove the
# literature virtual-tool vote from the fusion pool).
LITERATURE_FUSION_DISABLED = bool(os.getenv("LITERATURE_FUSION_DISABLED", "").strip())

# Allowed evidence_type values — must stay aligned with the tier mapping in
# tools/literature_fusion._evidence_tier.
QUANT_EVIDENCE_TYPES = {"in_vivo", "clinical", "in_vitro", "mention", "negative"}

QUANT_EXTRACTION_SYSTEM = """You extract quantitative toxicity evidence from biomedical texts.

Given texts about a compound (paper abstracts, database records), return a JSON array.
Each element describes ONE piece of toxicity evidence with EXACTLY these fields:
{
  "endpoint": str,            // toxicity endpoint, e.g. "hERG", "hepatotoxicity", "ames_mutagenicity", "rat_oral_acute_toxicity_ld50"
  "evidence_type": str,       // one of: "in_vivo", "clinical", "in_vitro", "mention", "negative"
  "value": number | null,     // numeric value if present (LD50 mg/kg, IC50 uM, probability, ...)
  "unit": str | null,         // unit of the value, e.g. "mg/kg", "uM", "probability"
  "negated": bool,            // true ONLY if the text explicitly states the compound does NOT cause this toxicity
  "pmid": str | null,         // PMID/DOI if the text carries one
  "quote": str                // <=200 chars verbatim supporting snippet
}

Rules:
- "in_vivo": measured animal/organism values (LD50, NOAEL). "clinical": human clinical signals,
  case reports, post-market withdrawal. "in_vitro": measured cell/assay values (IC50, EC50).
  "mention": toxicity discussed without a usable measured value. "negative": explicit
  absence-of-toxicity finding ("did not inhibit hERG").
- NEVER invent values. If the text has no number, set value to null.
- Only report toxicity-related endpoints. Return [] when nothing qualifies."""


def build_quant_evidence_prompt(drug_name: str, texts: list[str]) -> dict[str, str]:
    """Build the system/user prompt pair for quantitative evidence extraction."""
    endpoint_hint = ""
    user = (
        f"Compound: {drug_name or 'unknown'}\n\n"
        f"{endpoint_hint}"
        "Texts:\n" + "\n---\n".join(texts)
    )
    return {"system": QUANT_EXTRACTION_SYSTEM, "user": user}


def _parse_quant_records(raw: str) -> list[dict[str, Any]]:
    """Parse the LLM quantitative-evidence JSON array, tolerating fences."""
    if not raw or not raw.strip():
        return []

    def _loads(text: str):
        try:
            return json.loads(text)
        except json.JSONDecodeError:
            return None

    parsed = _loads(raw)
    if parsed is None and "```json" in raw:
        try:
            block = raw.split("```json", 1)[1].split("```", 1)[0]
            parsed = _loads(block)
        except (IndexError, json.JSONDecodeError):
            parsed = None
    if parsed is None and raw.strip().startswith("["):
        # last resort: trim to the outermost bracket span
        start, end = raw.find("["), raw.rfind("]")
        if 0 <= start < end:
            parsed = _loads(raw[start : end + 1])

    if isinstance(parsed, dict):
        parsed = parsed.get("evidence") or parsed.get("records") or []
    if not isinstance(parsed, list):
        return []

    records: list[dict[str, Any]] = []
    for item in parsed:
        if not isinstance(item, dict):
            continue
        endpoint = str(item.get("endpoint") or "").strip()
        if not endpoint:
            continue
        evidence_type = str(item.get("evidence_type") or "mention").strip().lower()
        if evidence_type not in QUANT_EVIDENCE_TYPES:
            evidence_type = "mention"
        value = item.get("value")
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            value = None
        negated = bool(item.get("negated")) or evidence_type == "negative"
        record = {
            "endpoint": endpoint,
            "evidence_type": "negative" if negated else evidence_type,
            "value": value,
            "unit": str(item.get("unit")) if item.get("unit") else None,
            "negated": negated,
            "pmid": str(item["pmid"]) if item.get("pmid") else None,
            "quote": str(item.get("quote") or "")[:200],
        }
        records.append(record)
    return records


def extract_quantitative_toxicity_evidence(
    texts: list[str],
    drug_name: str = "",
) -> list[dict[str, Any]]:
    """Extract endpoint-tagged quantitative toxicity evidence records via LLM.

    The LLM only EXTRACTS — scoring happens deterministically in
    tools.literature_fusion from the policy table. Returns [] on any failure.
    """
    if LITERATURE_FUSION_DISABLED or not texts:
        return []

    all_records: list[dict[str, Any]] = []
    seen: set[tuple[str, str, str, str]] = set()
    for i in range(0, len(texts), EVIDENCE_EXTRACTION_BATCH_SIZE):
        batch = texts[i : i + EVIDENCE_EXTRACTION_BATCH_SIZE]
        prompt = build_quant_evidence_prompt(drug_name, batch)
        try:
            client = get_llm_client()
            resp = client.chat(
                prompt=prompt["user"],
                system_prompt=prompt["system"],
                temperature=0.0,
                max_tokens=1500,
                json_mode=True,
            )
            for record in _parse_quant_records(resp.content):
                key = (
                    record["endpoint"].lower(),
                    record["evidence_type"],
                    str(record["value"]),
                    record["pmid"] or "",
                )
                if key in seen:
                    continue
                seen.add(key)
                all_records.append(record)
        except Exception as exc:
            logger.error("Quantitative evidence extraction failed for batch %d: %s", i, exc)
            continue
    return all_records

GENERAL_TOXICITY_KEYWORDS = (
    "adverse",
    "adverse event",
    "side effect",
    "side effects",
    "toxicity",
    "toxic",
    "safety",
    "discontinued",
    "withdrawn",
    "elevation of liver enzymes",
)

ENDPOINT_SENTENCE_KEYWORDS = {
    "dili": ("dili", "liver", "hepatic", "hepatotoxic", "transaminase", "liver injury"),
    "herg": ("herg", "qt prolongation", "cardiac", "cardiotoxic", "arrhythmia"),
    "ames": ("ames", "mutagen", "genotoxic", "mutation"),
    "carcinogenicity": ("carcinogen", "carcinogenic", "tumor", "tumour", "neoplasm"),
    "nephrotoxicity": ("nephro", "renal", "kidney"),
    "neurotoxicity": ("neuro", "cns", "seizure", "neurologic", "neurological"),
}

SECTION_PRIORITY = {
    "safety": 5,
    "adverse": 5,
    "toxicity": 5,
    "results": 4,
    "discussion": 3,
    "abstract": 3,
}


# ═══════════════════════════════════════════════════
# LangGraph Node
# ═══════════════════════════════════════════════════

def _cached_lit_io(namespace: str, key_parts: list[str], fn, *args, **kwargs) -> dict:
    """Cache successful external literature/database calls only when DRUGTOX_TOOL_CACHE_DIR is active."""
    cache_dir = os.getenv("DRUGTOX_TOOL_CACHE_DIR", "").strip()
    if cache_dir:
        cached = read_tool_cache(namespace, key_parts, cache_dir=cache_dir)
        if isinstance(cached, dict) and cached.get("status") == "success":
            return deepcopy(cached)
    res = fn(*args, **kwargs)
    if cache_dir and isinstance(res, dict) and res.get("status") == "success":
        write_tool_cache(namespace, key_parts, res, cache_dir=cache_dir)
    return res


def literature_agent_node(state: DrugToxState) -> dict[str, Any]:
    """
    LangGraph node execution function for the Literature Agent.

    Reads drug_name, smiles, and target_endpoints from state;
    retrieves literature + database evidence; extracts structured
    mechanistic findings via LLM; publishes to blackboard.

    Args:
        state: DrugToxState dictionary.

    Returns:
        Partial state update: {"literature_evidence": [LiteratureEvidence, ...]}
    """
    drug_name   = state.get("drug_name", "")
    smiles      = state.get("smiles", "")
    endpoints   = state.get("target_endpoints", [])
    run_id      = state.get("run_id", "unknown")

    safe_call(
        log_agent_execution,
        "LiteratureAgent",
        {"drug": drug_name, "endpoints": endpoints},
        {},
    )

    if not drug_name and not smiles:
        logger.warning("LiteratureAgent: no drug_name or smiles provided — nothing to search.")
        return {"literature_evidence": []}

    # RAG ablation (--no-rag): keep the agent and its LLM extraction path, but
    # do not touch any external source. With no documents there is nothing to
    # extract, so the run yields no literature evidence either way.
    rag_enabled = bool(state.get("rag_enabled", True))

    if rag_enabled and not drug_name and smiles:
        resolved_name = safe_call(_resolve_drug_name_from_smiles, smiles)
        if resolved_name:
            drug_name = resolved_name
            logger.info("Resolved drug name from SMILES: %s", drug_name)
        else:
            logger.warning("Could not resolve drug name from SMILES: %s", smiles)

    # ── 1. Build search queries ───────────────────
    queries = _build_queries(drug_name, endpoints)

    if not rag_enabled:
        logger.info("RAG ablation: external retrieval disabled for %s", drug_name or smiles)
        pubmed_docs: list[dict] = []
        db_records: dict = {"pubchem": None, "chembl": None, "drugcentral": None, "optimuskg": None}
        all_texts: list[str] = []
        evidence: list[dict] = []
        quantitative_evidence: list[dict] = []
    else:
        # ── 2 & 3. Retrieve literature and database records concurrently ──
        pubmed_docs = []
        db_records = {"pubchem": None, "chembl": None, "drugcentral": None, "optimuskg": None}

        def _fetch_papers() -> list[dict]:
            docs = search_pubmed(
                queries["primary"],
                max_results_per_query=3,
                drug_name=drug_name,
            )
            docs = _enrich_with_full_text(docs)
            return _filter_papers_for_target(docs, drug_name)

        with ThreadPoolExecutor(max_workers=2) as pool:
            paper_fut = pool.submit(_fetch_papers)
            db_fut = pool.submit(search_databases, drug_name, smiles)
            try:
                pubmed_docs = paper_fut.result()
            except Exception as exc:
                logger.error("Literature search failed for %s: %s", drug_name, exc)
            try:
                db_records = db_fut.result()
            except Exception as exc:
                logger.error("Database search failed for %s: %s", drug_name, exc)

        # ── 4. Merge all retrieved texts ──────────────
        all_texts = _flatten_retrieved_texts(pubmed_docs, db_records)

        # ── 5. Extract mechanistic evidence via LLM ───
        evidence = extract_mechanistic_evidence(
            texts=all_texts,
            drug_name=drug_name,
            query=queries["primary"],
        )

        # ── 5b. Quantitative evidence records (literature fusion) ──
        # Endpoint-tagged records consumed by the Consensus Agent to cast the
        # literature virtual-tool vote. LLM extracts; scoring is deterministic.
        quantitative_evidence = extract_quantitative_toxicity_evidence(
            texts=all_texts,
            drug_name=drug_name,
        )

    # ── 6. Assemble LiteratureEvidence-structured output ────────
    literature_evidence = _build_evidence_list(
        drug_name, pubmed_docs, db_records, evidence, endpoints=endpoints,
    )

    # ── 7. Publish to blackboard ──────────────────
    if not state.get("target_only"):
        # The target-only batch path skips blackboard writes: every publish
        # rewrites the whole topic file, which dominates a large batch.
        safe_call(
            publish,
            run_id=run_id,
            topic=TOPIC_LITERATURE,
            payload={
                "drug_name": drug_name,
                "evidence_count": len(literature_evidence),
                "papers_retrieved": len(pubmed_docs),
            },
            agent="LiteratureAgent",
        )

    # ── 8. Provenance log ─────────────────────────
    provenance_entry = {
        "agent": "LiteratureAgent",
        "sources_queried": list(
            filter(None, [
                "PubMed" if pubmed_docs else None,
                "Europe PMC" if any(d.get("source") == "europe_pmc" for d in pubmed_docs) else None,
                "PubChem" if db_records.get("pubchem") else None,
                "ChEMBL" if db_records.get("chembl") else None,
                "DrugCentral" if db_records.get("drugcentral") else None,
                "OptimusKG" if db_records.get("optimuskg") else None,
            ])
        ),
        "papers_retrieved": len(pubmed_docs),
        "evidence_extracted": len(evidence),
    }

    safe_call(
        log_agent_execution,
        "LiteratureAgent",
        {"drug": drug_name},
        {"evidence_count": len(evidence)},
    )
    safe_call(
        record_provenance,
        claim=f"Retrieved {len(pubmed_docs)} papers and {len(evidence)} evidence items for {drug_name}",
        source="LiteratureAgent",
    )

    return {
        "literature_evidence": literature_evidence,
        "literature_quantitative_evidence": quantitative_evidence,
    }


# ═══════════════════════════════════════════════════
# Literature Search
# ═══════════════════════════════════════════════════

def search_pubmed(
    query: str,
    max_results_per_query: int = 5,
    drug_name: str = "",
) -> list[dict]:
    """
    Retrieves relevant literature from PubMed and Europe PMC.

    Queries both sources, merges results, and deduplicates by title
    similarity (simple substring match on normalized titles).

    Args:
        query:                  PubMed-formatted search query.
        max_results_per_query:  Papers to retrieve from each source.
        drug_name:               Target drug used for post-enrichment filtering.

    Returns:
        List of dicts: [{"pmid", "title", "abstract", "journal", "year",
                          "authors", "doi", "source"}, ...]
    """
    all_papers: list[dict] = []
    title_to_index: dict[str, int] = {}

    # ── PubMed & Europe PMC (concurrent) ──────────
    with ThreadPoolExecutor(max_workers=2) as pool:
        pm_fut = pool.submit(
            _cached_lit_io,
            "lit_pubmed",
            [query, str(max_results_per_query)],
            lambda: query_pubmed_api(query, max_results=max_results_per_query),
        )
        epmc_fut = pool.submit(
            _cached_lit_io,
            "lit_epmc",
            [query, str(max_results_per_query)],
            lambda: query_europe_pmc(query, max_results=max_results_per_query),
        )
        pm_result = pm_fut.result()
        epmc_result = epmc_fut.result()

    if pm_result["status"] == "success":
        for paper in pm_result["data"]:
            paper["source"] = "pubmed"
            norm_title = _normalize_title(paper.get("title", ""))
            if norm_title:
                title_to_index[norm_title] = len(all_papers)
            all_papers.append(paper)

    if epmc_result["status"] == "success":
        for paper in epmc_result["data"]:
            paper["source"] = "europe_pmc"
            norm_title = _normalize_title(paper.get("title", ""))
            if norm_title and norm_title in title_to_index:
                index = title_to_index[norm_title]
                all_papers[index] = _merge_paper_metadata(all_papers[index], paper)
            else:
                if norm_title:
                    title_to_index[norm_title] = len(all_papers)
                all_papers.append(paper)

    if not drug_name:
        return all_papers

    candidates = []
    for paper in all_papers:
        item = dict(paper)
        item["_target_drug"] = drug_name
        match_scope = _paper_drug_match_scope(item, drug_name)
        if match_scope:
            item["_target_match_scope"] = match_scope
        candidates.append(item)
    return candidates


def _normalize_title(title: str) -> str:
    """Normalize a paper title for deduplication."""
    return "".join(c.lower() for c in title if c.isalnum())


def _normalize_target_text(text: str) -> str:
    """Normalize drug names and evidence text for boundary-aware matching."""
    return " ".join(re.sub(r"[^a-z0-9]+", " ", (text or "").casefold()).split())


def _text_mentions_drug(text: str, drug_name: str) -> bool:
    normalized_drug = _normalize_target_text(drug_name)
    normalized_text = _normalize_target_text(text)
    if not normalized_drug or not normalized_text:
        return False
    return f" {normalized_drug} " in f" {normalized_text} "


def _paper_drug_match_scope(paper: dict, drug_name: str) -> str:
    """Return where the target is explicitly named in retrieved paper text."""
    if _text_mentions_drug(str(paper.get("title") or ""), drug_name):
        return "title"
    if _text_mentions_drug(str(paper.get("abstract") or ""), drug_name):
        return "abstract"
    for section in paper.get("full_text_sections") or []:
        if isinstance(section, dict) and _text_mentions_drug(
            str(section.get("text") or ""), drug_name,
        ):
            return "full_text"
    return ""


def _filter_papers_for_target(papers: list[dict], drug_name: str) -> list[dict]:
    """Filter target-tagged papers while preserving legacy injected records."""
    if not drug_name:
        return papers
    relevant = []
    for paper in papers:
        if "_target_drug" not in paper:
            relevant.append(paper)
            continue
        match_scope = _paper_drug_match_scope(paper, drug_name)
        if not match_scope:
            continue
        item = dict(paper)
        item["_target_drug"] = drug_name
        item["_target_match_scope"] = match_scope
        relevant.append(item)
    return relevant


def _has_context_reference(sentence: str) -> bool:
    normalized = _normalize_target_text(sentence)
    return bool(re.search(
        r"\b(?:it|its|they|their|them)\b|"
        r"\b(?:this|that|the) (?:drug|compound|agent|treatment|therapy|medication)\b|"
        r"\b(?:these|those|both|all) (?:\w+ )?(?:drugs|compounds|agents|treatments)\b",
        normalized,
    ))


def _target_grounding_scope(
    sentence: str,
    context: str,
    drug_name: str,
    adjacent_text: str = "",
) -> str:
    """Resolve direct, scoped, or locally linked target mentions."""
    if not drug_name:
        return "unscoped"
    if _text_mentions_drug(sentence, drug_name):
        return "sentence"
    if _text_mentions_drug(context, drug_name):
        return "context"
    if _has_context_reference(sentence) and _text_mentions_drug(adjacent_text, drug_name):
        return "adjacent_sentence"
    return ""


def _merge_paper_metadata(existing: dict, incoming: dict) -> dict:
    """Merge duplicate paper records while preserving full-text metadata."""
    merged = dict(existing)
    for key in ("pmid", "pmcid", "doi", "url", "journal", "year"):
        if not merged.get(key) and incoming.get(key):
            merged[key] = incoming[key]
    if incoming.get("is_open_access") is not None:
        merged["is_open_access"] = incoming["is_open_access"]
    if len(incoming.get("abstract", "") or "") > len(merged.get("abstract", "") or ""):
        merged["abstract"] = incoming["abstract"]

    sources = set()
    for value in (merged.get("source"), incoming.get("source")):
        if isinstance(value, str):
            sources.update(part for part in value.split("+") if part)
    if sources:
        merged["source"] = "+".join(sorted(sources))
    return merged


def _endpoint_query(endpoint: str) -> str:
    return ENDPOINT_QUERY_MAP.get(endpoint.strip().lower(), DEFAULT_ENDPOINT_QUERY)


def _build_queries(drug_name: str, endpoints: list[str]) -> dict:
    """
    Build PubMed-formatted search queries for the given drug and endpoints.

    Returns a dict with:
        primary — the main composite query
        per_endpoint — individual endpoint-specific queries
    """
    if not drug_name:
        drug_name = ""

    endpoint_queries = {}
    parts = []
    for ep in endpoints:
        ep_query = _endpoint_query(ep)
        full = f'("{drug_name}" AND ({ep_query}))' if drug_name else ep_query
        endpoint_queries[ep] = full
        parts.append(full)

    if not parts:
        parts.append(f'"{drug_name}" AND (toxicity OR adverse effect)' if drug_name else "toxicity")

    primary = " OR ".join(parts) if len(parts) > 1 else parts[0]

    return {
        "primary": primary,
        "per_endpoint": endpoint_queries,
    }


# ═══════════════════════════════════════════════════
# Database Search
# ═══════════════════════════════════════════════════

def search_databases(drug_name: str, smiles: str) -> dict:
    """
    Retrieves records from PubChem, ChEMBL, DrugCentral, and local OptimusKG.

    Args:
        drug_name: Name of the drug / compound.
        smiles:    SMILES string (used as fallback for PubChem lookup).

    Returns:
        {"pubchem": [...] | None, "chembl": [...] | None,
         "drugcentral": {...} | None, "optimuskg": {...} | None}
    """
    result: dict = {"pubchem": None, "chembl": None, "drugcentral": None, "optimuskg": None}

    pubchem_query = drug_name if drug_name else smiles
    with ThreadPoolExecutor(max_workers=4) as pool:
        pc_fut = (
            pool.submit(_cached_lit_io, "lit_pubchem_db", [pubchem_query.lower()], lambda: search_pubchem(pubchem_query))
            if pubchem_query
            else None
        )
        chembl_fut = (
            pool.submit(_cached_lit_io, "lit_chembl", [drug_name.lower()], lambda: search_chembl(drug_name, max_results=3))
            if drug_name
            else None
        )
        dc_fut = (
            pool.submit(_cached_lit_io, "lit_drugcentral", [drug_name.lower()], lambda: search_drugcentral(drug_name))
            if drug_name
            else None
        )
        kg_fut = pool.submit(lambda: search_optimuskg(drug_name=drug_name, smiles=smiles))

        if pc_fut is not None:
            pc = pc_fut.result()
            if pc["status"] == "success" and pc["data"]:
                result["pubchem"] = pc["data"]
        if chembl_fut is not None:
            chembl = chembl_fut.result()
            if chembl["status"] == "success" and chembl["data"]:
                result["chembl"] = chembl["data"]
        if dc_fut is not None:
            dc = dc_fut.result()
            if dc["status"] == "success" and dc["data"]:
                result["drugcentral"] = dc["data"]
        kg = kg_fut.result()
        if kg.get("status") == "success" and (kg.get("data") or {}).get("matched"):
            result["optimuskg"] = kg["data"]

    return result


# ═══════════════════════════════════════════════════
# Evidence Extraction
# ═══════════════════════════════════════════════════

def _split_sentences(text: str) -> list[str]:
    cleaned = " ".join((text or "").split())
    if not cleaned:
        return []
    return [
        sentence.strip()
        for sentence in re.split(r"(?<=[.!?])\s+(?=[A-Z0-9])", cleaned)
        if sentence.strip()
    ]


def _sentence_score(sentence: str, section: str, endpoints: list[str]) -> int:
    lower = sentence.lower()
    score = 0
    has_signal = False

    if any(keyword in lower for keyword in GENERAL_TOXICITY_KEYWORDS):
        score += 3
        has_signal = True

    for endpoint in endpoints or []:
        for keyword in ENDPOINT_SENTENCE_KEYWORDS.get(endpoint.strip().lower(), ()):
            if keyword in lower:
                score += 4
                has_signal = True
                break

    if not has_signal:
        return 0

    section_lower = (section or "").lower()
    for keyword, weight in SECTION_PRIORITY.items():
        if keyword in section_lower:
            score += weight
            break

    if len(sentence) < 35:
        score -= 2
    if len(sentence) > 600:
        score -= 2
    return score


def _extract_paper_key_sentences(
    paper: dict,
    endpoints: list[str] | None = None,
    max_sentences: int = 3,
    drug_name: str = "",
) -> tuple[list[str], dict[str, str]]:
    candidates: list[tuple[int, int, str, str, str, str]] = []
    order = 0
    title_context = str(paper.get("title") or "")

    abstract = paper.get("abstract")
    if isinstance(abstract, str) and abstract.strip():
        sentences = _split_sentences(abstract)
        for index, sentence in enumerate(sentences):
            adjacent_text = " ".join(
                sentences[max(0, index - 1):index]
                + sentences[index + 1:index + 2]
            )
            target_scope = _target_grounding_scope(
                sentence, title_context, drug_name, adjacent_text,
            )
            if not target_scope:
                continue
            score = _sentence_score(sentence, "abstract", endpoints or [])
            if score > 0:
                candidates.append(
                    (score, order, sentence, "abstract", "abstract", target_scope)
                )
                order += 1

    for section in paper.get("full_text_sections") or []:
        if not isinstance(section, dict):
            continue
        section_name = str(section.get("section") or "body")
        target_context = f"{title_context} {section_name}"
        sentences = _split_sentences(str(section.get("text") or ""))
        for index, sentence in enumerate(sentences):
            adjacent_text = " ".join(
                sentences[max(0, index - 1):index]
                + sentences[index + 1:index + 2]
            )
            target_scope = _target_grounding_scope(
                sentence, target_context, drug_name, adjacent_text,
            )
            if not target_scope:
                continue
            score = _sentence_score(sentence, section_name, endpoints or [])
            if score > 0:
                candidates.append(
                    (
                        score,
                        order,
                        sentence,
                        "full_text",
                        section_name,
                        target_scope,
                    )
                )
                order += 1

    if not candidates:
        return [], {"extraction_status": "no_extractable_evidence"}

    candidates.sort(key=lambda item: (-item[0], item[1]))
    selected: list[str] = []
    metadata = {
        "evidence_source": candidates[0][3],
        "evidence_section": candidates[0][4],
        "extraction_status": "extracted",
        "target_match_scope": candidates[0][5],
    }
    seen: set[str] = set()
    for _score, _order, sentence, _source, _section, _target_scope in candidates:
        key = sentence.lower()
        if key in seen:
            continue
        seen.add(key)
        selected.append(sentence)
        if len(selected) >= max_sentences:
            break
    return selected, metadata


def _normalize_evidence_text(text: str) -> str:
    return re.sub(r"\s+", " ", text or "").strip().lower()


def _excerpt_in_texts(excerpt: str, texts: list[str]) -> bool:
    normalized_excerpt = _normalize_evidence_text(excerpt)
    if not normalized_excerpt:
        return False
    return any(normalized_excerpt in _normalize_evidence_text(text) for text in texts)


def _matching_text_for_excerpt(excerpt: str, texts: list[str]) -> str:
    normalized_excerpt = _normalize_evidence_text(excerpt)
    if not normalized_excerpt:
        return ""
    for text in texts:
        if normalized_excerpt in _normalize_evidence_text(text):
            return text
    return ""


def _evidence_header(text: str) -> str:
    """Return the title/database header that establishes the record subject."""
    return re.split(r"(?:\\n|\n)", text or "", maxsplit=1)[0].strip()


def _excerpt_target_text(excerpt: str, texts: list[str], drug_name: str) -> str:
    """Return the matched source text only when the excerpt is target-grounded."""
    matched_text = _matching_text_for_excerpt(excerpt, texts)
    if not matched_text:
        return ""
    if not drug_name:
        return matched_text

    header = _evidence_header(matched_text)
    if _target_grounding_scope(excerpt, header, drug_name):
        return matched_text

    source_text = matched_text.replace("\\n", "\n")
    sentences = _split_sentences(source_text)
    normalized_excerpt = _normalize_evidence_text(excerpt)
    for index, sentence in enumerate(sentences):
        if normalized_excerpt not in _normalize_evidence_text(sentence):
            continue
        adjacent_text = " ".join(
            sentences[max(0, index - 1):index]
            + sentences[index + 1:index + 2]
        )
        if _target_grounding_scope(excerpt, header, drug_name, adjacent_text):
            return matched_text
    return ""


def _grounded_evidence_source(text: str) -> str:
    """Derive source attribution from the matched block instead of LLM output."""
    id_match = re.search(r"(?:^|\\n|\n)ID:\s*([A-Za-z]*\d+)", text or "")
    if id_match:
        identifier = id_match.group(1)
        label = "PMCID" if identifier.upper().startswith("PMC") else "PMID"
        return f"{label} {identifier}"
    for prefix, label in (
        ("PUBCHEM:", "PubChem"),
        ("CHEMBL:", "ChEMBL"),
        ("DRUGCENTRAL:", "DrugCentral"),
        ("OPTIMUSKG:", "OptimusKG"),
    ):
        if (text or "").lstrip().upper().startswith(prefix):
            return label
    return ""


def extract_mechanistic_evidence(
    texts: list[str],
    drug_name: str = "",
    query: str = "",
) -> list[dict[str, Any]]:
    """
    Uses LLM to extract structured toxicity mechanisms from retrieved texts.

    Batches texts to stay within context-window limits, then combines results.

    Args:
        texts:     List of text blobs (paper abstracts + DB records).
        drug_name: The compound being analyzed (for context).
        query:     The original search query.

    Returns:
        List of structured evidence dicts:
        [{"endpoint", "mechanism", "evidence_type", "relevance", "excerpt", "source"}, ...]
    """
    if not texts:
        return []

    # Chunk texts into batches to avoid overwhelming the model
    batch_size = EVIDENCE_EXTRACTION_BATCH_SIZE
    all_evidence: list[dict] = []

    for i in range(0, len(texts), batch_size):
        batch = texts[i : i + batch_size]
        prompt = get_literature_agent_prompt(
            query=f"{drug_name} — {query}" if drug_name else query,
            retrieved_texts=batch,
        )

        try:
            client = get_llm_client()
            resp = client.chat(
                prompt=prompt["user"],
                system_prompt=prompt["system"],
                temperature=0.2,
                max_tokens=2048,
                json_mode=True,
            )

            evidence_batch = _parse_evidence_json(resp.content)
            validated_batch = []
            for item in evidence_batch:
                if not isinstance(item, dict):
                    continue
                excerpt = item.get("excerpt")
                if not isinstance(excerpt, str) or not excerpt.strip():
                    continue
                matched_text = _excerpt_target_text(excerpt, batch, drug_name)
                if not matched_text:
                    continue
                grounded_item = dict(item)
                grounded_source = _grounded_evidence_source(matched_text)
                if grounded_source:
                    grounded_item["source"] = grounded_source
                validated_batch.append(grounded_item)
            all_evidence.extend(validated_batch)

        except Exception as exc:
            logger.error("LLM evidence extraction failed for batch %d: %s", i, exc)
            # Continue with next batch instead of losing all results
            continue

    # Deduplicate by excerpt similarity
    return _deduplicate_evidence(all_evidence)


def _parse_evidence_json(raw: str) -> list[dict]:
    """Parse LLM JSON output, handling common formatting quirks."""
    # Try direct parse
    try:
        parsed = json.loads(raw)
        if isinstance(parsed, list):
            return parsed
        if isinstance(parsed, dict) and "evidence" in parsed:
            return parsed["evidence"]
        return [parsed] if parsed else []
    except json.JSONDecodeError:
        pass

    # Try extracting from ```json fence
    if "```json" in raw:
        try:
            block = raw.split("```json", 1)[1].split("```", 1)[0]
            parsed = json.loads(block)
            if isinstance(parsed, list):
                return parsed
            return [parsed] if parsed else []
        except (json.JSONDecodeError, IndexError):
            pass

    # Try extracting from ``` fence (no language tag)
    if "```" in raw:
        try:
            block = raw.split("```", 1)[1].split("```", 1)[0]
            parsed = json.loads(block)
            if isinstance(parsed, list):
                return parsed
            return [parsed] if parsed else []
        except (json.JSONDecodeError, IndexError):
            pass

    # Fallback: try to find a JSON array or object anywhere
    # Look for JSON array
    array_match = re.search(r"\[.*\]", raw, re.DOTALL)
    if array_match:
        try:
            return json.loads(array_match.group(0))
        except json.JSONDecodeError:
            pass

    logger.warning("Could not parse LLM evidence output: %s", raw[:200])
    return []


def _deduplicate_evidence(evidence: list[dict]) -> list[dict]:
    """Remove near-duplicate evidence entries based on excerpt overlap."""
    seen: set[str] = set()
    deduped = []
    for item in evidence:
        excerpt = (item.get("excerpt") or "").strip().lower()
        if not excerpt:
            key = ((item.get("title") or "") + "|" + (item.get("source") or "")).lower()
        else:
            key = excerpt[:100]
        if key not in seen:
            seen.add(key)
            deduped.append(item)
    return deduped


# ═══════════════════════════════════════════════════
# Helpers
# ═══════════════════════════════════════════════════

def _resolve_drug_name_from_smiles(smiles: str) -> str | None:
    """Resolve a drug name from SMILES using PubChem (with optional tool cache)."""
    if not smiles:
        return None
    result = _cached_lit_io("lit_pubchem_db", [smiles.lower()], lambda: search_pubchem(smiles))
    if isinstance(result, dict) and result.get("status") == "success" and result.get("data"):
        first = result["data"][0]
        return first.get("name")
    return None


def _enrich_with_full_text(papers: list[dict], max_full_texts: int = 3) -> list[dict]:
    """Attach parsed Europe PMC full text for open-access records when available."""
    items = [dict(p) for p in papers]
    targets: list[tuple[int, str]] = []
    for idx, item in enumerate(items):
        pmcid = item.get("pmcid")
        if pmcid and len(targets) < max_full_texts:
            targets.append((idx, str(pmcid)))
    if not targets:
        return items
    with ThreadPoolExecutor(max_workers=min(len(targets), 3)) as pool:
        futs = [
            (
                idx,
                pool.submit(
                    _cached_lit_io,
                    "lit_epmc_ft",
                    [pmcid],
                    lambda pid=pmcid: query_europe_pmc_full_text(pid),
                ),
            )
            for idx, pmcid in targets
        ]
        for idx, fut in futs:
            result = fut.result()
            if isinstance(result, dict) and result.get("status") == "success":
                sections = result.get("data", {}).get("sections") or []
                if sections:
                    items[idx]["full_text_sections"] = sections
    return items


def _build_evidence_list(
    drug_name: str,
    pubmed_docs: list[dict],
    db_records: dict,
    extracted: list[dict],
    endpoints: list[str] | None = None,
) -> list[dict]:
    """Build a list of LiteratureEvidence-compatible dicts from all sources."""
    evidence_list: list[dict] = []

    # ── PubMed / Europe PMC papers ─────────────────
    for paper in pubmed_docs:
        record: dict[str, Any] = {
            "source": paper.get("source", "PubMed"),
            "title": paper.get("title", ""),
        }
        for key in ("authors", "journal", "doi", "url"):
            val = paper.get(key)
            if val is not None:
                record[key] = val
        year = paper.get("year")
        if year is not None:
            try:
                record["year"] = int(year)
            except (ValueError, TypeError):
                pass
        pmid = paper.get("pmid") or paper.get("pmcid")
        if pmid:
            record["pmid"] = str(pmid)
        abstract = paper.get("abstract")
        if isinstance(abstract, str) and abstract.strip():
            record["abstract"] = abstract
        findings, metadata = _extract_paper_key_sentences(
            paper, endpoints or [],
            drug_name=str(paper.get("_target_drug") or ""),
        )
        if not findings:
            continue
        record["key_findings"] = findings
        record.update(metadata)
        evidence_list.append(record)

    # Local OptimusKG facts are deterministic graph evidence, not LLM claims.
    kg = db_records.get("optimuskg")
    if isinstance(kg, dict) and kg.get("matched"):
        graph_facts = [
            str(fact).strip() for fact in (kg.get("facts") or [])
            if str(fact).strip()
        ]
        if graph_facts:
            drug = kg.get("drug") or {}
            relation_counts: dict[str, int] = {}
            for item in kg.get("relations") or []:
                relation = str(item.get("relation") or "RELATED_TO")
                relation_counts[relation] = relation_counts.get(relation, 0) + 1
            record = {
                "source": "OptimusKG",
                "title": f"{drug.get('name', drug_name)} - local knowledge graph evidence",
                "url": "https://optimuskg.ai/",
                "key_findings": graph_facts[:20],
                "evidence_source": "knowledge_graph",
                "evidence_section": "one_hop_relations",
                "extraction_status": "retrieved",
                "graph_entity_id": drug.get("id", ""),
                "graph_relation_counts": relation_counts,
            }
            evidence_list.append(record)

    # ── PubChem database records ───────────────────
    for comp in (db_records.get("pubchem") or []):
        record: dict[str, Any] = {
            "source": "PubChem",
            "title": f"{comp.get('name', drug_name)} — PubChem toxicity data",
        }
        cid = comp.get("cid")
        if cid:
            record["url"] = f"https://pubchem.ncbi.nlm.nih.gov/compound/{cid}"
        findings = []
        if comp.get("toxicity_summary"):
            findings.append(comp["toxicity_summary"])
        if comp.get("pharmacology_summary"):
            findings.append(comp["pharmacology_summary"])
        if not findings:
            continue
        record["key_findings"] = findings
        record["evidence_source"] = "database"
        record["evidence_section"] = "PubChem"
        record["extraction_status"] = "extracted"
        evidence_list.append(record)

    # ── LLM-extracted mechanistic evidence ─────────
    for ev in extracted:
        record: dict[str, Any] = {
            "source": ev.get("source", "LLM extraction"),
            "title": f"{drug_name}: {ev.get('endpoint', 'unknown endpoint')} mechanism",
            "study_type": "unknown",
            "evidence_level": "moderate",
        }
        relevance = ev.get("relevance")
        if isinstance(relevance, (int, float)):
            record["relevance_score"] = float(relevance)
        excerpt = ev.get("excerpt")
        if isinstance(excerpt, str) and excerpt.strip():
            record["key_findings"] = [excerpt.strip()]
            record["evidence_source"] = "llm_excerpt"
            record["evidence_section"] = "retrieved_text"
            record["extraction_status"] = "extracted"
        else:
            record["extraction_status"] = "no_extractable_evidence"
        endpoint = str(ev.get("endpoint", "")).strip()
        if endpoint and endpoint.lower() != "none":
            details: dict[str, Any] = {}
            for detail_key in ("mechanism", "evidence_type", "excerpt"):
                val = ev.get(detail_key)
                if val is not None:
                    details[detail_key] = val
            record["toxicity_mentions"] = {endpoint: details}
        if not record.get("key_findings") and not record.get("toxicity_mentions"):
            continue
        evidence_list.append(record)

    return evidence_list


def _flatten_retrieved_texts(pubmed_docs: list[dict], db_records: dict) -> list[str]:
    """Merge PubMed papers and database records into a flat list of text blocks."""
    texts = []

    for paper in pubmed_docs:
        parts = []
        title = paper.get("title", "")
        abstract = paper.get("abstract", "")
        source = paper.get("source", "")
        pmid = paper.get("pmid", "") or paper.get("pmcid", "")
        journal = paper.get("journal", "")
        year = paper.get("year", "")
        if title:
            parts.append(f"TITLE: {title}")
        if journal or year:
            parts.append(f"SOURCE: {journal} ({year})" if journal else f"YEAR: {year}")
        if pmid:
            parts.append(f"ID: {pmid} (via {source})")
        if abstract:
            parts.append(f"ABSTRACT: {abstract}")
        if parts:
            texts.append("\\n".join(parts))

    kg = db_records.get("optimuskg")
    if isinstance(kg, dict) and kg.get("matched"):
        drug = kg.get("drug") or {}
        name = drug.get("name") or drug.get("id") or "unknown drug"
        parts = [f"OPTIMUSKG: {name} (ID: {drug.get('id', '')})"]
        if drug.get("description"):
            parts.append(f"ENTITY_DESCRIPTION: {drug['description']}")
        regulatory = []
        for key in (
            "is_approved",
            "has_been_withdrawn",
            "black_box_warning",
            "year_of_first_approval",
            "maximum_clinical_trial_phase",
        ):
            value = drug.get(key)
            if value is not None:
                regulatory.append(f"{key}={value}")
        if regulatory:
            parts.append(f"REGULATORY: {', '.join(regulatory)}")
        for fact in (kg.get("facts") or [])[:35]:
            parts.append(f"GRAPH_FACT: {fact}")
        if len(parts) > 1:
            texts.append("\\n".join(parts))

    for comp in (db_records.get("pubchem") or []):
        parts = []
        cname = comp.get("name", "")
        cid = comp.get("cid", "?")
        if cname:
            parts.append(f"PUBCHEM: {cname} (CID: {cid})")
        ts = comp.get("toxicity_summary", "")
        if ts:
            parts.append(f"TOXICITY: {ts}")
        ps = comp.get("pharmacology_summary", "")
        if ps:
            parts.append(f"PHARMACOLOGY: {ps}")
        if parts:
            texts.append("\\n".join(parts))

    for entry in (db_records.get("chembl") or []):
        parts = []
        nm = entry.get("pref_name") or entry.get("chembl_id", "")
        eid = entry.get("chembl_id", "?")
        ph = entry.get("max_phase", "?")
        if nm:
            parts.append(f"CHEMBL: {nm} (ID: {eid}, Phase: {ph})")
        for mech in entry.get("mechanisms", [])[:3]:
            parts.append(f"MECHANISM: {mech}")
        for warn in entry.get("warnings", [])[:3]:
            parts.append(f"WARNING: {warn}")
        if parts:
            texts.append("\\n".join(parts))

    dc = db_records.get("drugcentral")
    if dc and isinstance(dc, dict):
        parts = []
        dn = dc.get("name", "")
        ind = dc.get("indication", "")
        mech = dc.get("mechanism", "")
        tox = dc.get("toxicity", "")
        if dn:
            parts.append(f"DRUGCENTRAL: {dn}")
        if ind:
            parts.append(f"INDICATION: {ind}")
        if mech:
            parts.append(f"MECHANISM: {mech}")
        if tox:
            parts.append(f"TOXICITY: {tox}")
        for ae in dc.get("adverse_effects", [])[:5]:
            parts.append(f"ADVERSE: {ae}")
        if parts:
            texts.append("\\n".join(parts))


    return texts

