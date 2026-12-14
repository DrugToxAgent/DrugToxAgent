"""
DrugToxAgent CLI entry point.

Unified ``--input`` accepts SMILES, drug names, or natural language queries
and auto-detects the type.  Batch mode via ``--batch`` remains separate.

Examples:
  python main.py --input "CC(=O)Nc1ccc(O)cc1" --endpoints DILI,hERG,Ames
  python main.py --input "Acetaminophen" --endpoints DILI
  python main.py --input "Acetaminophen对肝脏有什么毒性风险？"
  python main.py --batch input.csv

Output is a structured JSON report written to stdout or a file (--output).
"""

from __future__ import annotations

import argparse
import copy
import csv
import json
import logging
import re
import sys
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

# ── Project imports ───────────────────────────────────────────────────
from agents.graph import create_drugtox_graph
from agents.state import DrugToxState
from models.llm_client import get_llm_client
from utils.chemistry_utils import canonicalize_smiles, is_valid_smiles
from utils.logger import setup_logger
from utils.blackboard import snapshot
from utils.prompts import NL_SWITCH_PARSE_SYSTEM, get_nl_switch_parse_prompt

logger = logging.getLogger(__name__)


# ═══════════════════════════════════════════════════════════════════════
# Public exceptions — raised by library functions, caught by CLI entry
# ═══════════════════════════════════════════════════════════════════════

class DrugToxError(Exception):
    """Base exception for DrugToxAgent errors."""


class InputResolutionError(DrugToxError):
    """Raised when input cannot be resolved to a valid SMILES or drug name."""


class BatchFileError(DrugToxError):
    """Raised when the batch input file is missing or invalid."""


# ═══════════════════════════════════════════════════════════════════════
# Default endpoints & config
# ═══════════════════════════════════════════════════════════════════════

DEFAULT_ENDPOINTS = ["DILI", "hERG", "Ames", "carcinogenicity", "respiratory_toxicity"]

DEFAULT_CONFIG_PATH = Path(__file__).parent / "configs" / "system_config.yaml"

# Known endpoint aliases — used by NL parser heuristics
_ENDPOINT_ALIASES: dict[str, str] = {
    "dili": "DILI",
    "drug-induced liver injury": "DILI",
    "hepatotoxicity": "DILI",
    "hepatotoxic": "DILI",
    "liver toxicity": "DILI",
    "liver injury": "DILI",
    "hepatic toxicity": "DILI",
    "肝毒性": "DILI",
    "药物性肝损伤": "DILI",
    "herg": "hERG",
    "cardiotoxicity": "hERG",
    "心脏毒性": "hERG",
    "cardiac": "hERG",
    "ames": "Ames",
    "mutagenicity": "Ames",
    "致突变": "Ames",
    "致突变性": "Ames",
    "genotoxicity": "Ames",
    "遗传毒性": "Ames",
    "nephrotoxicity": "nephrotoxicity",
    "肾毒性": "nephrotoxicity",
    "neurotoxicity": "neurotoxicity",
    "神经毒性": "neurotoxicity",
    "carcinogenicity": "carcinogenicity",
    "致癌性": "carcinogenicity",
    "reproductive_toxicity": "reproductive_toxicity",
    "reproductive": "reproductive_toxicity",
    "reprotox": "reproductive_toxicity",
    "生殖毒性": "reproductive_toxicity",
    "developmental_toxicity": "developmental_toxicity",
    "developmental": "developmental_toxicity",
    "发育毒性": "developmental_toxicity",
    "neurotoxicity": "neurotoxicity",
    "神经毒性": "neurotoxicity",
    "respiratory_toxicity": "respiratory_toxicity",
    "respiratory toxicity": "respiratory_toxicity",
    "呼吸毒性": "respiratory_toxicity",
}

_VALID_ENDPOINTS: set[str] = set(_ENDPOINT_ALIASES.values())

# SMILES character set heuristic (atoms, bonds, brackets, ring digits, etc.)
_SMILES_PATTERN = re.compile(
    r"^[A-Za-z0-9@\[\]\(\)=#\+\-\.:\\/%$~!]+$"
)


# ═══════════════════════════════════════════════════════════════════════
# Configuration loader
# ═══════════════════════════════════════════════════════════════════════

def load_config(config_path: Path | None = None) -> dict[str, Any]:
    """Load YAML configuration, falling back to defaults on error."""
    path = config_path or DEFAULT_CONFIG_PATH
    if path.exists():
        try:
            import yaml
        except ImportError:
            return {}
        try:
            with open(path, encoding="utf-8") as fh:
                return yaml.safe_load(fh) or {}
        except yaml.YAMLError:
            return {}
    return {}


def load_admetopt_config(config: dict[str, Any] | None = None) -> dict[str, Any]:
    """Return the explicit ADMETopt configuration block used by detox optimization."""
    config_dict = config or {}
    detox_cfg = config_dict.get("detox_optimization") if isinstance(config_dict.get("detox_optimization"), dict) else {}
    admetopt_cfg = detox_cfg.get("admetopt") if isinstance(detox_cfg.get("admetopt"), dict) else {}
    return dict(admetopt_cfg)


# ═══════════════════════════════════════════════════════════════════════
# Input type detection
# ═══════════════════════════════════════════════════════════════════════

def _is_smiles(text: str) -> bool:
    """Heuristic: does *text* look like a SMILES string?

    Tries RDKit canonicalisation as the ground truth.  Falls back to a
    character-set heuristic when RDKit is unavailable or the string is
    trivially non-SMILES (spaces, CJK characters, etc.).
    """
    text = text.strip()
    if not text or " " in text:
        return False
    # Quick reject: contains CJK ideographs or common NL sentence markers
    if re.search(r"[一-鿿぀-ゟ゠-ヿ？。，、！]", text):
        return False
    try:
        from rdkit import Chem
    except Exception:
        # Fallback only when RDKit is unavailable. With RDKit present, a
        # rejected alphabetic drug name like "Aspirin" must stay a name.
        return bool(_SMILES_PATTERN.match(text) and re.search(r"[CNOPSFIcnops]", text))

    mol = Chem.MolFromSmiles(text)
    return mol is not None and mol.GetNumAtoms() > 0


InputType = Literal["smiles", "name", "natural_language"]


def detect_input_type(text: str) -> InputType:
    """Classify *text* as SMILES, drug name, or natural language.

    Detection priority:
    1. SMILES — passes RDKit validation
    2. Natural language — contains spaces, CJK, or sentence-ending punctuation
    3. Drug name — short, no special characters (fallback)
    """
    text = text.strip()
    if _is_smiles(text):
        return "smiles"
    # NL markers: whitespace > 2 tokens, CJK, or question marks
    tokens = text.split()
    has_query_keyword = re.search(
        r"(?i)\b(toxicity|toxic|risk|safety|endpoint|assessment|assess|evaluate|prediction|predict|dili|hepatotoxicity|hepatotoxic|herg|ames|mutagenicity|carcinogenicity|nephrotoxicity|neurotoxicity|cardiotoxicity|respiratory)\b",
        text,
    ) is not None
    has_nl_markers = (
        len(tokens) > 2
        or has_query_keyword
        or "?" in text or "？" in text
        or re.search(r"[一-鿿]", text) is not None
    )
    if has_nl_markers:
        return "natural_language"
    return "name"


# ═══════════════════════════════════════════════════════════════════════
# Endpoint validation
# ═══════════════════════════════════════════════════════════════════════

def validate_endpoints(endpoints: list[str]) -> list[str]:
    """Strip whitespace, normalise to canonical names, and deduplicate.

    Unknown endpoint names (not in _ENDPOINT_ALIASES keys or values)
    are silently dropped rather than passed through.
    """
    cleaned = [e.strip() for e in endpoints if e.strip()]
    seen: set[str] = set()
    unique: list[str] = []
    for ep in cleaned:
        canonical = _ENDPOINT_ALIASES.get(ep.lower(), ep)
        if canonical not in _VALID_ENDPOINTS:
            continue
        if canonical not in seen:
            seen.add(canonical)
            unique.append(canonical)
    return unique or list(DEFAULT_ENDPOINTS)


# ═══════════════════════════════════════════════════════════════════════
# NL parsing — extract structured intent from natural language
# ═══════════════════════════════════════════════════════════════════════

_NL_PARSE_SYSTEM = NL_SWITCH_PARSE_SYSTEM

_CJK_COMPOUND_ALIASES: dict[str, str] = {
    "阿司匹林": "Aspirin",
    "乙酰水杨酸": "Aspirin",
    "对乙酰氨基酚": "Acetaminophen",
    "扑热息痛": "Acetaminophen",
    "泰诺": "Acetaminophen",
    "瑞戈非尼": "Regorafenib",
    "索拉非尼": "Sorafenib",
    "凡德他尼": "Vandetanib",
    "白藜芦醇": "Resveratrol",
    "水杨醛腙": "Salicylaldehyde hydrazone",
    "水杨醛酰肼": "Salicylaldehyde hydrazone",
    "视黄醇": "Retinol",
    "维生素a": "Retinol",
    "布洛芬": "Ibuprofen",
    "咖啡因": "Caffeine",
    "乙醇": "Ethanol",
    "华法林": "Warfarin",
    "胺碘酮": "Amiodarone",
    "曲格列酮": "Troglitazone",
    "异烟肼": "Isoniazid",
    "利福平": "Rifampicin",
    "双氯芬酸": "Diclofenac",
}

_NL_SWITCH_HINT_RE = re.compile(
    r"(?i)(solub|aqueous|logs|水溶|溶解|optimi[sz]|detox|candidate|rescue|scaffold|去毒|脱毒|改造|优化|候选|仅预测|只评估|不跑|无需)"
)


def _is_simple_ascii_fast_path(text: str, heuristic: dict[str, Any]) -> bool:
    """Only use regex fast-path for trivial 2-3 word ASCII queries without switches."""
    if not heuristic.get("drug_name") or heuristic.get("smiles"):
        return False
    if re.search(r"[^\x00-\x7f]", text) or _NL_SWITCH_HINT_RE.search(text):
        return False
    tokens = text.strip().split()
    return len(tokens) <= 3 and re.fullmatch(
        r"(?i)[A-Za-z0-9\-]+\s+(toxicity|toxic|risk|safety)(\s+(assessment|evaluation|prediction))?\??",
        text.strip(),
    ) is not None


def _coerce_optional_bool(value: Any) -> bool | None:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        lowered = value.strip().lower()
        if lowered in {"true", "enabled", "yes"}:
            return True
        if lowered in {"false", "disabled", "no"}:
            return False
    return None


def parse_natural_language(text: str) -> dict[str, Any]:
    """Use LLM to extract drug name, SMILES, endpoints, and pipeline switches from NL text.

    Falls back to heuristic extraction if the LLM call fails or for trivial 2-3 word queries.
    """
    heuristic = _heuristic_nl_parse(text)
    if _is_simple_ascii_fast_path(text, heuristic):
        return heuristic

    # ── Try LLM extraction ────────────────────────────────────────────
    prompt_spec = get_nl_switch_parse_prompt(text)
    try:
        client = get_llm_client()
        result = client.extract_structured(
            prompt=prompt_spec["user"],
            system_prompt=prompt_spec["system"],
            temperature=0.0,
        )
        if result and isinstance(result, dict):
            drug_name = str(result.get("drug_name") or "").strip()
            smiles = str(result.get("smiles") or "").strip()
            if not drug_name and not smiles:
                drug_name = heuristic.get("drug_name", "")
                smiles = heuristic.get("smiles", "")
            drug_name = _CJK_COMPOUND_ALIASES.get(drug_name.lower(), drug_name)
            raw_eps = result.get("endpoints", [])
            if isinstance(raw_eps, str):
                raw_eps = [raw_eps]
            endpoints = validate_endpoints(raw_eps) if raw_eps else []
            solubility_flag = _coerce_optional_bool(result.get("solubility_enabled"))
            detox_flag = _coerce_optional_bool(result.get("detox_enabled"))
            return {
                "drug_name": drug_name,
                "smiles": smiles,
                "endpoints": endpoints,
                "solubility_enabled": (
                    solubility_flag
                    if solubility_flag is not None
                    else bool(heuristic.get("solubility_enabled", False))
                ),
                "detox_enabled": (
                    detox_flag
                    if detox_flag is not None
                    else heuristic.get("detox_enabled")
                ),
                "parse_source": "llm",
            }
    except Exception as exc:
        logger.warning("LLM NL parse failed, falling back to heuristics: %s", exc)

    # ── Heuristic fallback ────────────────────────────────────────────
    return heuristic


def _detect_heuristic_switches(text: str) -> tuple[bool, bool | None]:
    """Detect solubility and detox optimization switches from NL keywords."""
    neg_sol = re.search(
        r"(?i)(no\s+solub|without\s+(?:aqueous\s+)?solub|disable\s+solub|不(?:考虑|启用|需要|开启|用)(?:水)?溶解[度性]?|不考虑水溶性|关闭(?:水)?溶解)",
        text,
    )
    pos_sol = re.search(
        r"(?i)(\bsolubility\b|\baqueous\b|\blogs\b|水溶性|溶解度|溶解性)",
        text,
    )
    solubility_enabled = bool(pos_sol and not neg_sol)

    neg_detox = re.search(
        r"(?i)(without\s+(?:candidate\s+|detox\s+|structural\s+)*optimi[sz]|skip\s+(?:candidate\s+|detox\s+|structural\s+)*optimi[sz]|no\s+(?:candidate|detox|structural)\s+optimi[sz]|only\s+(?:assess|predict|check)\s+parent|不(?:做|进行|启用|需要|跑)(?:去毒|脱毒|结构|候选|分子)*(?:改造|优化|生成)|跳过(?:去毒|脱毒|结构|候选|分子)*(?:改造|优化|生成)|仅(?:评估|预测|分析)(?:母体)?.*?(?:不|跳过|无需))",
        text,
    )
    pos_detox = re.search(
        r"(?i)(\bdetox\b|candidate\s+optimi[sz]|structural\s+optimi[sz]|去毒优化|脱毒优化|结构改造|结构优化|生成候选)",
        text,
    )
    detox_enabled: bool | None = False if neg_detox else (True if pos_detox else None)
    return solubility_enabled, detox_enabled


def _heuristic_nl_parse(text: str) -> dict[str, Any]:
    """Rule-based fallback: extract drug names, embedded SMILES, endpoints, and switches."""
    endpoints: list[str] = []
    drug_name = ""
    embedded_smiles = ""

    # ── Extract endpoints from keyword matching ───────────────────────
    text_lower = text.lower()
    seen: set[str] = set()
    _cjk_re = re.compile(r'[一-鿿]')
    for alias, ep in _ENDPOINT_ALIASES.items():
        if _cjk_re.search(alias):
            pattern = re.escape(alias)
        else:
            pattern = r'\b' + re.escape(alias) + r'\b'
        if re.search(pattern, text_lower) and ep not in seen:
            seen.add(ep)
            endpoints.append(ep)

    solubility_enabled, detox_enabled = _detect_heuristic_switches(text)

    # ── Check known Chinese compound names & embedded SMILES tokens ───
    for zh_name, en_name in _CJK_COMPOUND_ALIASES.items():
        if zh_name in text_lower:
            drug_name = en_name
            break

    for raw_tok in re.split(r"[\s,，;；:：()（）]+", text):
        tok = raw_tok.strip("\"'`")
        if len(tok) >= 5 and re.search(r"[=()\[\]#1-9]", tok) and _is_smiles(tok):
            embedded_smiles = canonicalize_smiles(tok) or tok
            break

    # ── Extract drug name: strip common NL patterns ───────────────────
    if not drug_name and not embedded_smiles:
        cleaned = text
        for pattern in [
            r"(?i)(what|how|is|are|does|do|can|would|could|will|please|with|without|and|enable|include|consider|分析|评估|调查|查询|请问|有没有|是否|同时|并且|开启|启用|考虑)",
            r"(?i)(toxicity|toxic|risk|safety|assessment|assess|evaluate|evaluation|prediction|predict|aqueous|water|solubility|soluble|optimization|optimize|detox|candidates?|毒[性作用]|风险|安全|危害|endpoint|预测|评估|水溶性|溶解[度性]|去毒|脱毒|结构改造|结构优化|候选分子)",
            r"(?i)(dili|hepatotoxicity|hepatotoxic|hepatic|liver|herg|ames|mutagenicity|carcinogenicity|nephrotoxicity|neurotoxicity|cardiotoxicity|respiratory)",
            r"(?i)(肝[脏毒]|心脏|肾[脏毒]|神经|致癌|突变|呼吸|生殖|发育|药物性)",
            r"[？?。，,、！!的了吗呢吧啊与和及对对于关于并]",
        ]:
            cleaned = re.sub(pattern, " ", cleaned)
        tokens = [t.strip() for t in cleaned.split() if t.strip() and len(t.strip()) > 1]
        if tokens:
            candidate = max(tokens, key=len)
            drug_name = _CJK_COMPOUND_ALIASES.get(candidate.lower(), candidate)

    return {
        "drug_name": drug_name,
        "smiles": embedded_smiles,
        "endpoints": endpoints,
        "solubility_enabled": solubility_enabled,
        "detox_enabled": detox_enabled,
        "parse_source": "heuristic",
    }


# ═══════════════════════════════════════════════════════════════════════
# Unified input resolver
# ═══════════════════════════════════════════════════════════════════════

def resolve_input(
    text: str,
    cli_endpoints: list[str] | None = None,
) -> dict[str, Any]:
    """Normalise any free-text input into (smiles, drug_name, endpoints).

    Auto-detects whether *text* is a SMILES string, a drug name, or
    natural language and extracts structured fields accordingly.

    ``cli_endpoints`` takes precedence when explicitly provided via
    ``--endpoints`` on the command line.
    """
    text = text.strip()
    input_type = detect_input_type(text)
    smiles = ""
    drug_name = ""
    nl_endpoints: list[str] = []
    solubility_enabled = False
    detox_enabled: bool | None = None
    parse_source = "direct"

    if input_type == "smiles":
        canonical = canonicalize_smiles(text)
        if not canonical or not is_valid_smiles(canonical):
            raise InputResolutionError(f"SMILES failed validation: {text!r}")
        smiles = canonical

    elif input_type == "name":
        drug_name = _CJK_COMPOUND_ALIASES.get(text.lower(), text)

    else:
        parsed = parse_natural_language(text)
        drug_name = parsed.get("drug_name", "")
        smiles = parsed.get("smiles", "")
        nl_endpoints = parsed.get("endpoints", [])
        solubility_enabled = bool(parsed.get("solubility_enabled", False))
        raw_detox = parsed.get("detox_enabled")
        detox_enabled = raw_detox if isinstance(raw_detox, bool) else None
        parse_source = str(parsed.get("parse_source") or "nl")
        # If LLM extracted a valid SMILES, canonicalise it
        if smiles:
            canonical = canonicalize_smiles(smiles)
            if canonical and is_valid_smiles(canonical):
                smiles = canonical
            else:
                # Not a valid SMILES — treat as part of the name
                drug_name = f"{drug_name} {smiles}".strip()
                smiles = ""

    # Endpoints: CLI > NL-extracted > defaults
    if cli_endpoints:
        endpoints = cli_endpoints
    elif nl_endpoints:
        endpoints = validate_endpoints(nl_endpoints)
    else:
        endpoints = list(DEFAULT_ENDPOINTS)

    # Validate: at least a SMILES or a drug name is required
    if not smiles and not drug_name:
        raise InputResolutionError(f"could not resolve a drug from input: {text!r}")

    return {
        "smiles": smiles,
        "drug_name": drug_name,
        "endpoints": endpoints,
        "input_type": input_type,
        "solubility_enabled": solubility_enabled,
        "detox_enabled": detox_enabled,
        "parse_source": parse_source,
    }


# ═══════════════════════════════════════════════════════════════════════
# State initialisation
# ═══════════════════════════════════════════════════════════════════════

def build_initial_state(
    smiles: str,
    drug_name: str,
    endpoints: list[str],
    run_id: str | None = None,
    optimization_context: dict[str, Any] | None = None,
    target_only: bool = False,
    rag_enabled: bool = True,
    consensus_enabled: bool = True,
) -> dict[str, Any]:
    """Construct the minimal input state required by the graph."""
    context = copy.deepcopy(
        optimization_context
        or {"solubility_enabled": False, "solubility_intent_audit": None}
    )
    if not isinstance(context.get("solubility_enabled"), bool):
        raise ValueError("optimization_context.solubility_enabled must be boolean")
    context.setdefault("solubility_intent_audit", None)
    context["target_only"] = bool(target_only)
    context["rag_enabled"] = bool(rag_enabled)
    context["consensus_enabled"] = bool(consensus_enabled)
    return {
        "run_id": run_id or uuid.uuid4().hex[:12],
        "smiles": smiles,
        "drug_name": drug_name,
        "target_endpoints": endpoints,
        "target_only": bool(target_only),
        "rag_enabled": bool(rag_enabled),
        "consensus_enabled": bool(consensus_enabled),
        "optimization_context": context,
    }


def apply_optimization_context(
    config: dict[str, Any] | None,
    optimization_context: dict[str, Any],
) -> dict[str, Any]:
    """Apply immutable per-run options to a deep configuration copy."""
    enabled = optimization_context.get("solubility_enabled", False)
    if not isinstance(enabled, bool):
        raise ValueError("optimization_context.solubility_enabled must be boolean")
    runtime = copy.deepcopy(config or {})
    detox = runtime.setdefault("detox_optimization", {})
    if not isinstance(detox, dict):
        raise ValueError("detox_optimization configuration must be a mapping")
    solubility = detox.setdefault("solubility", {})
    if not isinstance(solubility, dict):
        raise ValueError("detox_optimization.solubility must be a mapping")
    solubility["enabled"] = enabled
    return runtime


# ═══════════════════════════════════════════════════════════════════════
# Report formatting
# ═══════════════════════════════════════════════════════════════════════

def format_report(state: dict[str, Any]) -> dict[str, Any]:
    """Derive a human-friendly report dict from the final graph state."""
    assessment = state.get("final_toxicity_assessment") or {}
    report: dict[str, Any] = {
        "run_id": state.get("run_id"),
        "smiles": state.get("smiles"),
        "drug_name": state.get("drug_name"),
        "target_endpoints": state.get("target_endpoints"),
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "verdict": assessment.get("verdict", "inconclusive"),
        "confidence": assessment.get("confidence"),
        "summary": assessment.get("summary", ""),
        "recommendation": assessment.get("recommendation"),
    }

    # ── Structure features ────────────────────────────────────────────
    sf = state.get("structure_features")
    if sf:
        report["structure"] = {
            "descriptors": sf.get("descriptors"),
            "toxicophores": sf.get("toxicophores"),
        }
        if "simg_analysis" in sf:
            report["structure"]["simg_analysis"] = sf.get("simg_analysis")

    # ── Toxicity predictions ──────────────────────────────────────────
    agg = state.get("aggregated_predictions")
    if agg:
        report["toxicity"] = agg
    toxicity_summary = state.get("toxicity_summary")
    if isinstance(toxicity_summary, dict):
        report["toxicity_summary"] = toxicity_summary
        report["toxicity_summary_status"] = toxicity_summary.get("status", "incomplete")
        report["overall_normalized_toxicity_score"] = toxicity_summary.get(
            "overall_normalized_toxicity_score"
        )

    # ── Target-only fast path: one binary record per requested endpoint ──
    if state.get("target_only"):
        report["target_only"] = True
        report["target_predictions"] = list(state.get("target_predictions") or [])

    # ── Literature evidence ───────────────────────────────────────────
    lit = state.get("literature_evidence")
    if lit:
        report["literature_count"] = len(lit)
        report["literature_sources"] = list({
            e.get("source", "unknown") for e in lit if e.get("source")
        })

    # ── Consensus / arbitration ───────────────────────────────────────
    arb = state.get("arbitration_result")
    if arb:
        report["arbitration"] = {
            "overall_assessment": arb.get("overall_assessment"),
            "overall_confidence": arb.get("overall_confidence"),
            "conflicts": arb.get("conflicts"),
        }

    # Historical optimization fields retained for replay compatibility.
    suggestions = state.get("bioisostere_suggestions")
    if suggestions:
        report["bioisostere_suggestions"] = len(suggestions)
    round_evals = state.get("rescue_round_evaluations")
    if round_evals:
        report["rescue_rounds"] = len(round_evals)

    optimization_run_id = str(state.get("optimization_run_id") or "")
    evaluation_contract_hash = str(state.get("evaluation_contract_hash") or "")

    def current_detox_records(field: str) -> list[dict[str, Any]]:
        records = [
            item for item in (state.get(field, []) or []) if isinstance(item, dict)
        ]
        if not optimization_run_id or not evaluation_contract_hash:
            return records
        return [
            item
            for item in records
            if str(item.get("optimization_run_id") or "") == optimization_run_id
            and str(item.get("evaluation_contract_hash") or "")
            == evaluation_contract_hash
        ]

    ranking_results = current_detox_records("candidate_ranking_results")
    optimization_job = state.get("admetopt_job")
    if isinstance(optimization_job, dict) and optimization_job:
        if optimization_job.get("status") == "blocked":
            reason = str(optimization_job.get("error") or "").partition(":")[0]
            status = "unavailable" if reason == "admetopt_unavailable" else "failed"
        else:
            status = (
                "ranked"
                if any(row.get("portfolio_position") is not None for row in ranking_results)
                else "no_ranked_candidates"
            )
        report["candidate_optimization"] = {"provider": "admetOPT", "status": status}

    ranking_diagnostics = state.get("detox_ranking_diagnostics")
    solubility_audit = state.get("solubility_audit")
    if ranking_results or ranking_diagnostics or solubility_audit:
        ranked_candidates = list(ranking_results or [])
        optimization_candidates = [
            item
            for item in (state.get("optimization_candidates", []) or [])
            if isinstance(item, dict)
            and (
                not optimization_run_id
                or str(item.get("optimization_run_id") or "") == optimization_run_id
            )
        ]
        report["detox_optimization"] = {
            "optimization_run_id": state.get("optimization_run_id"),
            "policy_hash": state.get("policy_hash"),
            "config_hash": state.get("config_hash"),
            "evaluation_contract_hash": state.get("evaluation_contract_hash"),
            "ranked_candidates": len([item for item in ranked_candidates if item.get("final_rank") is not None]),
            "portfolio_candidates": len([item for item in ranked_candidates if item.get("portfolio_position") is not None]),
            "top_candidate_id": next(
                (
                    item.get("candidate_id")
                    for item in ranked_candidates
                    if item.get("portfolio_position") == 1
                ),
                None,
            ),
            "candidate_ranking_results": ranked_candidates,
            "optimization_candidates": optimization_candidates,
            "candidate_evaluation_cohort": list(
                state.get("candidate_evaluation_cohort", []) or []
            ),
            "paired_candidate_comparisons": current_detox_records(
                "paired_candidate_comparisons"
            ),
        }
        if isinstance(ranking_diagnostics, dict):
            report["detox_optimization"]["diagnostics"] = ranking_diagnostics
        ranking_audit = state.get("detox_ranking_audit")
        if isinstance(ranking_audit, dict):
            report["detox_optimization"]["audit"] = ranking_audit
        if isinstance(solubility_audit, dict):
            from tools.solubility_tools import SOLUBILITY_LIMITATIONS

            report_solubility = dict(solubility_audit)
            report_solubility.setdefault("limitations", list(SOLUBILITY_LIMITATIONS))
            report["detox_optimization"]["solubility"] = report_solubility

    # ── Warnings & errors ────────────────────────────────────────────
    warnings = state.get("warnings")
    if warnings:
        report["warnings"] = warnings
    errors = state.get("errors")
    if errors:
        report["errors"] = [
            {"node": e.get("node"), "message": e.get("message")}
            for e in errors
        ]

    return report


# ═══════════════════════════════════════════════════════════════════════
# Graph execution
# ═══════════════════════════════════════════════════════════════════════

def _partition_detox_policy_endpoints(
    endpoints: list[str],
    config: dict[str, Any] | None,
) -> tuple[list[str], list[str]]:
    """Split requested endpoints into detox-policy-supported canonical IDs and unsupported IDs."""
    from utils.detox_ranking_policy import (
        DEFAULT_POLICY_ID,
        DEFAULT_POLICY_PATH,
        PolicyValidationError,
        load_ranking_policy,
        resolve_target_endpoints,
    )

    detox = (config or {}).get("detox_optimization")
    policy_cfg = (
        detox.get("policy")
        if isinstance(detox, dict) and isinstance(detox.get("policy"), dict)
        else {}
    )
    raw_path = policy_cfg.get("path")
    if raw_path:
        path = Path(raw_path)
        if not path.is_absolute() and not (Path.cwd() / path).exists():
            path = Path(__file__).resolve().parent / path
    else:
        path = DEFAULT_POLICY_PATH
    expected_id = policy_cfg.get("expected_policy_id", DEFAULT_POLICY_ID)
    try:
        policy = load_ranking_policy(path, expected_policy_id=expected_id)
    except PolicyValidationError:
        return [], list(endpoints)

    supported: list[str] = []
    unsupported: list[str] = []
    for ep in endpoints:
        try:
            for item in resolve_target_endpoints(policy, [ep]):
                if item not in supported:
                    supported.append(item)
        except PolicyValidationError:
            unsupported.append(ep)
    return supported, unsupported


def config_target_only(config: dict[str, Any] | None) -> bool:
    """Read the ``toxicity.target_only`` switch from a loaded config."""
    if not isinstance(config, dict):
        return False
    toxicity_cfg = config.get("toxicity")
    if isinstance(toxicity_cfg, dict):
        return bool(toxicity_cfg.get("target_only", False))
    return bool(config.get("target_only", False))


def config_literature_enabled(config: dict[str, Any] | None) -> bool:
    """Read the ``literature.enabled`` switch (defaults to on)."""
    if not isinstance(config, dict):
        return True
    literature_cfg = config.get("literature")
    if isinstance(literature_cfg, dict):
        return bool(literature_cfg.get("enabled", True))
    return True


def run_single(
    smiles: str,
    drug_name: str,
    endpoints: list[str],
    config: dict[str, Any] | None = None,
    run_id: str | None = None,
    optimization_context: dict[str, Any] | None = None,
    target_only: bool | None = None,
    literature_enabled: bool | None = None,
    rag_enabled: bool | None = None,
    consensus_enabled: bool | None = None,
) -> dict[str, Any]:
    """Execute the DrugToxAgent graph for a single molecule.

    ``target_only`` runs the fast path: only the requested endpoints are
    predicted, structure is cut down to descriptors + toxicophore alerts, and
    the HITL review / optimization pipeline / blackboard writes are skipped.
    Literature, the conflict debate and the literature vote stay on.

    Ablation switches (all default on):

    - ``literature_enabled=False``: drop the literature branch entirely
      (``--no-literature``).
    - ``rag_enabled=False``: keep the literature agent but disable its external
      retrieval (``--no-rag``); with no documents there is nothing to extract.
    - ``consensus_enabled=False``: skip conflict detection / debate / fusion and
      derive the verdict straight from the toxicity panel (``--no-consensus``).

    ``None`` falls back to the per-run context and then to the config.
    """
    configured_solubility = (
        ((config or {}).get("detox_optimization", {}) or {}).get("solubility", {})
        if isinstance((config or {}).get("detox_optimization", {}), dict)
        else {}
    )
    context = copy.deepcopy(
        optimization_context
        or {
            "solubility_enabled": bool(
                configured_solubility.get("enabled", False)
                if isinstance(configured_solubility, dict)
                else False
            ),
            "solubility_intent_audit": None,
        }
    )
    if target_only is None:
        target_only = bool(context.get("target_only")) or config_target_only(config)
    target_only = bool(target_only)
    context["target_only"] = target_only
    if literature_enabled is None:
        context_value = context.get("literature_enabled")
        literature_enabled = (
            bool(context_value)
            if context_value is not None
            else config_literature_enabled(config)
        )
    literature_enabled = bool(literature_enabled)

    if rag_enabled is None:
        context_value = context.get("rag_enabled")
        rag_enabled = bool(context_value) if context_value is not None else True
    if consensus_enabled is None:
        context_value = context.get("consensus_enabled")
        consensus_enabled = bool(context_value) if context_value is not None else True
    rag_enabled = bool(rag_enabled)
    consensus_enabled = bool(consensus_enabled)
    context["rag_enabled"] = rag_enabled
    context["consensus_enabled"] = consensus_enabled

    _cfg = apply_optimization_context(config, context)
    log_dir = Path(_cfg.get("log_dir", "data/blackboard"))

    initial = build_initial_state(
        smiles,
        drug_name,
        endpoints,
        run_id,
        optimization_context=context,
        target_only=target_only,
        rag_enabled=rag_enabled,
        consensus_enabled=consensus_enabled,
    )
    initial["config"] = _cfg
    supported_targets, unsupported_targets = _partition_detox_policy_endpoints(endpoints, _cfg)
    if unsupported_targets:
        initial["resolved_target_endpoints"] = supported_targets
    run_id = initial["run_id"]

    # ── Set up logging ────────────────────────────────────────────────
    log_dir.mkdir(parents=True, exist_ok=True)
    log_file = log_dir / f"{run_id}.jsonl"
    setup_logger(log_file)

    # ── Build and run graph ───────────────────────────────────────────
    graph = create_drugtox_graph(
        config=_cfg,
        target_only=target_only,
        literature_enabled=literature_enabled,
    )
    result = graph.invoke(
        initial,
        config={"configurable": {"thread_id": run_id}},
    )

    # ── Persist blackboard snapshot ───────────────────────────────────
    if not target_only:
        try:
            snapshot(run_id)
        except Exception:
            pass  # snapshot failure must not block reporting

    return dict(result)


# ═══════════════════════════════════════════════════════════════════════
# Batch mode
# ═══════════════════════════════════════════════════════════════════════

def run_batch(
    csv_path: str,
    endpoints: list[str],
    config: dict[str, Any] | None = None,
    optimization_context: dict[str, Any] | None = None,
    target_only: bool | None = None,
    literature_enabled: bool | None = None,
    rag_enabled: bool | None = None,
    consensus_enabled: bool | None = None,
) -> list[dict[str, Any]]:
    """Run DrugToxAgent on every row of a CSV file.

    Expected columns: ``smiles`` and/or ``name`` and/or ``input``.
    ``endpoints`` column is optional and overrides the CLI-level default.
    ``target_only`` / ``literature_enabled`` / ``rag_enabled`` /
    ``consensus_enabled`` switch every row (see :func:`run_single`).
    """
    results: list[dict[str, Any]] = []
    path = Path(csv_path)
    if not path.exists():
        raise BatchFileError(f"batch file not found: {csv_path}")

    with open(path, newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        # Build a mapping of column names to sets of normalized words for heuristic detection
        col_words: dict[str, set[str]] = {}
        for col in reader.fieldnames or []:
            words = set(re.sub(r'[\s_]+', ' ', col.strip().lower()).split())
            col_words[col] = {w for w in words if w}
        # Identify the relevant columns based on keywords
        input_col = smiles_col = name_col = endpoints_col = ""
        for col, words in col_words.items():
            if "input" in words or "query" in words:
                input_col = col
            if "smiles" in words:
                smiles_col = col
            if "name" in words or "drug" in words:
                name_col = col
            if "endpoints" in words or "endpoint" in words or "targets" in words or "target" in words:
                endpoints_col = col
        # Validate that at least one of the input columns is present
        for row_idx, row in enumerate(reader, start=1):
            raw_input = row.get(input_col, "").strip()
            raw_smiles = row.get(smiles_col, "").strip()
            name = row.get(name_col, "").strip()
            row_eps = row.get(endpoints_col, "").strip()

            # Prefer unified "input" column, then fall back to separate cols
            try:
                if raw_input:
                    resolved = resolve_input(raw_input)
                elif raw_smiles or name:
                    resolved = resolve_input(raw_smiles or name)
                    if name and not resolved["drug_name"]:
                        resolved["drug_name"] = name
                else:
                    print(f"Warning: row {row_idx} empty — skipping", file=sys.stderr)
                    continue
            except Exception as exc:
                # Per-row isolation: one unresolvable input must not abort the batch.
                print(f"[batch] row {row_idx} failed to resolve input: {exc}", file=sys.stderr)
                results.append({
                    "row": row_idx,
                    "input": raw_input or raw_smiles or name,
                    "error": f"input_resolution_failed: {exc}",
                })
                continue

            eps = validate_endpoints(row_eps.split(",")) if row_eps else endpoints

            if not resolved["smiles"]:
                print(
                    f"[batch] row {row_idx}: no SMILES resolved for "
                    f"{resolved['drug_name'] or '<empty>'} — toxicity prediction will be skipped",
                    file=sys.stderr,
                )

            print(
                f"[batch] row {row_idx}: {resolved['drug_name'] or resolved['smiles']}",
                file=sys.stderr,
            )
            try:
                state = run_single(
                    resolved["smiles"],
                    resolved["drug_name"],
                    eps,
                    config,
                    optimization_context=optimization_context,
                    target_only=target_only,
                    literature_enabled=literature_enabled,
                    rag_enabled=rag_enabled,
                    consensus_enabled=consensus_enabled,
                )
                report = format_report(state)
                report["input_type"] = resolved["input_type"]
                results.append(report)
            except Exception as exc:
                print(f"[batch] row {row_idx} failed: {exc}", file=sys.stderr)
                results.append({
                    "drug_name": resolved["drug_name"],
                    "smiles": resolved["smiles"],
                    "error": str(exc),
                })

    return results


# ═══════════════════════════════════════════════════════════════════════
# CLI argument parser
# ═══════════════════════════════════════════════════════════════════════

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="drugtoxagent",
        description="DrugToxAgent — multi-agent toxicity auditing and rescue",
    )
    # ── Input modes (mutually exclusive) ──────────────────────────────
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument(
        "-i", "--input",
        dest="input_text",
        help=(
            "SMILES, drug name, or natural language query. "
            "Auto-detected: e.g. 'CCO', 'Acetaminophen', "
            "'Acetaminophen对肝脏有什么毒性风险？'"
        ),
    )
    group.add_argument(
        "--batch",
        help="Path to CSV file for batch analysis (columns: input/smiles/name, endpoints)",
    )

    # ── Options ───────────────────────────────────────────────────────
    parser.add_argument(
        "--endpoints",
        default=None,
        help="Comma-separated toxicity endpoints (default: DILI,hERG,Ames,carcinogenicity,respiratory_toxicity)",
    )
    parser.add_argument(
        "--output", "-o",
        help="Write JSON report to file instead of stdout",
    )
    parser.add_argument(
        "--config",
        help="Path to YAML config file (default: configs/system_config.yaml)",
    )
    parser.add_argument(
        "--run-id",
        help="Custom run ID (default: auto-generated)",
    )
    target_group = parser.add_mutually_exclusive_group()
    target_group.add_argument(
        "--target-only",
        dest="target_only",
        action="store_true",
        help=(
            "Fast path for bulk screening: predict only --endpoints, skip the fixed "
            "five-endpoint panel, 3D/docking/SIMG structure optics, the HITL "
            "review and the ADMETopt optimization pipeline. Also settable via "
            "toxicity.target_only in the config."
        ),
    )
    target_group.add_argument(
        "--no-target-only",
        dest="target_only",
        action="store_false",
        help="Force the full pipeline even when the config enables toxicity.target_only",
    )
    parser.add_argument(
        "--no-literature",
        dest="literature_enabled",
        action="store_false",
        help=(
            "Target-only speed opt-out: drop the literature branch entirely. The final "
            "binary call then loses the literature vote and reverts to the tool consensus."
        ),
    )
    parser.add_argument(
        "--no-rag",
        dest="rag_enabled",
        action="store_false",
        help=(
            "Ablation: keep the literature agent but disable its external retrieval "
            "(PubMed / EuropePMC / PubChem / local KB). With no documents there is "
            "nothing to extract, so no literature evidence is produced."
        ),
    )
    parser.add_argument(
        "--no-consensus",
        dest="consensus_enabled",
        action="store_false",
        help=(
            "Ablation: skip conflict detection, the LLM debate and the fusion vote; "
            "the verdict comes straight from the toxicity tool panel."
        ),
    )
    parser.set_defaults(
        target_only=None,
        literature_enabled=None,
        rag_enabled=None,
        consensus_enabled=None,
    )
    solubility_group = parser.add_mutually_exclusive_group()
    solubility_group.add_argument(
        "--solubility",
        dest="solubility_enabled",
        action="store_true",
        help="Enable the aqueous-solubility secondary ranking objective for this run",
    )
    solubility_group.add_argument(
        "--no-solubility",
        dest="solubility_enabled",
        action="store_false",
        help="Disable the aqueous-solubility secondary ranking objective for this run",
    )
    parser.set_defaults(solubility_enabled=False)

    return parser


# ═══════════════════════════════════════════════════════════════════════
# Entry point
# ═══════════════════════════════════════════════════════════════════════

def main(argv: list[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)

    try:
        # ── Load config ───────────────────────────────────────────────
        config_path = Path(args.config) if args.config else None
        config = load_config(config_path)
        optimization_context = {
            "solubility_enabled": bool(args.solubility_enabled),
            "solubility_intent_audit": {
                "prompt_id": "cli-solubility-choice-v1",
                "model": "not_applicable",
                "raw_response": None,
                "structured_response": {
                    "decision": "enabled" if args.solubility_enabled else "disabled"
                },
                "manual_fallback": False,
                "fallback_reason": None,
                "channel": "cli",
            },
        }
        if args.target_only is not None:
            # Explicit CLI choice wins over toxicity.target_only in the config.
            optimization_context["target_only"] = bool(args.target_only)
        if args.literature_enabled is not None:
            optimization_context["literature_enabled"] = bool(args.literature_enabled)
        if args.rag_enabled is not None:
            optimization_context["rag_enabled"] = bool(args.rag_enabled)
        if args.consensus_enabled is not None:
            optimization_context["consensus_enabled"] = bool(args.consensus_enabled)

        effective_target_only = (
            args.target_only
            if args.target_only is not None
            else config_target_only(config)
        )
        if args.literature_enabled is False and not effective_target_only:
            print(
                "[warn] --no-literature only applies to the target-only fast path; "
                "the full pipeline keeps the literature branch.",
                file=sys.stderr,
            )

        # ── Parse CLI endpoints (may be overridden by NL extraction) ──
        # None means --endpoints was not specified; NL extraction or defaults apply
        cli_endpoints = (
            validate_endpoints(args.endpoints.split(","))
            if args.endpoints is not None
            else None
        )

        # ── Dispatch by mode ──────────────────────────────────────────
        if args.batch:
            batch_eps = cli_endpoints if cli_endpoints is not None else list(DEFAULT_ENDPOINTS)
            reports = run_batch(
                args.batch,
                batch_eps,
                config,
                optimization_context=optimization_context,
                target_only=args.target_only,
                literature_enabled=args.literature_enabled,
                rag_enabled=args.rag_enabled,
                consensus_enabled=args.consensus_enabled,
            )
            output = json.dumps(reports, indent=2, ensure_ascii=False)
        else:
            resolved = resolve_input(args.input_text, cli_endpoints)
            raw_argv = argv if argv is not None else sys.argv[1:]
            explicit_no_sol = "--no-solubility" in raw_argv
            if not explicit_no_sol and resolved.get("solubility_enabled"):
                optimization_context["solubility_enabled"] = True
                optimization_context["solubility_intent_audit"]["structured_response"] = {
                    "decision": "enabled"
                }
                optimization_context["solubility_intent_audit"]["channel"] = "nl_switch_parser"
            if resolved.get("detox_enabled") is False:
                config = copy.deepcopy(config)
                config.setdefault("detox_optimization", {})["enabled"] = False
            elif resolved.get("detox_enabled") is True:
                config = copy.deepcopy(config)
                config.setdefault("detox_optimization", {})["enabled"] = True
            state = run_single(
                resolved["smiles"],
                resolved["drug_name"],
                resolved["endpoints"],
                config,
                args.run_id,
                optimization_context,
                target_only=args.target_only,
                literature_enabled=args.literature_enabled,
                rag_enabled=args.rag_enabled,
                consensus_enabled=args.consensus_enabled,
            )
            report = format_report(state)
            report["input_type"] = resolved["input_type"]
            report["parsed_switches"] = {
                "target_endpoints": resolved["endpoints"],
                "solubility_enabled": bool(optimization_context["solubility_enabled"]),
                "detox_enabled": bool((config.get("detox_optimization") or {}).get("enabled", False)),
                "parse_source": resolved.get("parse_source", "direct"),
            }
            output = json.dumps(report, indent=2, ensure_ascii=False)

        # ── Write output ──────────────────────────────────────────────
        if args.output:
            out_path = Path(args.output)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(output, encoding="utf-8")
            print(f"Report written to {out_path}", file=sys.stderr)
        else:
            print(output)

    except DrugToxError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        sys.exit(1)
    except Exception as exc:
        print(f"Unexpected error: {exc}", file=sys.stderr)
        sys.exit(2)


if __name__ == "__main__":
    main()
