"""
Wrapper functions for toxicity prediction APIs and models.
"""

from __future__ import annotations

from copy import deepcopy
import hashlib
import json
import os
import random
import re
import threading
import time
from datetime import datetime, timezone
from html.parser import HTMLParser
from pathlib import Path
from typing import Any
from urllib.parse import parse_qsl, quote, urljoin, urlsplit

from tools.toxicity_endpoint_registry import (
    count_registry_endpoints,
    count_total_risk_dimensions,
    resolve_endpoint,
    endpoint_registry_snapshot,
)
from utils.toxicity_summary import (
    FIXED_TOXICITY_ENDPOINTS,
    build_toxicity_summary,
    endpoint_component_tier,
)


def _taxonomy_normalize(name: Any) -> str:
    """Lazy wrapper around ``utils.endpoint_taxonomy.normalize_endpoint``.

    The import stays inside the call: ``tools/__init__`` imports this module
    while ``utils.endpoint_taxonomy`` may still be initialising, so a
    module-level import would deadlock the two packages.
    """
    from utils.endpoint_taxonomy import normalize_endpoint as _normalize

    return _normalize(str(name or ""))


PROTOX3_TOOL_NAME = "ProTox-3.0"
PROTOX3_DEFAULT_BASE_URL = "https://tox.charite.de/protox3/"
PROTOX3_DEFAULT_TIMEOUT_S = 45.0
PROTOX3_DEFAULT_MAX_DAILY_QUERIES = 250
PROTOX3_DEFAULT_MAX_RETRIES = 3
PROTOX3_RETRYABLE_HTTP_CODES = {408, 425, 429, 500, 502, 503, 504}
PROTOX3_WEB_SUBMIT_PATH = "index.php?site=compound_search_similarity"
PROTOX3_WEB_INPUT_PATH = "index.php?site=compound_input"
PROTOX3_DEFAULT_API_BASE_URL = "https://comptox.charite.de/protox3/"
PROTOX3_API_ENQUEUE_PATH = "src/api_enqueue.php"
PROTOX3_API_RETRIEVE_PATH = "src/api_retrieve.php"
PROTOX3_API_CSV_DIR = "csv/"
PROTOX3_MAX_SIMILAR_COMPOUNDS = 3
PROTOX3_MAX_PLOT_ARTIFACTS = 8
PROTOX3_MAX_HTML_SNIPPET_CHARS = 1200

TOXCSM_TOOL_NAME = "toxCSM"
TOXCSM_API_URLS: tuple[str, ...] = (
    "https://biosig.lab.uq.edu.au/toxcsm/api/predict",
    "http://biosig.lab.uq.edu.au/toxcsm/api/predict",
)
TOXCSM_PRED_TYPES: tuple[str, ...] = (
    "stress_response",
    "nuclear_response",
    "environmental",
    "organic",
    "human_dose_response",
    "genomic",
    "all",
)
TOXCSM_DEFAULT_TIMEOUT_S = 30.0
TOXCSM_DEFAULT_POLL_INTERVAL_S = 3.0
TOXCSM_DEFAULT_POLL_TIMEOUT_S = 180.0
TOXCSM_DEFAULT_MAX_RETRIES = 3
TOXCSM_RETRYABLE_HTTP_CODES = {408, 425, 429, 500, 502, 503, 504}
TOXCSM_CIRCUIT_BREAKER_THRESHOLD = 3
TOXCSM_CIRCUIT_BREAKER_WINDOW_S = 300.0
TOXCSM_CIRCUIT_BREAKER_COOLDOWN_S = 180.0

_TOXCSM_CACHE: dict[tuple[str, str], dict[str, Any]] = {}
_TOXCSM_CACHE_LOCK = threading.Lock()
_TOXCSM_CIRCUIT_BREAKERS: dict[str, dict[str, float]] = {}
_TOXCSM_CIRCUIT_BREAKERS_LOCK = threading.Lock()

ADMETLAB_TOOL_NAME = "ADMETlab 3.0"
ADMETLAB_DEFAULT_BASE_URL = "https://admetlab3.scbdd.com/"
ADMETLAB_DEFAULT_TIMEOUT_S = 30.0
ADMETLAB_DEFAULT_MAX_RETRIES = 3
ADMETLAB_OUTPUT_CSV_URL = "https://admetlab3.scbdd.com/static/apis/files/output.csv"
ADMETLAB_API_WASHMOL_PATH = "api/washmol"
ADMETLAB_API_SINGLE_ADMET_PATH = "api/single/admet"
ADMETLAB_RETRYABLE_HTTP_CODES = {408, 425, 429, 502, 503, 504}
ADMETLAB_CIRCUIT_BREAKER_THRESHOLD = 2
ADMETLAB_CIRCUIT_BREAKER_WINDOW_S = 120.0
ADMETLAB_CIRCUIT_BREAKER_COOLDOWN_S = 300.0

_ADMETLAB_OUTPUT_HEADERS: list[str] | None = None
_ADMETLAB_OUTPUT_HEADERS_LOCK = threading.Lock()
_ADMETLAB_API_FAILURES: list[float] = []
_ADMETLAB_API_CIRCUIT_OPEN_UNTIL = 0.0
_ADMETLAB_API_CIRCUIT_LOCK = threading.Lock()

DEEPTOXLAB_TOOL_NAME = "DeepToxLab"
DEEPTOXLAB_DEFAULT_BASE_URL = "https://deeptoxlab.scbdd.com/"
DEEPTOXLAB_DEFAULT_TIMEOUT_S = 45.0
DEEPTOXLAB_DEFAULT_MAX_RETRIES = 3
DEEPTOXLAB_RETRYABLE_HTTP_CODES = {408, 425, 429, 500, 502, 503, 504}
DEEPTOXLAB_API_SINGLE_PATH = "api/deeptoxlab/cal/single"

# Acute toxicity and toxicity targets are always computed by the service.
# An empty shorthand set therefore represents the minimum model set.
PROTOX3_MINIMAL_SHORTHANDS: tuple[str, ...] = ()

PROTOX3_ENDPOINT_TO_SHORTHANDS: dict[str, tuple[str, ...]] = {
    "hepatotoxicity": ("dili",),
    "neurotoxicity": ("neuro",),
    "nephrotoxicity": ("nephro",),
    "respiratory_toxicity": ("respi",),
    "cardiotoxicity": ("cardio",),
    "carcinogenicity": ("carcino",),
    "immunotoxicity": ("immuno",),
    "mutagenicity": ("mutagen",),
    "cytotoxicity": ("cyto",),
    "bbb": ("bbb",),
    "ecotoxicity": ("eco",),
    "clinical_toxicity": ("clinical",),
    "nutritional_toxicity": ("nutri",),
    "nr_ahr": ("nr_ahr",),
    "nr_ar": ("nr_ar",),
    "nr_ar_lbd": ("nr_ar_lbd",),
    "nr_aromatase": ("nr_aromatase",),
    "nr_er": ("nr_er",),
    "nr_er_lbd": ("nr_er_lbd",),
    "nr_ppar_gamma": ("nr_ppar_gamma",),
    "sr_are": ("sr_are",),
    "sr_hse": ("sr_hse",),
    "sr_mmp": ("sr_mmp",),
    "sr_p53": ("sr_p53",),
    "sr_atad5": ("sr_atad5",),
    "mie_thr_alpha": ("mie_thr_alpha",),
    "mie_thr_beta": ("mie_thr_beta",),
    "mie_ttr": ("mie_ttr",),
    "mie_ryr": ("mie_ryr",),
    "mie_gabar": ("mie_gabar",),
    "mie_nmdar": ("mie_nmdar",),
    "mie_ampar": ("mie_ampar",),
    "mie_kar": ("mie_kar",),
    "mie_ache": ("mie_ache",),
    "mie_car": ("mie_car",),
    "mie_pxr": ("mie_pxr",),
    "mie_nadhox": ("mie_nadhox",),
    "mie_vgsc": ("mie_vgsc",),
    "mie_nis": ("mie_nis",),
    "cyp1a2": ("CYP1A2",),
    "cyp2c19": ("CYP2C19",),
    "cyp2c9": ("CYP2C9",),
    "cyp2d6": ("CYP2D6",),
    "cyp3a4": ("CYP3A4",),
    "cyp2e1": ("CYP2E1",),
}

PROTOX3_SHORTHAND_TO_ENDPOINT: dict[str, str] = {}
for _endpoint_name, _shorthands in PROTOX3_ENDPOINT_TO_SHORTHANDS.items():
    for _shorthand in _shorthands:
        PROTOX3_SHORTHAND_TO_ENDPOINT.setdefault(_shorthand.lower(), _endpoint_name)


def _normalize_smiles(smiles: str) -> str:
    return (smiles or "").strip()

def _normalize_drug_name(drug_name: str) -> str:
    return " ".join(str(drug_name or "").strip().lower().split())


def _normalize_endpoint_name(endpoint: str) -> str:
    normalized = re.sub(r"[\s\-]+", "_", str(endpoint or "").strip().lower())
    aliases = {
        "dili": "hepatotoxicity",
        "hepato": "hepatotoxicity",
        "hepatotoxic": "hepatotoxicity",
        "neuro": "neurotoxicity",
        "nephro": "nephrotoxicity",
        "respi": "respiratory_toxicity",
        "cardio": "cardiotoxicity",
        "carcino": "carcinogenicity",
        "immuno": "immunotoxicity",
        "mutagen": "mutagenicity",
        "cyto": "cytotoxicity",
        "eco": "ecotoxicity",
        "clinical": "clinical_toxicity",
        "nutri": "nutritional_toxicity",
    }
    return aliases.get(normalized, normalized)


def _normalize_requested_endpoints(endpoints: list[str] | None, tool_name: str = "") -> list[str]:
    normalized: list[str] = []
    for endpoint in endpoints or []:
        raw_value = str(endpoint or "").strip()
        if not raw_value:
            continue
        resolved = resolve_endpoint(tool_name, raw_value)
        normalized.append(str(resolved.get("canonical_name") or _normalize_endpoint_name(raw_value)))
    return list(dict.fromkeys(normalized))


def _ensure_tool_result_shape(result: dict[str, Any] | None) -> dict[str, Any]:
    payload = dict(result or {})
    payload.setdefault("tool", "unknown")
    payload.setdefault("input_smiles", "")
    payload.setdefault("canonical_smiles", None)
    payload.setdefault("status", "unknown")
    payload["endpoint_predictions"] = (
        dict(payload.get("endpoint_predictions", {}) or {})
        if isinstance(payload.get("endpoint_predictions"), dict)
        else {}
    )
    payload["tool_specific_predictions"] = (
        dict(payload.get("tool_specific_predictions", {}) or {})
        if isinstance(payload.get("tool_specific_predictions"), dict)
        else {}
    )
    payload["parsed"] = dict(payload.get("parsed", {}) or {}) if isinstance(payload.get("parsed"), dict) else {}
    payload["raw"] = dict(payload.get("raw", {}) or {}) if isinstance(payload.get("raw"), dict) else {}
    payload["warnings"] = list(payload.get("warnings", []) or [])
    payload["structural_alerts"] = list(payload.get("structural_alerts", []) or [])
    payload["visualization_payloads"] = (
        dict(payload.get("visualization_payloads", {}) or {})
        if isinstance(payload.get("visualization_payloads"), dict)
        else {}
    )
    return payload


def _promote_payload_to_tool_specific(
    tool_name: str,
    endpoint_name: str,
    payload: dict[str, Any],
) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
    resolved = resolve_endpoint(tool_name, endpoint_name)
    canonical_name = str(resolved.get("canonical_name") or _normalize_endpoint_name(endpoint_name))
    enriched_payload = dict(payload or {})
    enriched_payload.setdefault("raw_endpoint", endpoint_name)
    enriched_payload.setdefault("canonical_endpoint", canonical_name)
    enriched_payload.setdefault("registry_kind", resolved.get("kind"))
    registry_entry = resolved.get("registry_entry") if isinstance(resolved.get("registry_entry"), dict) else {}
    if registry_entry:
        enriched_payload.setdefault("registry_category", registry_entry.get("category"))

    if resolved.get("merge_enabled") and resolved.get("kind") == "toxicity_endpoint":
        return canonical_name, enriched_payload
    return None, enriched_payload


def _merge_tool_specific_predictions(
    tool_name: str,
    candidate_predictions: dict[str, Any] | None,
    existing_endpoint_predictions: dict[str, Any] | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    endpoint_predictions: dict[str, Any] = dict(existing_endpoint_predictions or {})
    tool_specific_predictions: dict[str, Any] = {}
    for endpoint_name, payload in (candidate_predictions or {}).items():
        # Aligned ADMETlab fields can be scalars (e.g. smiles string); skip
        # anything that is not a mapping so structured promotion stays valid.
        if not isinstance(payload, dict):
            continue
        payload_dict = dict(payload)
        canonical_name, enriched_payload = _promote_payload_to_tool_specific(
            tool_name,
            str(endpoint_name),
            payload_dict,
        )
        if canonical_name:
            endpoint_predictions[canonical_name] = enriched_payload
        elif enriched_payload is not None:
            tool_specific_predictions[str(endpoint_name)] = enriched_payload
    return endpoint_predictions, tool_specific_predictions


def _extract_visualization_payloads(payload: Any) -> dict[str, Any]:
    if not isinstance(payload, dict):
        return {}
    visualization_payloads: dict[str, Any] = {}
    for key, value in payload.items():
        normalized_key = str(key or "").strip().lower()
        if any(token in normalized_key for token in ("network", "sankey", "graph", "plot", "viz")):
            visualization_payloads[str(key)] = value
    return visualization_payloads


def _extract_structural_alerts(payload: Any) -> list[dict[str, Any]]:
    if not isinstance(payload, dict):
        return []
    alerts: list[dict[str, Any]] = []
    for key, value in payload.items():
        normalized_key = str(key or "").strip().lower()
        if "alert" not in normalized_key:
            continue
        if isinstance(value, list):
            for item in value:
                if isinstance(item, dict):
                    alerts.append(dict(item))
                else:
                    alerts.append({"value": item, "source_key": key})
        elif isinstance(value, dict):
            alerts.append({"source_key": key, **value})
        elif value not in {None, ""}:
            alerts.append({"value": value, "source_key": key})
    return alerts


def _stable_int_from_text(text: str) -> int:
    digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
    return int(digest[:12], 16)


def _env_flag(name: str, default: bool) -> bool:
    raw_value = os.getenv(name)
    if raw_value is None:
        return default
    return str(raw_value).strip().lower() in {"1", "true", "yes", "on"}


def _env_float(name: str, default: float) -> float:
    raw_value = os.getenv(name)
    if raw_value is None:
        return default
    try:
        return float(raw_value)
    except (TypeError, ValueError):
        return default


def _env_int(name: str, default: int) -> int:
    raw_value = os.getenv(name)
    if raw_value is None:
        return default
    try:
        return int(raw_value)
    except (TypeError, ValueError):
        return default


def _env_csv(name: str, default: tuple[str, ...]) -> tuple[str, ...]:
    raw_value = os.getenv(name)
    if raw_value is None:
        return default
    items = [item.strip() for item in str(raw_value).split(",") if item.strip()]
    return tuple(items) if items else default


def _project_root() -> Path:
    return Path(__file__).resolve().parents[1]


def _protox3_settings(config: dict[str, Any] | None = None) -> dict[str, Any]:
    config_dict = config if isinstance(config, dict) else {}
    protox_cfg = config_dict.get("protox3") if isinstance(config_dict.get("protox3"), dict) else {}

    ci_default_disabled = _env_flag("CI", False)
    enabled = protox_cfg.get("enabled")
    if enabled is None:
        enabled = _env_flag("PROTOX3_ENABLED", not ci_default_disabled)

    allow_network = protox_cfg.get("allow_network")
    if allow_network is None:
        allow_network = _env_flag("PROTOX3_ALLOW_NETWORK", True)

    allow_mock = protox_cfg.get("allow_mock")
    if allow_mock is None:
        allow_mock = _env_flag("PROTOX3_ALLOW_MOCK", False)

    base_url = str(
        protox_cfg.get("base_url")
        or os.getenv("PROTOX3_BASE_URL")
        or PROTOX3_DEFAULT_BASE_URL
    ).strip()

    api_base_url = str(
        protox_cfg.get("api_base_url")
        or os.getenv("PROTOX3_API_BASE_URL")
        or PROTOX3_DEFAULT_API_BASE_URL
    ).strip()

    state_dir = Path(
        str(
            protox_cfg.get("state_dir")
            or os.getenv("PROTOX3_STATE_DIR")
            or (_project_root() / "data" / "protox3")
        )
    )

    return {
        "enabled": bool(enabled),
        "allow_network": bool(allow_network),
        "allow_mock": bool(allow_mock),
        "base_url": base_url if base_url.endswith("/") else f"{base_url}/",
        "api_base_url": api_base_url if api_base_url.endswith("/") else f"{api_base_url}/",
        "timeout_s": float(protox_cfg.get("timeout_s") or _env_float("PROTOX3_TIMEOUT_S", PROTOX3_DEFAULT_TIMEOUT_S)),
        "max_retries": int(protox_cfg.get("max_retries") or _env_int("PROTOX3_MAX_RETRIES", PROTOX3_DEFAULT_MAX_RETRIES)),
        "max_daily_queries": int(protox_cfg.get("max_daily_queries") or _env_int("PROTOX3_MAX_DAILY_QUERIES", PROTOX3_DEFAULT_MAX_DAILY_QUERIES)),
        "state_dir": state_dir,
        "quota_file": Path(str(protox_cfg.get("quota_file") or os.getenv("PROTOX3_QUOTA_FILE") or (state_dir / "quota.json"))),
        "cache_dir": Path(str(protox_cfg.get("cache_dir") or os.getenv("PROTOX3_CACHE_DIR") or (state_dir / "cache"))),
    }


def _toxcsm_settings(config: dict[str, Any] | None = None) -> dict[str, Any]:
    config_dict = config if isinstance(config, dict) else {}
    toxcsm_cfg = config_dict.get("toxcsm") if isinstance(config_dict.get("toxcsm"), dict) else {}

    ci_default_disabled = _env_flag("CI", False)
    enabled = toxcsm_cfg.get("enabled")
    if enabled is None:
        enabled = _env_flag("TOXCSM_ENABLED", not ci_default_disabled)

    allow_network = toxcsm_cfg.get("allow_network")
    if allow_network is None:
        allow_network = _env_flag("TOXCSM_ALLOW_NETWORK", True)

    api_urls = toxcsm_cfg.get("api_urls")
    if not isinstance(api_urls, (list, tuple)) or not all(isinstance(item, str) and item.strip() for item in api_urls):
        api_urls = _env_csv("TOXCSM_API_URLS", TOXCSM_API_URLS)
    api_urls = tuple(str(item).strip() for item in api_urls if str(item).strip())

    return {
        "enabled": bool(enabled),
        "allow_network": bool(allow_network),
        "api_urls": api_urls or TOXCSM_API_URLS,
        "timeout_s": float(toxcsm_cfg.get("timeout_s") or _env_float("TOXCSM_TIMEOUT_S", TOXCSM_DEFAULT_TIMEOUT_S)),
        "poll_interval_s": float(toxcsm_cfg.get("poll_interval_s") or _env_float("TOXCSM_POLL_INTERVAL_S", TOXCSM_DEFAULT_POLL_INTERVAL_S)),
        "poll_timeout_s": float(toxcsm_cfg.get("poll_timeout_s") or _env_float("TOXCSM_POLL_TIMEOUT_S", TOXCSM_DEFAULT_POLL_TIMEOUT_S)),
        "max_retries": int(toxcsm_cfg.get("max_retries") or _env_int("TOXCSM_MAX_RETRIES", TOXCSM_DEFAULT_MAX_RETRIES)),
        "circuit_threshold": int(toxcsm_cfg.get("circuit_threshold") or _env_int("TOXCSM_CIRCUIT_THRESHOLD", TOXCSM_CIRCUIT_BREAKER_THRESHOLD)),
        "circuit_window_s": float(toxcsm_cfg.get("circuit_window_s") or _env_float("TOXCSM_CIRCUIT_WINDOW_S", TOXCSM_CIRCUIT_BREAKER_WINDOW_S)),
        "circuit_cooldown_s": float(toxcsm_cfg.get("circuit_cooldown_s") or _env_float("TOXCSM_CIRCUIT_COOLDOWN_S", TOXCSM_CIRCUIT_BREAKER_COOLDOWN_S)),
    }


def _canonicalize_smiles(smiles: str) -> dict[str, Any]:
    normalized_smiles = _normalize_smiles(smiles)
    if not normalized_smiles:
        return {"ok": False, "smiles": "", "error": "SMILES is empty."}

    try:
        from rdkit import Chem
    except ImportError:
        sanity_ok, sanity_error = _basic_smiles_sanity_check(normalized_smiles)
        if not sanity_ok:
            return {"ok": False, "smiles": normalized_smiles, "error": sanity_error or "SMILES sanity check failed."}
        return {"ok": True, "smiles": normalized_smiles, "warnings": ["RDKit unavailable; using input SMILES without canonicalization."]}

    mol = Chem.MolFromSmiles(normalized_smiles)
    if mol is None:
        return {"ok": False, "smiles": normalized_smiles, "error": "RDKit failed to parse SMILES."}

    canonical_smiles = Chem.MolToSmiles(mol, canonical=True)
    warnings: list[str] = []
    if canonical_smiles != normalized_smiles:
        warnings.append("SMILES canonicalized before ProTox-3.0 submission.")
    return {"ok": True, "smiles": canonical_smiles, "warnings": warnings}


def _basic_smiles_sanity_check(smiles: str) -> tuple[bool, str | None]:
    text = _normalize_smiles(smiles)
    if not text:
        return False, "SMILES is empty."

    round_balance = 0
    square_balance = 0
    ring_counts: dict[str, int] = {}

    i = 0
    while i < len(text):
        ch = text[i]
        if ch == "(":
            round_balance += 1
        elif ch == ")":
            round_balance -= 1
            if round_balance < 0:
                return False, "SMILES has unbalanced parentheses."
        elif ch == "[":
            square_balance += 1
        elif ch == "]":
            square_balance -= 1
            if square_balance < 0:
                return False, "SMILES has unbalanced brackets."
        elif ch == "%":
            token = text[i : i + 3]
            if len(token) == 3 and token[1:3].isdigit():
                ring_counts[token] = ring_counts.get(token, 0) + 1
                i += 2
            else:
                return False, "SMILES has an invalid ring closure token."
        elif ch.isdigit():
            ring_counts[ch] = ring_counts.get(ch, 0) + 1
        i += 1

    if round_balance != 0:
        return False, "SMILES has unbalanced parentheses."
    if square_balance != 0:
        return False, "SMILES has unbalanced brackets."
    if any(count % 2 == 1 for count in ring_counts.values()):
        return False, "SMILES has an unpaired ring closure index."
    return True, None


def _extract_molblock_from_sdf(sdf_text: str) -> str:
    if not sdf_text:
        return ""
    lines = sdf_text.replace("\r\n", "\n").replace("\r", "\n").split("\n")
    collected: list[str] = []
    for line in lines:
        collected.append(line)
        if line.strip() == "M  END":
            break
    if not collected or collected[-1].strip() != "M  END":
        return ""
    return "\n".join(collected).rstrip() + "\n"


def _protox_molfile_from_smiles(smiles: str, settings: dict[str, Any]) -> tuple[str, list[str]]:
    normalized = _normalize_smiles(smiles)
    if not normalized:
        raise ValueError("SMILES is empty.")

    try:
        from rdkit import Chem

        mol = Chem.MolFromSmiles(normalized)
        if mol is None:
            raise ValueError("RDKit failed to parse SMILES.")
        molblock = Chem.MolToMolBlock(mol)
        if molblock and "M  END" in molblock:
            return molblock, ["Converted SMILES to MOL using RDKit."]
    except ImportError:
        pass

    if not settings.get("allow_network", True):
        raise RuntimeError("Network disabled; cannot convert SMILES to MOL without RDKit.")

    import requests as _requests

    timeout_s = float(settings.get("timeout_s") or PROTOX3_DEFAULT_TIMEOUT_S)
    session = _requests.Session()
    session.headers.update({"User-Agent": "Mozilla/5.0"})

    candidates: list[tuple[str, str]] = [
        (
            "pubchem",
            f"https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/smiles/{quote(normalized, safe='')}/SDF?record_type=2d",
        ),
        ("cactus", f"https://cactus.nci.nih.gov/chemical/structure/{quote(normalized, safe='')}/sdf"),
    ]

    last_error: str | None = None
    for source, url in candidates:
        try:
            resp = session.get(url, timeout=timeout_s)
            resp.raise_for_status()
            molblock = _extract_molblock_from_sdf(resp.text or "")
            if molblock:
                return molblock, [f"Converted SMILES to MOL via {source}."]
            last_error = f"{source} returned no mol block."
        except Exception as exc:
            last_error = f"{source} failed: {exc}"
    raise RuntimeError(last_error or "Failed to convert SMILES to MOL.")


def _requested_protox_shorthands(endpoints: list[str] | None) -> tuple[str, ...]:
    ordered: list[str] = []
    seen: set[str] = set()
    for endpoint in endpoints or []:
        normalized = _normalize_endpoint_name(endpoint)
        for shorthand in PROTOX3_ENDPOINT_TO_SHORTHANDS.get(normalized, ()):
            key = shorthand.lower()
            if key in seen:
                continue
            ordered.append(shorthand)
            seen.add(key)
    return tuple(ordered)


def _protox_target_endpoint(shorthand: str) -> str:
    normalized = str(shorthand or "").strip()
    if not normalized:
        return ""
    return PROTOX3_SHORTHAND_TO_ENDPOINT.get(normalized.lower(), normalized.lower())


def _protox3_today_key() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d")


def _read_json_file(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}


def _write_json_file(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=True, indent=2), encoding="utf-8")


def _protox3_quota_status(settings: dict[str, Any]) -> dict[str, Any]:
    quota_file = settings["quota_file"]
    payload = _read_json_file(quota_file)
    today = _protox3_today_key()
    today_count = int(payload.get(today, 0))
    max_daily_queries = max(0, int(settings["max_daily_queries"]))
    return {
        "allowed": today_count < max_daily_queries,
        "today": today,
        "today_count": today_count,
        "max_daily_queries": max_daily_queries,
        "quota_file": str(quota_file),
    }


def _increment_protox3_quota(settings: dict[str, Any]) -> None:
    quota_file = settings["quota_file"]
    payload = _read_json_file(quota_file)
    today = _protox3_today_key()
    payload[today] = int(payload.get(today, 0)) + 1
    _write_json_file(quota_file, payload)


def _protox3_cache_key(route: str, smiles: str, shorthands: tuple[str, ...]) -> str:
    normalized = f"{route}|{smiles}|{','.join(shorthands)}"
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


def _read_protox3_cache(settings: dict[str, Any], cache_key: str) -> dict[str, Any] | None:
    cache_path = settings["cache_dir"] / f"{cache_key}.json"
    if not cache_path.exists():
        return None
    cached = _read_json_file(cache_path)
    return cached if cached else None


def _write_protox3_cache(settings: dict[str, Any], cache_key: str, result: dict[str, Any]) -> None:
    cache_path = settings["cache_dir"] / f"{cache_key}.json"
    _write_json_file(cache_path, result)


def _protox3_request(
    session,
    method: str,
    url: str,
    *,
    data: dict[str, Any] | None,
    timeout_s: float,
    max_retries: int = PROTOX3_DEFAULT_MAX_RETRIES,
    retryable_http_codes: set[int] | None = None,
    max_redirects: int = 3,
):
    import requests as _requests

    normalized_max_retries = max(1, int(max_retries or 1))
    retryable_codes = set(retryable_http_codes or PROTOX3_RETRYABLE_HTTP_CODES)

    def _backoff_seconds(attempt_index: int) -> float:
        return min(8.0, float(2 ** max(0, attempt_index - 1))) + random.uniform(0.0, 0.35)

    last_exc: Exception | None = None
    for attempt_index in range(1, normalized_max_retries + 1):
        request_method = method.upper()
        current_url = url
        current_data = data
        try:
            for _ in range(max_redirects + 1):
                response = session.request(
                    request_method,
                    current_url,
                    data=current_data,
                    timeout=timeout_s,
                    allow_redirects=False,
                )
                if response.status_code in {301, 302, 303, 307, 308}:
                    location = response.headers.get("Location")
                    if not location:
                        break
                    current_url = urljoin(current_url, location)
                    if response.status_code == 303:
                        request_method = "GET"
                        current_data = None
                    continue
                break

            status_code = getattr(response, "status_code", None)
            if (
                isinstance(status_code, int)
                and status_code in retryable_codes
                and attempt_index < normalized_max_retries
            ):
                wait_s = None
                if status_code == 429:
                    retry_after = getattr(response, "headers", {}).get("Retry-After")
                    if retry_after and str(retry_after).strip().isdigit():
                        wait_s = int(str(retry_after).strip()) + 1
                time.sleep(float(wait_s) if wait_s is not None else _backoff_seconds(attempt_index))
                continue

            return response
        except _requests.RequestException as exc:
            last_exc = exc
            response = getattr(exc, "response", None)
            status_code = getattr(response, "status_code", None)
            retryable = status_code in retryable_codes if isinstance(status_code, int) else True
            if attempt_index >= normalized_max_retries or not retryable:
                raise
            time.sleep(_backoff_seconds(attempt_index))

    if last_exc:
        raise last_exc
    raise RuntimeError("ProTox-3.0 request failed without exception detail.")


def _protox3_api_enqueue(session, settings: dict[str, Any], input_type: str, input_value: str, models: list[str]) -> dict[str, Any]:
    base_url = settings["api_base_url"]
    enqueue_url = urljoin(base_url, PROTOX3_API_ENQUEUE_PATH)
    payload = {
        "input_type": input_type,
        "input": input_value,
        "requested_data": json.dumps(models),
    }
    response = _protox3_request(
        session,
        "POST",
        enqueue_url,
        data=payload,
        timeout_s=settings["timeout_s"],
        max_retries=settings.get("max_retries", PROTOX3_DEFAULT_MAX_RETRIES),
    )
    text = (response.text or "").strip()
    if response.status_code == 200 and text:
        retry_after = response.headers.get("Retry-After")
        wait_s = None
        if retry_after and str(retry_after).strip().isdigit():
            wait_s = int(str(retry_after).strip()) + 1
        return {
            "ok": True,
            "task_id": text,
            "wait_s": wait_s,
            "status_code": response.status_code,
            "url": enqueue_url,
        }
    return {
        "ok": False,
        "status_code": response.status_code,
        "url": enqueue_url,
        "response_text": (response.text or "")[:4000],
    }


def _protox3_api_wait_until_ready(session, settings: dict[str, Any], task_id: str, max_attempts: int = 8) -> dict[str, Any]:
    base_url = settings["api_base_url"]
    retrieve_url = urljoin(base_url, PROTOX3_API_RETRIEVE_PATH)
    last_status_code = None
    for attempt in range(max_attempts):
        response = _protox3_request(
            session,
            "POST",
            retrieve_url,
            data={"id": task_id},
            timeout_s=settings["timeout_s"],
            max_retries=settings.get("max_retries", PROTOX3_DEFAULT_MAX_RETRIES),
        )
        last_status_code = response.status_code
        if response.status_code == 200:
            return {"ok": True, "status_code": response.status_code, "attempts": attempt + 1, "url": retrieve_url}
        if response.status_code in {403}:
            return {"ok": False, "status_code": response.status_code, "url": retrieve_url, "error": "Daily quota exceeded."}
        if response.status_code in {429}:
            retry_after = response.headers.get("Retry-After")
            wait_s = 10
            if retry_after and str(retry_after).strip().isdigit():
                wait_s = int(str(retry_after).strip()) + 1
            time.sleep(wait_s)
            continue
        if response.status_code == 404:
            time.sleep(30)
            continue
        return {"ok": False, "status_code": response.status_code, "url": retrieve_url, "response_text": (response.text or "")[:2000]}
    return {"ok": False, "status_code": last_status_code, "url": retrieve_url, "error": f"Task {task_id} not ready after {max_attempts} attempts."}


def _protox3_api_fetch_tsv(session, settings: dict[str, Any], filename: str) -> dict[str, Any]:
    import csv

    base_url = settings["api_base_url"]
    csv_url = urljoin(base_url, f"{PROTOX3_API_CSV_DIR}{filename}")
    response = _protox3_request(
        session,
        "GET",
        csv_url,
        data=None,
        timeout_s=settings["timeout_s"],
        max_retries=settings.get("max_retries", PROTOX3_DEFAULT_MAX_RETRIES),
    )
    if response.status_code != 200:
        return {"ok": False, "status_code": response.status_code, "url": csv_url, "response_text": (response.text or "")[:2000]}
    content = response.text or ""
    rows = list(csv.DictReader(content.splitlines(), delimiter="\t"))
    return {"ok": True, "status_code": response.status_code, "url": csv_url, "rows": rows, "raw": content}


def _protox3_parse_api_payload(task_id: str, fetched: dict[str, Any]) -> dict[str, Any]:
    parsed: dict[str, Any] = {
        "acute": {},
        "models": {},
        "targets": {"entries": []},
        "similar_compounds": [],
        "plots": [],
    }
    endpoint_predictions: dict[str, Any] = {}

    tox_class_rows = fetched.get("tox_class", {}).get("rows") if isinstance(fetched.get("tox_class"), dict) else None
    if isinstance(tox_class_rows, list) and tox_class_rows:
        row = tox_class_rows[0] if isinstance(tox_class_rows[0], dict) else {}
        ld50 = None
        tox_class = None
        prediction_accuracy = None
        for key, value in row.items():
            normalized_key = _protox_normalize_table_header(key)
            if normalized_key in {"ld50", "predicted_ld50", "oral_ld50", "oral_ld50_mg_per_kg"}:
                ld50 = _parse_float(value)
            if normalized_key in {"tox_class", "toxicity_class", "class"}:
                tox_class = _parse_int(value)
            if normalized_key in {
                "accuracy",
                "prediction_accuracy",
                "prediction_accuracy_percent",
                "prediction_accuracy_pct",
                "prediction_accuracy_percentage",
                "accuracy_percent",
            } or ("accuracy" in normalized_key and "prediction" in normalized_key):
                prediction_accuracy = _parse_float(value)
        if ld50 is not None:
            parsed["acute"]["oral_ld50_mg_per_kg"] = {"value": ld50, "unit": "mg/kg", "source": "api"}
            endpoint_predictions["acute_oral_ld50_mg_per_kg"] = parsed["acute"]["oral_ld50_mg_per_kg"]
        if tox_class is not None:
            parsed["acute"]["toxicity_class"] = {"value": tox_class, "source": "api"}
            endpoint_predictions["acute_toxicity_class"] = parsed["acute"]["toxicity_class"]
        if prediction_accuracy is not None:
            parsed["acute"]["prediction_accuracy_percent"] = {"value": prediction_accuracy, "unit": "percent", "source": "api"}

    model_rows = fetched.get("result", {}).get("rows") if isinstance(fetched.get("result"), dict) else None
    if isinstance(model_rows, list):
        for row in model_rows:
            if not isinstance(row, dict):
                continue
            model_name = None
            score = None
            label = None
            source = "api"
            for key, value in row.items():
                normalized_key = _protox_normalize_table_header(key)
                if normalized_key in {"model", "endpoint", "name", "shorthand"} and str(value).strip():
                    model_name = str(value).strip()
                if normalized_key in {"probability", "score", "confidence", "confidence_score", "value"}:
                    score = _parse_float(value)
                if normalized_key in {"prediction", "label", "class", "result"} and str(value).strip():
                    label = str(value).strip()
                if normalized_key == "source" and str(value).strip():
                    source = str(value).strip()
            if not model_name:
                continue
            endpoint = _protox_target_endpoint(model_name)
            if not endpoint:
                continue
            payload = {
                "label": _protox_label_from_binary(label),
                "value": score,
                "unit": "probability",
                "confidence_score": score,
                "raw_prediction": label,
                "source": source,
                "task_id": task_id,
            }
            parsed["models"][endpoint] = payload
            endpoint_predictions[endpoint] = payload

    target_rows = fetched.get("tox_targets", {}).get("rows") if isinstance(fetched.get("tox_targets"), dict) else None
    if isinstance(target_rows, list):
        targets: list[dict[str, Any]] = []
        for row in target_rows:
            if not isinstance(row, dict):
                continue
            target_name = None
            level = None
            extra_fields: dict[str, Any] = {}
            for key, value in row.items():
                lowered = str(key).strip().lower()
                normalized_key = re.sub(r"[^a-z0-9]+", "_", lowered).strip("_")
                if normalized_key in {"target", "tox_target", "toxicity_target", "gene", "name"} and str(value).strip():
                    target_name = str(value).strip()
                if normalized_key in {"level", "predicted_level", "activity", "class", "prediction"}:
                    level = value
                if normalized_key and normalized_key not in {
                    "target",
                    "tox_target",
                    "toxicity_target",
                    "gene",
                    "name",
                    "level",
                    "predicted_level",
                    "activity",
                    "class",
                    "prediction",
                }:
                    extra_fields[normalized_key] = value
            if not target_name:
                continue
            entry: dict[str, Any] = {
                "target": target_name,
                "level": level,
                "label": _protox_target_label(level),
                "source": "api",
                "task_id": task_id,
            }
            for normalized_key, value in extra_fields.items():
                numeric = _parse_float(value)
                if numeric is not None:
                    if "pharmacophore" in normalized_key and any(token in normalized_key for token in ("match", "score", "avg", "average")):
                        entry.setdefault("avg_pharmacophore_match", numeric)
                    if ("ligand" in normalized_key or "known_ligand" in normalized_key) and "similar" in normalized_key:
                        entry.setdefault("avg_ligand_similarity", numeric)
                    if normalized_key in {"avg_pharmacophore_match", "avg_ligand_similarity"}:
                        entry[normalized_key] = numeric
                entry.setdefault("raw_fields", {})[normalized_key] = value
            targets.append(entry)
        parsed["targets"]["entries"] = targets
        endpoint_predictions["tox_targets"] = {"value": targets, "source": "api", "task_id": task_id}

    return {"parsed": parsed, "endpoint_predictions": endpoint_predictions}


def _parse_float(value: Any) -> float | None:
    if value is None:
        return None
    text = str(value).strip().replace(",", "")
    if not text:
        return None
    try:
        return float(text)
    except (TypeError, ValueError):
        return None


def _parse_int(value: Any) -> int | None:
    numeric = _parse_float(value)
    if numeric is None:
        return None
    return int(round(numeric))


def _protox_truncate_snippet(value: Any, limit: int = PROTOX3_MAX_HTML_SNIPPET_CHARS) -> tuple[str, bool]:
    text = str(value or "")
    if len(text) <= limit:
        return text, False
    return text[:limit], True


def _protox_extract_tag_attr(tag_html: str, attr_name: str) -> str | None:
    match = re.search(
        rf"""\b{re.escape(attr_name)}\s*=\s*(?P<quote>["'])(?P<value>.*?)(?P=quote)""",
        tag_html or "",
        re.IGNORECASE | re.DOTALL,
    )
    if not match:
        return None
    return " ".join(str(match.group("value") or "").split()).strip() or None


def _protox_extract_img_artifacts(
    html: str,
    *,
    base_url: str = PROTOX3_DEFAULT_BASE_URL,
    limit: int = PROTOX3_MAX_PLOT_ARTIFACTS,
) -> tuple[list[dict[str, Any]], bool]:
    artifacts: list[dict[str, Any]] = []
    truncated = False
    for match in re.finditer(r"<img\b[^>]*>", html or "", re.IGNORECASE):
        if len(artifacts) >= limit:
            truncated = True
            break
        tag_html = match.group(0)
        src = _protox_extract_tag_attr(tag_html, "src")
        if not src:
            continue
        artifact = {
            "src": src,
            "resolved_src": urljoin(base_url, src) if not re.match(r"^https?://", src, re.IGNORECASE) else src,
            "alt": _protox_extract_tag_attr(tag_html, "alt"),
            "title": _protox_extract_tag_attr(tag_html, "title"),
            "class": _protox_extract_tag_attr(tag_html, "class"),
            "id": _protox_extract_tag_attr(tag_html, "id"),
            "source": "html",
        }
        artifacts.append(artifact)
    return artifacts, truncated


def _protox_extract_similar_compounds(html: str) -> tuple[list[dict[str, Any]], bool]:
    section_pattern = re.compile(
        r"(?P<section>(?:^|>|\n|\r)\s*Similar\s+compound\s*(?P<rank>[1-3])[\s\S]*?)(?=(?:(?:^|>|\n|\r)\s*Similar\s+compound\s*[1-3]\b|Toxicity\s+Targets\b|Comparison\s+of\b|ProTox\s*3\.0\b|</body>|$))",
        re.IGNORECASE,
    )
    sections = list(section_pattern.finditer(html or ""))
    compounds: list[dict[str, Any]] = []
    truncated = False
    for match in sections:
        if len(compounds) >= PROTOX3_MAX_SIMILAR_COMPOUNDS:
            truncated = True
            break
        section_html = str(match.group("section") or "")
        rank = _parse_int(match.group("rank"))
        similarity_match = re.search(
            r"(?:average\s+similarity|similarity)[^0-9]{0,40}([\d,.]+)\s*%",
            section_html,
            re.IGNORECASE,
        )
        structure_images, images_truncated = _protox_extract_img_artifacts(section_html, limit=2)
        snippet, snippet_truncated = _protox_truncate_snippet(section_html)
        evidence: list[dict[str, Any]] = []
        for image in structure_images:
            evidence.append({"type": "image", **image})
        if snippet:
            evidence.append({"type": "html_snippet", "html_snippet": snippet})
        entry: dict[str, Any] = {
            "rank": rank,
            "structure_evidence": evidence,
            "html_snippet": snippet,
        }
        similarity_percent = _parse_float(similarity_match.group(1)) if similarity_match else None
        if similarity_percent is not None:
            entry["similarity_percent"] = similarity_percent
        if structure_images:
            entry["structure_image"] = structure_images[0]
        compounds.append(entry)
        truncated = truncated or images_truncated or snippet_truncated
    compounds.sort(key=lambda item: item.get("rank") or 99)
    return compounds, truncated


def _protox_extract_distribution_plots(html: str) -> tuple[list[dict[str, Any]], bool]:
    plots: list[dict[str, Any]] = []
    comparison_match = re.search(
        r"(Comparison\s+of\s+input\s+compound\s+with\s+dataset\s+compounds[\s\S]{0,8000})",
        html or "",
        re.IGNORECASE,
    )
    candidate_html = comparison_match.group(1) if comparison_match else (html or "")
    images, truncated = _protox_extract_img_artifacts(candidate_html, limit=PROTOX3_MAX_PLOT_ARTIFACTS)
    for image in images:
        haystack = " ".join(
            str(image.get(key) or "")
            for key in ("src", "alt", "title", "class", "id")
        ).lower()
        if any(token in haystack for token in ("distribution", "plot", "hist", "density", "compare", "molecular", "dose")):
            plots.append(image)
    if not plots and comparison_match:
        plots = images
    return plots[:PROTOX3_MAX_PLOT_ARTIFACTS], truncated or len(plots) > PROTOX3_MAX_PLOT_ARTIFACTS


def _protox_label_from_binary(value: Any) -> str:
    text = str(value or "").strip().lower()
    if text in {"1", "1.0", "active", "yes", "true"}:
        return "high"
    if text in {"0", "0.0", "inactive", "no", "false"}:
        return "low"
    return "inconclusive"


def _protox_target_label(level: Any) -> str:
    numeric = _parse_int(level)
    if numeric is None:
        return "inconclusive"
    if numeric >= 3:
        return "high"
    if numeric >= 2:
        return "moderate"
    return "low"


def _protox_web_form_data(molfile: str, default_name: str) -> dict[str, Any]:
    return {
        "smilesString": molfile,
        "defaultName": str(default_name or "").strip() or "compound",
    }


def _build_protox_result(
    input_smiles: str,
    status: str,
    endpoint_predictions: dict[str, Any],
    warnings: list[str],
    raw: dict[str, Any],
    parsed: dict[str, Any] | None = None,
    errors: list[str] | None = None,
) -> dict[str, Any]:
    parsed_payload = parsed or {}
    acute = parsed_payload.get("acute", {}) if isinstance(parsed_payload, dict) else {}
    merged_endpoint_predictions, tool_specific_predictions = _merge_tool_specific_predictions(
        PROTOX3_TOOL_NAME,
        endpoint_predictions,
    )
    return _ensure_tool_result_shape({
        "tool": PROTOX3_TOOL_NAME,
        "input_smiles": input_smiles,
        "canonical_smiles": input_smiles or None,
        "status": status,
        "endpoint_predictions": merged_endpoint_predictions,
        "tool_specific_predictions": tool_specific_predictions,
        "warnings": list(warnings),
        "raw": raw,
        "parsed": parsed_payload,
        "visualization_payloads": _extract_visualization_payloads(parsed_payload) or _extract_visualization_payloads(raw),
        "errors": list(errors or []),
        "ld50": acute.get("oral_ld50_mg_per_kg", {}).get("value") or 0,
        "toxicity_class": acute.get("toxicity_class", {}).get("value") or 0,
    })


class _ProtoxTableParser(HTMLParser):
    def __init__(self):
        super().__init__()
        self.tables: list[list[dict[str, Any]]] = []
        self._table_rows: list[dict[str, Any]] = []
        self._current_row: list[str] = []
        self._current_cell: list[str] = []
        self._inside_table = False
        self._inside_row = False
        self._inside_cell = False
        self._row_has_header = False

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]):
        if tag == "table":
            self._inside_table = True
            self._table_rows = []
            return
        if tag == "tr" and self._inside_table:
            self._inside_row = True
            self._current_row = []
            self._row_has_header = False
            return
        if tag in {"td", "th"} and self._inside_row:
            self._inside_cell = True
            self._current_cell = []
            if tag == "th":
                self._row_has_header = True

    def handle_endtag(self, tag: str):
        if tag in {"td", "th"} and self._inside_cell:
            text = " ".join("".join(self._current_cell).split()).strip()
            self._current_row.append(text)
            self._inside_cell = False
            self._current_cell = []
            return
        if tag == "tr" and self._inside_row:
            if self._current_row:
                self._table_rows.append({
                    "cells": list(self._current_row),
                    "is_header": self._row_has_header,
                })
            self._inside_row = False
            self._current_row = []
            self._row_has_header = False
            return
        if tag == "table" and self._inside_table:
            if self._table_rows:
                self.tables.append(list(self._table_rows))
            self._inside_table = False
            self._table_rows = []

    def handle_data(self, data: str):
        if self._inside_cell and data:
            self._current_cell.append(data)


def _protox_normalize_table_header(value: Any) -> str:
    text = " ".join(str(value or "").split()).strip().lower()
    return re.sub(r"[^a-z0-9]+", "_", text).strip("_")


def _protox_unescape_js_string(value: str) -> str:
    if not value:
        return ""
    unescaped = (
        value.replace("\\\\", "\\")
        .replace("\\n", "\n")
        .replace("\\r", "\r")
        .replace("\\t", "\t")
        .replace("\\\"", "\"")
        .replace("\\'", "'")
    )
    return unescaped


def _extract_protox_ajax_context(html: str, settings: dict[str, Any]) -> dict[str, Any] | None:
    if not re.search(r"run_models\.php", html or "", re.IGNORECASE):
        return None

    if (
        re.search(r"localStorage\.getItem\(\s*['\"]molFile['\"]\s*\)", html or "")
        and re.search(r"\bvar\s+server_id\s*=\s*['\"]\s*['\"]\s*;", html or "")
    ):
        base_url = str(settings.get("base_url", "")).strip()
        return {
            "run_models_url": urljoin(base_url if base_url.endswith("/") else f"{base_url}/", "src/run_models.php"),
            "server_id": "",
            "mol": "",
            "requires_browser_state": True,
        }

    mol_match = re.search(
        r"\bmolSave\s*=\s*(?P<quote>['\"])(?P<value>[\s\S]*?)(?P=quote)\s*;",
        html or "",
        re.IGNORECASE,
    )
    server_id_match = re.search(
        r"\bserver_id\s*=\s*(?P<quote>['\"])?(?P<value>[a-zA-Z0-9_\-]+)(?P=quote)?\s*;",
        html or "",
        re.IGNORECASE,
    )
    if not mol_match or not server_id_match:
        return None

    main_url_match = re.search(
        r"\bmain_url\s*=\s*(?P<quote>['\"])(?P<value>[^'\"]+)(?P=quote)\s*;",
        html or "",
        re.IGNORECASE,
    )
    base = str(main_url_match.group("value")).strip() if main_url_match else settings.get("base_url", "")
    if not base:
        base = settings.get("base_url", "")

    if re.match(r"^https?://", base, re.IGNORECASE):
        base_url = base if base.endswith("/") else f"{base}/"
    else:
        base_url = urljoin(settings.get("base_url", ""), base.lstrip("/"))
        base_url = base_url if base_url.endswith("/") else f"{base_url}/"

    return {
        "run_models_url": urljoin(base_url, "src/run_models.php"),
        "server_id": str(server_id_match.group("value") or "").strip(),
        "mol": _protox_unescape_js_string(str(mol_match.group("value") or "")),
        "requires_browser_state": False,
    }


def _parse_protox_models_json(payload: Any) -> dict[str, Any]:
    if isinstance(payload, (bytes, bytearray)):
        try:
            payload = payload.decode("utf-8", errors="ignore")
        except Exception:
            payload = str(payload)

    if isinstance(payload, str):
        try:
            payload = json.loads(payload)
        except json.JSONDecodeError:
            return {"ok": False, "models": {}, "warnings": ["ProTox-3.0 AJAX response is not valid JSON."]}

    if not isinstance(payload, dict):
        return {"ok": False, "models": {}, "warnings": ["ProTox-3.0 AJAX response has an unexpected shape."]}

    models: dict[str, Any] = {}
    for shorthand, entry in payload.items():
        if not isinstance(entry, dict):
            continue
        endpoint_name = _protox_target_endpoint(str(shorthand))
        if not endpoint_name:
            continue
        prediction_value = entry.get("Prediction") or entry.get("prediction") or ""
        probability_value = entry.get("Probability") or entry.get("probability")
        probability = _parse_float(probability_value) if probability_value is not None else None
        if probability is None:
            probability = _parse_float(prediction_value)
        models[endpoint_name] = {
            "label": _protox_label_from_binary(prediction_value),
            "value": probability,
            "unit": "probability",
            "confidence_score": probability,
            "raw_prediction": prediction_value,
            "source": "html_ajax",
            "note": f"Parsed from ProTox-3.0 AJAX model response shorthand: {shorthand}",
        }

    return {"ok": True, "models": models, "warnings": []}


def _parse_protox_html(html: str) -> dict[str, Any]:
    parser = _ProtoxTableParser()
    parser.feed(html or "")

    endpoint_predictions: dict[str, Any] = {}
    acute: dict[str, Any] = {}
    models: dict[str, Any] = {}
    targets: dict[str, Any] = {"entries": []}
    warnings: list[str] = []

    ld50_match = re.search(r"LD\s*50[^0-9]{0,60}([\d,.]+)\s*mg\s*(?:/)?\s*kg", html or "", re.IGNORECASE)
    tox_class_match = re.search(r"tox(?:icity)?\s*class[^0-9]{0,20}([1-6])", html or "", re.IGNORECASE)
    prediction_accuracy_match = re.search(
        r"prediction\s+accuracy[^0-9]{0,40}([\d,.]+)\s*%",
        html or "",
        re.IGNORECASE,
    )
    average_similarity_match = re.search(
        r"average\s+similarity[^0-9]{0,40}([\d,.]+)\s*%",
        html or "",
        re.IGNORECASE,
    )
    if ld50_match:
        value = _parse_float(ld50_match.group(1))
        acute["oral_ld50_mg_per_kg"] = {
            "label": "numeric",
            "value": value,
            "unit": "mg/kg",
            "note": "Parsed from ProTox-3.0 HTML acute toxicity section.",
        }
        endpoint_predictions["oral_ld50_mg_per_kg"] = acute["oral_ld50_mg_per_kg"]
    if tox_class_match:
        tox_class = _parse_int(tox_class_match.group(1))
        acute["toxicity_class"] = {
            "label": str(tox_class) if tox_class is not None else "unknown",
            "value": tox_class,
            "unit": "class",
            "note": "Parsed from ProTox-3.0 HTML acute toxicity section.",
        }
        endpoint_predictions["toxicity_class"] = acute["toxicity_class"]
    if prediction_accuracy_match:
        acute["prediction_accuracy_percent"] = {
            "value": _parse_float(prediction_accuracy_match.group(1)),
            "unit": "percent",
            "source": "html",
            "note": "Parsed from ProTox-3.0 HTML acute toxicity section.",
        }
    if average_similarity_match:
        acute["average_similarity_percent"] = {
            "value": _parse_float(average_similarity_match.group(1)),
            "unit": "percent",
            "source": "html",
            "note": "Parsed from ProTox-3.0 HTML comparison section.",
        }
    if (ld50_match or tox_class_match) and "prediction_accuracy_percent" not in acute:
        warnings.append("ProTox-3.0 HTML acute toxicity section did not expose prediction accuracy.")

    for table in parser.tables:
        header_row = next((row for row in table if row.get("is_header")), None)
        table_rows = list(table or [])
        if not table_rows:
            continue

        if not header_row:
            candidate = table_rows[0].get("cells", [])
            normalized_candidate = [_protox_normalize_table_header(cell) for cell in candidate]
            header_tokens = {"shorthand", "model", "target", "prediction", "probability", "result", "confidence"}
            if len(candidate) >= 2 and sum(1 for item in normalized_candidate if item in header_tokens) >= 2:
                header_row = {"cells": list(candidate), "is_header": True}
                data_rows = [row.get("cells", []) for row in table_rows[1:]]
            else:
                continue
        else:
            data_rows = [row.get("cells", []) for row in table_rows if not row.get("is_header")]

        headers = [_protox_normalize_table_header(cell) for cell in header_row.get("cells", [])]

        shorthand_idx = next((idx for idx, h in enumerate(headers) if h in {"shorthand", "model", "endpoint"}), -1)
        prediction_idx = next((idx for idx, h in enumerate(headers) if h in {"prediction", "result"}), -1)
        probability_idx = next((idx for idx, h in enumerate(headers) if h in {"probability", "confidence"}), -1)

        if shorthand_idx >= 0 and prediction_idx >= 0 and shorthand_idx < len(headers):
            for cells in data_rows:
                if shorthand_idx >= len(cells):
                    continue
                shorthand = cells[shorthand_idx]
                endpoint_name = _protox_target_endpoint(shorthand)
                probability = _parse_float(cells[probability_idx]) if probability_idx >= 0 and probability_idx < len(cells) else None
                prediction_value = cells[prediction_idx] if prediction_idx < len(cells) else ""
                if not endpoint_name:
                    continue
                models[endpoint_name] = {
                    "label": _protox_label_from_binary(prediction_value),
                    "value": probability if probability is not None else _parse_float(prediction_value),
                    "unit": "probability",
                    "confidence_score": probability if probability is not None else _parse_float(prediction_value),
                    "raw_prediction": prediction_value,
                    "source": "html",
                    "note": f"Parsed from ProTox-3.0 HTML model table shorthand: {shorthand}",
                }
                endpoint_predictions[endpoint_name] = models[endpoint_name]
            continue

        target_idx = next((idx for idx, h in enumerate(headers) if h in {"target", "protein", "toxicity_target"} or "target" in h), -1)
        if target_idx >= 0 and shorthand_idx < 0:
            pharmacophore_idx = next((idx for idx, h in enumerate(headers) if "pharmacophore" in h), -1)
            ligand_similarity_idx = next((idx for idx, h in enumerate(headers) if "ligand" in h and "similar" in h), -1)
            target_entries: list[dict[str, Any]] = []
            for cells in data_rows:
                if target_idx >= len(cells):
                    continue
                target_name = cells[target_idx]
                prediction_value = cells[prediction_idx] if prediction_idx < len(cells) else ""
                entry: dict[str, Any] = {
                    "target": target_name,
                    "label": _protox_target_label(prediction_value),
                    "value": _parse_int(prediction_value),
                    "level": prediction_value,
                    "unit": "binding_level",
                    "source": "html",
                    "note": f"Parsed from ProTox-3.0 HTML target table: {target_name}",
                }
                if pharmacophore_idx >= 0 and pharmacophore_idx < len(cells):
                    pharmacophore_value = _parse_float(cells[pharmacophore_idx])
                    if pharmacophore_value is not None:
                        entry["avg_pharmacophore_match"] = pharmacophore_value
                if ligand_similarity_idx >= 0 and ligand_similarity_idx < len(cells):
                    ligand_similarity_value = _parse_float(cells[ligand_similarity_idx])
                    if ligand_similarity_value is not None:
                        entry["avg_ligand_similarity"] = ligand_similarity_value
                target_entries.append(entry)
            if target_entries:
                targets["entries"].extend(target_entries)
                endpoint_predictions["tox_targets"] = {"value": list(target_entries), "source": "html"}

    similar_compounds, similar_truncated = _protox_extract_similar_compounds(html)
    plots, plots_truncated = _protox_extract_distribution_plots(html)
    if not similar_compounds:
        warnings.append("ProTox-3.0 HTML did not expose similar compound sections.")
    if not plots:
        warnings.append("ProTox-3.0 HTML did not expose distribution plot artifacts.")
    if similar_truncated:
        warnings.append("ProTox-3.0 similar compound evidence was truncated to keep payload size bounded.")
    if plots_truncated:
        warnings.append("ProTox-3.0 plot/image artifacts were truncated to keep payload size bounded.")

    if not acute and not models and not targets.get("entries"):
        warnings.append("No ProTox-3.0 HTML sections could be parsed from the response.")
        if re.search(r"run_models\.php", html or "", re.IGNORECASE):
            warnings.append(
                "ProTox-3.0 response appears to rely on client-side JavaScript/AJAX (run_models.php); HTML-only parsing may be insufficient."
            )

    return {
        "endpoint_predictions": endpoint_predictions,
        "parsed": {
            "acute": acute,
            "models": models,
            "targets": targets,
            "similar_compounds": similar_compounds,
            "plots": plots,
        },
        "warnings": warnings,
    }


def _call_protox_web_route(session, settings: dict[str, Any], smiles: str, shorthands: tuple[str, ...]) -> dict[str, Any]:
    submit_url = urljoin(settings["base_url"], PROTOX3_WEB_SUBMIT_PATH)
    referer = urljoin(settings["base_url"], PROTOX3_WEB_INPUT_PATH)
    try:
        session.get(referer, timeout=settings["timeout_s"])
    except Exception:
        pass
    molfile, mol_warnings = _protox_molfile_from_smiles(smiles, settings)
    response = session.post(
        submit_url,
        data=_protox_web_form_data(molfile, smiles),
        headers={
            "Referer": referer,
        },
        timeout=settings["timeout_s"],
    )
    response.raise_for_status()
    html = response.text or ""
    html_snippet, html_snippet_truncated = _protox_truncate_snippet(html)
    parsed = _parse_protox_html(html)
    if mol_warnings:
        parsed.setdefault("warnings", []).extend(mol_warnings)

    server_id_match = re.search(r"\bserver_id\s*=\s*['\"](?P<value>[A-Za-z0-9_\-]+)['\"]\s*;", html or "", re.IGNORECASE)
    server_id = str(server_id_match.group("value") or "").strip() if server_id_match else ""
    if server_id:
        parsed.setdefault("parsed", {})["server_id"] = server_id
        parsed.setdefault("parsed", {})["molfile"] = molfile

    if not parsed.get("endpoint_predictions"):
        ajax_context = _extract_protox_ajax_context(html, settings)
        if ajax_context and ajax_context.get("requires_browser_state"):
            parsed.setdefault("warnings", []).append(
                "ProTox-3.0 requires browser localStorage/session to run models; server-side scraping cannot obtain predictions from this route."
            )
            parsed.setdefault("parsed", {})["ajax_context"] = {
                "run_models_url": ajax_context.get("run_models_url"),
                "requires_browser_state": True,
            }
        elif ajax_context and server_id:
            ajax_response = session.post(
                ajax_context["run_models_url"],
                data={
                    "models": " ".join(shorthands),
                    "sdfile": "empty",
                    "mol": molfile,
                    "id": server_id,
                },
                headers={"Referer": submit_url},
                timeout=settings["timeout_s"],
            )
            ajax_response.raise_for_status()
            models_json = _parse_protox_models_json(ajax_response.text)
            parsed_models = models_json.get("models", {}) if isinstance(models_json, dict) else {}
            if parsed_models:
                parsed.setdefault("parsed", {}).setdefault("models", {}).update(parsed_models)
                parsed.setdefault("endpoint_predictions", {}).update(parsed_models)
            parsed.setdefault("warnings", []).extend(models_json.get("warnings", []) if isinstance(models_json, dict) else [])
            parsed.setdefault("parsed", {})["ajax_context"] = {
                "run_models_url": ajax_context.get("run_models_url"),
                "server_id": server_id,
            }
    elif shorthands and server_id:
        run_models_url = urljoin(settings["base_url"], "src/run_models.php")
        ajax_response = session.post(
            run_models_url,
            data={
                "models": " ".join(shorthands),
                "sdfile": "empty",
                "mol": molfile,
                "id": server_id,
            },
            headers={"Referer": submit_url},
            timeout=settings["timeout_s"],
        )
        ajax_response.raise_for_status()
        models_json = _parse_protox_models_json(ajax_response.text)
        parsed_models = models_json.get("models", {}) if isinstance(models_json, dict) else {}
        if parsed_models:
            parsed.setdefault("parsed", {}).setdefault("models", {}).update(parsed_models)
            parsed.setdefault("endpoint_predictions", {}).update(parsed_models)
        parsed.setdefault("warnings", []).extend(models_json.get("warnings", []) if isinstance(models_json, dict) else [])
        parsed.setdefault("parsed", {})["ajax_context"] = {
            "run_models_url": run_models_url,
            "server_id": server_id,
        }
    return {
        "route": "web",
        "response_size": len(html),
        "html_snippet": html_snippet,
        "html_snippet_truncated": html_snippet_truncated,
        "parsed": parsed,
    }


def _protox_attempt_plan(requested_shorthands: tuple[str, ...]) -> list[dict[str, Any]]:
    attempts: list[dict[str, Any]] = []
    minimal = PROTOX3_MINIMAL_SHORTHANDS
    attempts.append({"shorthands": requested_shorthands, "degradation": "primary"})
    if requested_shorthands != minimal:
        attempts.append({"shorthands": minimal, "degradation": "reduced_models"})

    deduped: list[dict[str, Any]] = []
    seen: set[tuple[str, ...]] = set()
    for attempt in attempts:
        key = tuple(attempt["shorthands"])
        if key in seen:
            continue
        deduped.append(attempt)
        seen.add(key)
    return deduped


def _mock_risk_label(seed: int) -> str:
    bucket = seed % 100
    if bucket < 20:
        return "high"
    if bucket < 55:
        return "medium"
    return "low"


def _mock_probability(seed: int) -> float:
    raw = (seed % 1000) / 1000.0
    clamped = max(0.05, min(raw, 0.99))
    return round(clamped, 3)

def _score_from_risk(label: str, seed: int) -> float | None:
    normalized = str(label or "").lower().strip()
    base = _mock_probability(seed)
    if normalized in {"high", "most"}:
        return round(max(0.75, base), 3)
    if normalized in {"medium", "moderate", "less"}:
        return round(min(max(base, 0.45), 0.74), 3)
    if normalized in {"low", "no"}:
        return round(min(base, 0.44), 3)
    return None


def _mock_ld50_mg_per_kg(seed: int) -> int:
    return int(50 + (seed % 4950))


def _mock_toxicity_class_from_ld50(ld50: int) -> int:
    if ld50 <= 5:
        return 1
    if ld50 <= 50:
        return 2
    if ld50 <= 300:
        return 3
    if ld50 <= 2000:
        return 4
    if ld50 <= 5000:
        return 5
    return 6


def _mock_confidence(tool: str, endpoint: str, seed: int) -> float:
    tool_key = str(tool or "").lower()
    if "admetlab" in tool_key:
        base = 0.35
    elif "deeptoxlab" in tool_key:
        base = 0.5
    elif "toxcsm" in tool_key:
        base = 0.45
    elif "protox" in tool_key:
        base = 0.3
    else:
        base = 0.35
    jitter = (((seed % 11) - 5) / 100.0)
    return round(max(0.05, min(base + jitter, 0.9)), 3)


def _deeptoxlab_settings(config: dict[str, Any] | None = None) -> dict[str, Any]:
    config_dict = config if isinstance(config, dict) else {}
    deeptox_cfg = (
        config_dict.get("deeptoxlab")
        if isinstance(config_dict.get("deeptoxlab"), dict)
        else {}
    )

    ci_default_disabled = _env_flag("CI", False)
    enabled = deeptox_cfg.get("enabled")
    if enabled is None:
        enabled = _env_flag("DEEPTOXLAB_ENABLED", not ci_default_disabled)

    allow_network = deeptox_cfg.get("allow_network")
    if allow_network is None:
        allow_network = _env_flag("DEEPTOXLAB_ALLOW_NETWORK", True)

    base_url = str(
        deeptox_cfg.get("base_url")
        or os.getenv("DEEPTOXLAB_BASE_URL")
        or DEEPTOXLAB_DEFAULT_BASE_URL
    ).strip()

    return {
        "enabled": bool(enabled),
        "allow_network": bool(allow_network),
        "base_url": base_url if base_url.endswith("/") else f"{base_url}/",
        "timeout_s": float(
            deeptox_cfg.get("timeout_s")
            or _env_float("DEEPTOXLAB_TIMEOUT_S", DEEPTOXLAB_DEFAULT_TIMEOUT_S)
        ),
        "max_retries": int(
            deeptox_cfg.get("max_retries")
            or _env_int("DEEPTOXLAB_MAX_RETRIES", DEEPTOXLAB_DEFAULT_MAX_RETRIES)
        ),
    }


def _deeptoxlab_extract_payload(api_json: Any) -> dict[str, Any]:
    if not isinstance(api_json, dict):
        return {}
    data = api_json.get("data")
    if isinstance(data, dict):
        nested = data.get("data")
        if isinstance(nested, dict):
            return nested
        return data
    return {}


def _deeptoxlab_is_inverse_endpoint(endpoint: str) -> bool:
    normalized = _normalize_endpoint_name(endpoint)
    return normalized in {"biodegradability", "fda_approved"}


def _deeptoxlab_label_from_value(endpoint: str, value: float | None) -> str:
    if value is None:
        return "unknown"
    is_toxic = value <= 0.5 if _deeptoxlab_is_inverse_endpoint(endpoint) else value > 0.5
    return "high" if is_toxic else "low"


def _deeptoxlab_confidence_from_uncertainty(uncertainty: Any) -> float | None:
    text = str(uncertainty or "").strip().lower()
    if text.startswith("high"):
        return 0.85
    if text.startswith("low"):
        return 0.45
    return None


def _deeptoxlab_endpoint_descriptor(raw_endpoint: str) -> dict[str, Any]:
    text = str(raw_endpoint or "").strip()
    normalized = _normalize_endpoint_name(text)
    upper = text.upper()
    aliases: list[str] = []

    special_map = {
        "DILI": {"endpoint": "dili", "aliases": ("hepatotoxicity",)},
        "HERG_I": {"endpoint": "herg_i", "aliases": ("herg",)},
        "HERG_II": {"endpoint": "herg_ii", "aliases": ("herg",)},
        "HERG_III": {"endpoint": "herg_iii", "aliases": ("herg",)},
    }
    mapped = special_map.get(upper)
    if mapped is not None:
        return dict(mapped)

    if normalized in {"dili", "hepatotoxicity"}:
        aliases.append("hepatotoxicity")
    if upper.startswith("HERG") or normalized.startswith("herg"):
        aliases.append("herg")
    if re.match(r"^TA\d+", upper):
        aliases.append("ames")

    return {
        "endpoint": normalized,
        "aliases": tuple(dict.fromkeys(aliases)),
    }


def _deeptoxlab_select_alias_payload(alias: str, items: list[dict[str, Any]]) -> dict[str, Any]:
    risk_rank = {"high": 3, "medium": 2, "moderate": 2, "low": 1, "unknown": 0}
    best_item = max(
        items,
        key=lambda item: (
            risk_rank.get(str(item.get("label", "unknown")).lower(), 0),
            item.get("confidence") if item.get("confidence") is not None else -1.0,
            item.get("value") if item.get("value") is not None else -1.0,
        ),
    )
    raw_endpoints = sorted(
        {str(item.get("raw_endpoint", "")) for item in items if item.get("raw_endpoint")}
    )
    return {
        "label": best_item.get("label"),
        "value": best_item.get("value"),
        "unit": best_item.get("unit"),
        "confidence": best_item.get("confidence"),
        "confidence_score": best_item.get("confidence"),
        "note": (
            f"Derived {alias} alias from DeepToxLab endpoints: "
            + ", ".join(raw_endpoints)
        ),
        "uncertainty": best_item.get("uncertainty"),
        "group": "alias",
        "raw_endpoint": best_item.get("raw_endpoint"),
        "composite_raw_endpoints": raw_endpoints,
        "alias_reduction": "max_risk",
    }


def normalize_deeptoxlab_response(
    api_json: dict[str, Any],
    *,
    requested_endpoints: list[str] | None = None,
) -> tuple[dict[str, dict[str, Any]], list[dict[str, Any]], dict[str, int]]:
    endpoint_predictions: dict[str, dict[str, Any]] = {}
    normalized_items: list[dict[str, Any]] = []
    alias_candidates: dict[str, list[dict[str, Any]]] = {}
    requested_set = {
        _normalize_endpoint_name(item) for item in (requested_endpoints or []) if str(item).strip()
    }
    group_counts: dict[str, int] = {}

    payload = _deeptoxlab_extract_payload(api_json)
    for group, items in payload.items():
        if not isinstance(items, list):
            continue
        valid_count = 0
        for item in items:
            if not isinstance(item, dict):
                continue
            raw_endpoint = str(item.get("endpoint") or "").strip()
            if not raw_endpoint:
                continue
            descriptor = _deeptoxlab_endpoint_descriptor(raw_endpoint)
            endpoint_name = str(descriptor.get("endpoint") or "").strip()
            if not endpoint_name:
                continue
            value = _parse_float(item.get("value"))
            uncertainty = str(item.get("uncertainty") or "").strip()
            confidence = _deeptoxlab_confidence_from_uncertainty(uncertainty)
            label = _deeptoxlab_label_from_value(raw_endpoint, value)
            normalized_item = {
                "endpoint": endpoint_name,
                "raw_endpoint": raw_endpoint,
                "group": str(group),
                "value": value,
                "unit": "probability",
                "label": label,
                "uncertainty": uncertainty,
                "confidence": confidence,
            }
            normalized_items.append(normalized_item)
            endpoint_predictions[endpoint_name] = {
                "label": label,
                "value": value,
                "unit": "probability",
                "confidence": confidence,
                "confidence_score": confidence,
                "note": f"DeepToxLab {group} result for {raw_endpoint}",
                "uncertainty": uncertainty,
                "group": str(group),
                "raw_endpoint": raw_endpoint,
            }
            for alias in descriptor.get("aliases", ()):
                alias_candidates.setdefault(str(alias), []).append(normalized_item)
            valid_count += 1
        if valid_count:
            group_counts[str(group)] = valid_count

    for alias, items in alias_candidates.items():
        if alias in requested_set or alias in {"hepatotoxicity", "herg", "ames", "carcinogenicity", "respiratory_toxicity"}:
            endpoint_predictions.setdefault(
                alias,
                _deeptoxlab_select_alias_payload(alias, items),
            )

    return endpoint_predictions, normalized_items, group_counts


def _deeptoxlab_predict_via_api(smiles: str, settings: dict[str, Any]) -> dict[str, Any]:
    import requests as _requests

    session = _requests.Session()
    session.headers.update(
        {
            "User-Agent": "Mozilla/5.0",
            "Content-Type": "application/json",
            "Accept": "application/json",
        }
    )

    url = urljoin(settings["base_url"], DEEPTOXLAB_API_SINGLE_PATH)
    timeout_s = float(settings.get("timeout_s") or DEEPTOXLAB_DEFAULT_TIMEOUT_S)
    max_retries = max(1, int(settings.get("max_retries") or DEEPTOXLAB_DEFAULT_MAX_RETRIES))
    last_exc: Exception | None = None

    for attempt in range(max_retries):
        try:
            resp = session.post(url, json={"SMILES": smiles}, timeout=timeout_s)
            if resp.status_code in DEEPTOXLAB_RETRYABLE_HTTP_CODES:
                raise _requests.HTTPError(
                    f"retryable_http_status:{resp.status_code}",
                    response=resp,
                )
            resp.raise_for_status()
            payload = resp.json()
            if not isinstance(payload, dict):
                raise RuntimeError("DeepToxLab returned a non-dict JSON payload.")
            code = payload.get("code")
            if code not in {None, 200, "200"}:
                raise RuntimeError(
                    f"DeepToxLab API error: {payload.get('msg') or payload.get('message') or code}"
                )
            return payload
        except Exception as exc:
            last_exc = exc
            if attempt >= max_retries - 1:
                break
            time.sleep(min(2.0 ** attempt, 8.0) + random.random())

    raise RuntimeError(str(last_exc) if last_exc else "DeepToxLab API request failed.")


def call_deeptoxlab_api(
    smiles: str,
    endpoints: list[str] | None = None,
    context: dict[str, Any] | None = None,
) -> dict[str, Any]:
    normalized_smiles = _normalize_smiles(smiles)
    requested_endpoints = _normalize_requested_endpoints(endpoints, DEEPTOXLAB_TOOL_NAME)
    context_dict = context if isinstance(context, dict) else {}
    settings = _deeptoxlab_settings(context_dict.get("config"))

    if not normalized_smiles:
        return _ensure_tool_result_shape({
            "tool": DEEPTOXLAB_TOOL_NAME,
            "input_smiles": normalized_smiles,
            "canonical_smiles": None,
            "status": "unavailable",
            "endpoint_predictions": {},
            "warnings": ["DeepToxLab skipped: SMILES is empty."],
            "raw": {"route": None, "error_type": "empty_smiles"},
        })

    if not settings.get("enabled"):
        return _ensure_tool_result_shape({
            "tool": DEEPTOXLAB_TOOL_NAME,
            "input_smiles": normalized_smiles,
            "canonical_smiles": None,
            "status": "unavailable",
            "endpoint_predictions": {},
            "warnings": ["DeepToxLab disabled by configuration."],
            "raw": {"route": None, "disabled": True},
        })

    if not settings.get("allow_network"):
        return _ensure_tool_result_shape({
            "tool": DEEPTOXLAB_TOOL_NAME,
            "input_smiles": normalized_smiles,
            "canonical_smiles": None,
            "status": "unavailable",
            "endpoint_predictions": {},
            "warnings": ["DeepToxLab network access disabled by configuration."],
            "raw": {"route": None, "network_disabled": True},
        })

    canonical = _canonicalize_smiles(normalized_smiles)
    if not canonical.get("ok"):
        return _ensure_tool_result_shape({
            "tool": DEEPTOXLAB_TOOL_NAME,
            "input_smiles": normalized_smiles,
            "canonical_smiles": None,
            "status": "unavailable",
            "endpoint_predictions": {},
            "warnings": [str(canonical.get("error") or "DeepToxLab SMILES canonicalization failed.")],
            "raw": {"route": None, "error_type": "invalid_smiles"},
        })

    canonical_smiles = str(canonical.get("smiles") or normalized_smiles)
    warnings = list(canonical.get("warnings", []))

    try:
        api_json = _deeptoxlab_predict_via_api(canonical_smiles, settings)
        endpoint_predictions, normalized_items, group_counts = normalize_deeptoxlab_response(
            api_json,
            requested_endpoints=requested_endpoints,
        )
        raw_data = api_json.get("data", {}) if isinstance(api_json.get("data"), dict) else {}
        payload_data = _deeptoxlab_extract_payload(api_json)
        merged_endpoint_predictions, tool_specific_predictions = _merge_tool_specific_predictions(
            DEEPTOXLAB_TOOL_NAME,
            endpoint_predictions,
        )
        return _ensure_tool_result_shape({
            "tool": DEEPTOXLAB_TOOL_NAME,
            "input_smiles": canonical_smiles,
            "canonical_smiles": canonical_smiles,
            "status": "live",
            "endpoint_predictions": merged_endpoint_predictions,
            "tool_specific_predictions": tool_specific_predictions,
            "warnings": warnings,
            "parsed": {
                "groups": payload_data,
                "normalized_items": normalized_items,
            },
            "structural_alerts": _extract_structural_alerts(payload_data),
            "visualization_payloads": _extract_visualization_payloads(raw_data),
            "raw": {
                "route": "api",
                "code": api_json.get("code"),
                "message": api_json.get("msg"),
                "mol_hash": raw_data.get("molHash"),
                "std_smiles": raw_data.get("stdSmiles"),
                "timestamp": raw_data.get("timestamp"),
                "group_counts": group_counts,
            },
        })
    except Exception as exc:
        return _ensure_tool_result_shape({
            "tool": DEEPTOXLAB_TOOL_NAME,
            "input_smiles": canonical_smiles,
            "canonical_smiles": canonical_smiles,
            "status": "unavailable",
            "endpoint_predictions": {},
            "warnings": warnings + [f"DeepToxLab API failed: {exc}"],
            "raw": {"route": "api", "error": str(exc)},
        })


def _admetlab_settings(config: dict[str, Any] | None = None) -> dict[str, Any]:
    config_dict = config if isinstance(config, dict) else {}
    admet_cfg = config_dict.get("admetlab") if isinstance(config_dict.get("admetlab"), dict) else {}

    ci_default_disabled = _env_flag("CI", False)
    enabled = admet_cfg.get("enabled")
    if enabled is None:
        enabled = _env_flag("ADMETLAB_ENABLED", not ci_default_disabled)

    allow_network = admet_cfg.get("allow_network")
    if allow_network is None:
        allow_network = _env_flag("ADMETLAB_ALLOW_NETWORK", True)

    base_url = str(
        admet_cfg.get("base_url")
        or os.getenv("ADMETLAB_BASE_URL")
        or ADMETLAB_DEFAULT_BASE_URL
    ).strip()
    verify_ssl = admet_cfg.get("verify_ssl")
    if verify_ssl is None:
        verify_ssl = _env_flag("ADMETLAB_VERIFY_SSL", True)

    return {
        "enabled": bool(enabled),
        "allow_network": bool(allow_network),
        "base_url": base_url if base_url.endswith("/") else f"{base_url}/",
        "timeout_s": float(admet_cfg.get("timeout_s") or _env_float("ADMETLAB_TIMEOUT_S", ADMETLAB_DEFAULT_TIMEOUT_S)),
        "max_retries": int(admet_cfg.get("max_retries") or _env_int("ADMETLAB_MAX_RETRIES", ADMETLAB_DEFAULT_MAX_RETRIES)),
        "prefer_html": bool(admet_cfg.get("prefer_html") or _env_flag("ADMETLAB_PREFER_HTML", False)),
        "verify_ssl": bool(verify_ssl),
        "circuit_breaker_threshold": int(admet_cfg.get("circuit_breaker_threshold") or ADMETLAB_CIRCUIT_BREAKER_THRESHOLD),
        "circuit_breaker_window_s": float(admet_cfg.get("circuit_breaker_window_s") or ADMETLAB_CIRCUIT_BREAKER_WINDOW_S),
        "circuit_breaker_cooldown_s": float(admet_cfg.get("circuit_breaker_cooldown_s") or ADMETLAB_CIRCUIT_BREAKER_COOLDOWN_S),
    }


def _admetlab_verify_ssl(settings: dict[str, Any] | None = None) -> bool:
    return bool((settings or {}).get("verify_ssl", True))


def _admetlab_ssl_warnings(settings: dict[str, Any] | None = None) -> list[str]:
    if _admetlab_verify_ssl(settings):
        return []
    return ["ADMETlab TLS certificate verification disabled by explicit configuration."]

def _admetlab_api_circuit_open(settings: dict[str, Any]) -> bool:
    threshold = int(settings.get("circuit_breaker_threshold") or ADMETLAB_CIRCUIT_BREAKER_THRESHOLD)
    window_s = float(settings.get("circuit_breaker_window_s") or ADMETLAB_CIRCUIT_BREAKER_WINDOW_S)
    cooldown_s = float(settings.get("circuit_breaker_cooldown_s") or ADMETLAB_CIRCUIT_BREAKER_COOLDOWN_S)
    now = time.monotonic()
    with _ADMETLAB_API_CIRCUIT_LOCK:
        global _ADMETLAB_API_CIRCUIT_OPEN_UNTIL
        if now < float(_ADMETLAB_API_CIRCUIT_OPEN_UNTIL or 0.0):
            return True
        if threshold <= 0:
            return False
        cutoff = now - max(0.0, window_s)
        _ADMETLAB_API_FAILURES[:] = [item for item in _ADMETLAB_API_FAILURES if item >= cutoff]
        if len(_ADMETLAB_API_FAILURES) >= threshold:
            _ADMETLAB_API_CIRCUIT_OPEN_UNTIL = now + max(0.0, cooldown_s)
            return True
    return False

def _admetlab_record_api_failure(settings: dict[str, Any], status_code: int | None = None) -> None:
    cooldown_s = float(settings.get("circuit_breaker_cooldown_s") or ADMETLAB_CIRCUIT_BREAKER_COOLDOWN_S)
    now = time.monotonic()
    with _ADMETLAB_API_CIRCUIT_LOCK:
        global _ADMETLAB_API_CIRCUIT_OPEN_UNTIL
        _ADMETLAB_API_FAILURES.append(now)
        if status_code == 500:
            _ADMETLAB_API_CIRCUIT_OPEN_UNTIL = now + max(0.0, cooldown_s)


def _normalize_admetlab_field_name(name: str) -> str:
    return re.sub(r"[\s_\-]+", " ", str(name or "").strip().lower())


def _admetlab_output_headers(settings: dict[str, Any]) -> list[str]:
    global _ADMETLAB_OUTPUT_HEADERS

    if _ADMETLAB_OUTPUT_HEADERS is not None:
        return list(_ADMETLAB_OUTPUT_HEADERS)

    with _ADMETLAB_OUTPUT_HEADERS_LOCK:
        if _ADMETLAB_OUTPUT_HEADERS is not None:
            return list(_ADMETLAB_OUTPUT_HEADERS)

        headers: list[str] = []
        if settings.get("allow_network"):
            try:
                import csv as _csv
                import requests as _requests

                output_csv_url = urljoin(settings.get("base_url") or ADMETLAB_DEFAULT_BASE_URL, "static/apis/files/output.csv")
                resp = _requests.get(
                    output_csv_url,
                    timeout=float(settings.get("timeout_s") or ADMETLAB_DEFAULT_TIMEOUT_S),
                    verify=_admetlab_verify_ssl(settings),
                )
                resp.raise_for_status()
                line = (resp.text or "").splitlines()[0] if resp.text else ""
                reader = _csv.reader([line])
                headers = [item.strip() for item in next(reader, []) if str(item).strip()]
            except Exception:
                headers = []

        _ADMETLAB_OUTPUT_HEADERS = headers
        return list(headers)


def _admetlab_extract_payload(api_json: Any) -> dict[str, Any]:
    if isinstance(api_json, dict):
        for key in ("data", "result", "prediction", "predictions"):
            candidate = api_json.get(key)
            if isinstance(candidate, dict):
                return candidate
        return api_json
    return {}


def _admetlab_flatten_payload(payload: dict[str, Any]) -> dict[str, Any]:
    """Flatten ADMETlab 3.0 sectioned payloads into {field_name: scalar_value}.

    The JSON API returns {'data': {'toxicity': [{'name': 'hERG', 'value': ...,
    'decision': ...}, ...], ...}} while the alignment step expects a flat
    {field: value} mapping keyed by the output.csv header names.
    """
    data = payload.get("data") if isinstance(payload.get("data"), dict) else None
    if data is None:
        return payload

    flat: dict[str, Any] = {}
    for key, value in payload.items():
        if key == "data" or not isinstance(value, (str, int, float, bool)):
            continue
        flat[key] = value
    for section in data.values():
        entries = section if isinstance(section, list) else (
            section.get("entries") if isinstance(section, dict) and isinstance(section.get("entries"), list) else None
        )
        for entry in entries or []:
            if isinstance(entry, dict) and isinstance(entry.get("name"), str):
                name = entry["name"]
                if "value" in entry and isinstance(entry.get("value"), (int, float)):
                    flat[name] = entry["value"]
                elif entry.get("decision") not in (None, ""):
                    flat[name] = entry["decision"]
    return flat


def _admetlab_align_fields(payload: dict[str, Any], headers: list[str]) -> tuple[dict[str, Any], dict[str, str]]:
    if not headers:
        return dict(payload), {}

    payload = _admetlab_flatten_payload(payload)
    normalized_map: dict[str, str] = {}
    for key in payload:
        normalized_map.setdefault(_normalize_admetlab_field_name(key), key)

    aligned: dict[str, Any] = {}
    key_map: dict[str, str] = {}
    for header in headers:
        norm = _normalize_admetlab_field_name(header)
        raw_key = normalized_map.get(norm)
        aligned[header] = payload.get(raw_key) if raw_key else None
        if raw_key:
            key_map[header] = raw_key
    return aligned, key_map


def _admetlab_pick_value(payload: dict[str, Any], candidates: list[str]) -> tuple[str | None, Any]:
    if not candidates:
        return None, None

    normalized_payload = {_normalize_admetlab_field_name(k): k for k in payload.keys()}
    for name in candidates:
        raw_key = normalized_payload.get(_normalize_admetlab_field_name(name))
        if raw_key is not None and raw_key in payload:
            return raw_key, payload.get(raw_key)
    return None, None


def _admetlab_label_from_value(value: float | None) -> str:
    if value is None:
        return "unknown"
    if value >= 0.7:
        return "high"
    if value >= 0.4:
        return "medium"
    return "low"


def _admetlab_predict_via_api(smiles: str, settings: dict[str, Any]) -> dict[str, Any]:
    import requests as _requests

    session = _requests.Session()
    timeout_s = float(settings.get("timeout_s") or ADMETLAB_DEFAULT_TIMEOUT_S)
    max_retries = int(settings.get("max_retries") or ADMETLAB_DEFAULT_MAX_RETRIES)

    def _post_json(path: str, payload: dict[str, Any]) -> dict[str, Any]:
        url = urljoin(settings["base_url"], path)
        last_exc: Exception | None = None
        for attempt in range(max_retries):
            try:
                resp = session.post(
                    url,
                    json=payload,
                    timeout=timeout_s,
                    verify=_admetlab_verify_ssl(settings),
                )
                status_code = int(resp.status_code or 0)
                if status_code == 500:
                    raise RuntimeError("http_error:500")
                if status_code >= 400:
                    resp.raise_for_status()
                data = resp.json()
                if isinstance(data, dict):
                    return data
                return {"data": data}
            except Exception as exc:
                if str(exc) == "http_error:500":
                    raise
                last_exc = exc
                backoff_s = min(2.0 ** attempt, 8.0) + random.random()
                time.sleep(backoff_s)
        raise RuntimeError(str(last_exc) if last_exc else "ADMETlab API request failed.")

    washed_smiles = smiles
    wash_json = {}
    try:
        wash_json = _post_json(ADMETLAB_API_WASHMOL_PATH, {"SMILES": smiles})
        wash_payload = _admetlab_extract_payload(wash_json)
        for key in ("WashSMILES", "washed_smiles", "washedSmiles", "smiles", "SMILES"):
            candidate = wash_payload.get(key)
            if isinstance(candidate, str) and candidate.strip():
                washed_smiles = candidate.strip()
                break
    except Exception:
        washed_smiles = smiles

    admet_json = _post_json(ADMETLAB_API_SINGLE_ADMET_PATH, {"SMILES": washed_smiles, "feature": False})
    if isinstance(admet_json, dict):
        status_flag = str(admet_json.get("status") or "").strip().lower()
        if status_flag and status_flag not in {"ok", "success", "succeed"}:
            message = str(admet_json.get("msg") or admet_json.get("message") or "ADMETlab returned error status.")
            raise RuntimeError(f"ADMETlab API error: {message}")
    payload = _admetlab_extract_payload(admet_json)
    headers = _admetlab_output_headers(settings)
    aligned_fields, key_map = _admetlab_align_fields(payload, headers)

    return {
        "washed_smiles": washed_smiles,
        "wash_json": wash_json,
        "admet_json": admet_json,
        "payload": payload,
        "headers": headers,
        "aligned_fields": aligned_fields,
        "key_map": key_map,
    }


def _fetch_admetlab_html(smiles: str, settings: dict[str, Any] | None = None) -> dict:
    import requests as _requests
    import re as _re

    settings_dict = settings if isinstance(settings, dict) else {}
    base_url = settings_dict.get("base_url") or ADMETLAB_DEFAULT_BASE_URL
    evaluation_url = urljoin(base_url, "server/evaluation")
    evaluation_cal_url = urljoin(base_url, "server/evaluationCal")
    verify_ssl = _admetlab_verify_ssl(settings_dict)
    timeout_s = float(settings_dict.get("timeout_s") or ADMETLAB_DEFAULT_TIMEOUT_S)

    session = _requests.Session()
    session.headers.update({
        "User-Agent": "Mozilla/5.0",
        "Referer": evaluation_url,
    })
    try:
        r_text = session.get(evaluation_url, timeout=timeout_s, verify=verify_ssl)
        r_text.raise_for_status()
        r_text = r_text.text
    except _requests.RequestException as exc:
        return {"status": "error", "error": f"CSRF page request failed: {exc}"}
    m = _re.search(r'csrfmiddlewaretoken.*?value="([^"]+)"', r_text)
    token = m.group(1) if m else ""
    try:
        r2 = session.post(
            evaluation_cal_url,
            data={"csrfmiddlewaretoken": token, "smiles": smiles, "method": "1"},
            headers={"Referer": evaluation_url},
            timeout=timeout_s,
            verify=verify_ssl,
        )
        r2.raise_for_status()
    except _requests.RequestException as exc:
        return {"status": "error", "error": f"Prediction request failed: {exc}"}
    return {"status": "ok", "html": r2.text}


class _AdmetlabTableParser(HTMLParser):
    def __init__(self):
        super().__init__()
        self._in_tr = False
        self._in_td = False
        self._cells: list[dict[str, Any]] = []
        self._rows: list[list[dict[str, Any]]] = []
        self._current_text: list[str] = []
        self._current_classes: set[str] = set()

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]):
        if tag == "tr":
            self._in_tr = True
            self._cells = []
            return
        if tag == "td" and self._in_tr:
            self._in_td = True
            self._current_text = []
            self._current_classes = set()
        if not self._in_td:
            return
        for key, value in attrs:
            if key == "class" and value:
                for cls in value.split():
                    self._current_classes.add(cls.strip())

    def handle_endtag(self, tag: str):
        if tag == "td" and self._in_td:
            text = " ".join("".join(self._current_text).split()).strip()
            self._cells.append({"text": text, "classes": sorted(self._current_classes)})
            self._in_td = False
            self._current_text = []
            self._current_classes = set()
            return
        if tag == "tr" and self._in_tr:
            if self._cells:
                self._rows.append(self._cells)
            self._cells = []
            self._in_tr = False

    def handle_data(self, data: str):
        if self._in_td and data:
            self._current_text.append(data)

    @property
    def rows(self) -> list[list[dict[str, Any]]]:
        return self._rows


def _parse_admetlab_table(html: str) -> dict[str, dict[str, Any]]:
    parser = _AdmetlabTableParser()
    parser.feed(html or "")
    results: dict[str, dict[str, Any]] = {}

    for cells in parser.rows:
        if len(cells) < 3:
            continue
        label_raw = str(cells[0].get("text") or "").strip()
        value_str = str(cells[1].get("text") or "").strip()
        classes = " ".join(cells[2].get("classes") or [])

        if not label_raw:
            continue

        risk_label = "unknown"
        if "text-success" in classes:
            risk_label = "low"
        elif "text-warning" in classes:
            risk_label = "medium"
        elif "text-danger" in classes:
            risk_label = "high"

        try:
            value = float(value_str)
        except (ValueError, TypeError):
            value = None

        results[label_raw.lower()] = {
            "label": risk_label,
            "value": value,
            "unit": "probability",
        }

    return results


def _admetlab_name_map() -> dict[str, list[str]]:
    return {
        "hepatotoxicity": ["DILI", "human hepatotoxicity", "hepatotoxicity"],
        "herg": ["hERG", "hERG-10um", "herg blockers", "herg blockers (10um)", "herg"],
        "ames": ["Ames", "ames toxicity", "ames"],
        "carcinogenicity": ["carcinogenicity", "carcinogenesis", "carcinogen"],
        "respiratory_toxicity": ["respiratory toxicity", "respiratory disease", "respiratory"],
    }

def call_admetlab_api(smiles, endpoints, context: dict[str, Any] | None = None):
    """
    Calls ADMETlab 3.0 with JSON API preferred and HTML fallback.
    """
    normalized_smiles = _normalize_smiles(smiles)
    name_map = _admetlab_name_map()
    requested_endpoints = _normalize_requested_endpoints(endpoints, ADMETLAB_TOOL_NAME)
    context_dict = context if isinstance(context, dict) else {}
    settings = _admetlab_settings(context_dict.get("config"))
    run_id = context_dict.get("run_id")

    endpoint_predictions: dict[str, Any] = {}
    warnings: list[str] = _admetlab_ssl_warnings(settings)
    raw: dict[str, Any] = {"route": None, "run_id": run_id}

    if not normalized_smiles:
        for ep in requested_endpoints:
            endpoint_predictions[str(ep)] = {
                "label": "unknown",
                "value": None,
                "unit": "probability",
                "note": "SMILES is empty.",
            }
        return _ensure_tool_result_shape({
            "tool": ADMETLAB_TOOL_NAME,
            "input_smiles": normalized_smiles,
            "canonical_smiles": None,
            "status": "unavailable",
            "endpoint_predictions": endpoint_predictions,
            "warnings": ["ADMETlab skipped: SMILES is empty."],
            "raw": raw,
        })

    if not settings.get("enabled"):
        for ep in requested_endpoints:
            endpoint_predictions[str(ep)] = {
                "label": "unknown",
                "value": None,
                "unit": "probability",
                "note": "ADMETlab is disabled.",
            }
        return _ensure_tool_result_shape({
            "tool": ADMETLAB_TOOL_NAME,
            "input_smiles": normalized_smiles,
            "canonical_smiles": None,
            "status": "unavailable",
            "endpoint_predictions": endpoint_predictions,
            "warnings": ["ADMETlab skipped: disabled by configuration."],
            "raw": raw,
        })

    api_error: str | None = None
    api_result: dict[str, Any] | None = None

    if settings.get("allow_network") and not settings.get("prefer_html") and not _admetlab_api_circuit_open(settings):
        try:
            api_result = _admetlab_predict_via_api(normalized_smiles, settings)
        except Exception as exc:
            api_error = str(exc)

    if api_result is not None:
        aligned_fields = api_result.get("aligned_fields") if isinstance(api_result.get("aligned_fields"), dict) else None
        payload = aligned_fields if isinstance(aligned_fields, dict) and aligned_fields else (api_result.get("payload", {}) if isinstance(api_result, dict) else {})
        raw = {
            "route": "api",
            "run_id": run_id,
            "washed_smiles": api_result.get("washed_smiles"),
            "ssl_verification": _admetlab_verify_ssl(settings),
            "headers": api_result.get("headers") if isinstance(api_result.get("headers"), list) else [],
            "fields": api_result.get("aligned_fields") if isinstance(api_result.get("aligned_fields"), dict) else {},
            "key_map": api_result.get("key_map") if isinstance(api_result.get("key_map"), dict) else {},
            "payload_keys": sorted(payload.keys())[:200],
        }

        for ep in requested_endpoints:
            candidates = name_map.get(ep, [ep])
            matched_key, matched_val = _admetlab_pick_value(payload, candidates)
            note_bits = []
            if matched_key:
                note_bits.append(f"matched_field={matched_key}")
            if isinstance(matched_val, dict):
                value = matched_val.get("value")
                label = matched_val.get("label") or _admetlab_label_from_value(value if isinstance(value, (int, float)) else None)
                endpoint_predictions[str(ep)] = {
                    "label": str(label or "unknown").lower(),
                    "value": value,
                    "unit": matched_val.get("unit") or "probability",
                    "note": "; ".join(note_bits) if note_bits else "ADMETlab API result.",
                }
                continue

            try:
                value = float(matched_val) if matched_val is not None else None
            except (TypeError, ValueError):
                value = None

            endpoint_predictions[str(ep)] = {
                "label": _admetlab_label_from_value(value),
                "value": value,
                "unit": "probability",
                "note": "; ".join(note_bits) if note_bits else ("ADMETlab API result." if matched_val is not None else "Endpoint not found in ADMETlab response."),
            }

        _, tool_specific_predictions = _merge_tool_specific_predictions(
            ADMETLAB_TOOL_NAME,
            raw.get("fields", {}),
            existing_endpoint_predictions={},
        )
        merged_endpoint_predictions, mapped_predictions = _merge_tool_specific_predictions(
            ADMETLAB_TOOL_NAME,
            endpoint_predictions,
        )
        for key, value in mapped_predictions.items():
            tool_specific_predictions.setdefault(key, value)
        return _ensure_tool_result_shape({
            "tool": ADMETLAB_TOOL_NAME,
            "input_smiles": normalized_smiles,
            "canonical_smiles": None,
            "status": "live",
            "endpoint_predictions": merged_endpoint_predictions,
            "tool_specific_predictions": tool_specific_predictions,
            "warnings": warnings,
            "parsed": {
                "fields": raw.get("fields", {}),
                "headers": raw.get("headers", []),
                "key_map": raw.get("key_map", {}),
            },
            "raw": raw,
        })

    if api_error:
        warnings.append(f"ADMETlab API failed: {api_error}")
        status_code = None
        match = re.search(r"(?:http_error:)?(5\d\d|4\d\d)", api_error)
        if match:
            try:
                status_code = int(match.group(1))
            except ValueError:
                status_code = None
        _admetlab_record_api_failure(settings, status_code)
    elif settings.get("prefer_html"):
        warnings.append("ADMETlab API skipped: prefer_html enabled.")
    elif _admetlab_api_circuit_open(settings):
        warnings.append("ADMETlab API skipped: circuit breaker open.")

    fetch_result = _fetch_admetlab_html(normalized_smiles, settings) if settings.get("allow_network") else {"status": "error", "error": "network disabled"}
    if fetch_result.get("status") == "ok":
        html = fetch_result.get("html") or ""
        table = _parse_admetlab_table(html)
        raw = {
            "route": "html",
            "html_len": len(html),
            "run_id": run_id,
            "ssl_verification": _admetlab_verify_ssl(settings),
        }
        if not table:
            error_message = "ADMETlab HTML returned no parseable results."
            warnings.append(f"ADMETlab HTML fallback failed: {error_message}")
            raw["error"] = error_message
            for ep in requested_endpoints:
                endpoint_predictions[str(ep)] = {
                    "label": "unknown",
                    "value": None,
                    "unit": "probability",
                    "note": error_message,
                }
            return _ensure_tool_result_shape({
                "tool": ADMETLAB_TOOL_NAME,
                "input_smiles": normalized_smiles,
                "canonical_smiles": None,
                "status": "unavailable",
                "endpoint_predictions": endpoint_predictions,
                "warnings": warnings,
                "raw": raw,
            })

        for ep in requested_endpoints:
            ep_key = ep.lower()
            matched_value = None
            for admet_name in name_map.get(ep_key, [ep_key]):
                lookup = str(admet_name or "").strip().lower()
                if lookup and lookup in table:
                    matched_value = table[lookup]
                    break
            if matched_value and matched_value.get("value") is not None:
                endpoint_predictions[str(ep)] = {
                    "label": matched_value["label"],
                    "value": matched_value["value"],
                    "unit": matched_value["unit"],
                    "note": f"Real ADMETlab 3.0 result (matched: {matched_value})",
                }
            else:
                endpoint_predictions[str(ep)] = {
                    "label": "unknown",
                    "value": None,
                    "unit": "probability",
                    "note": "Endpoint not found in ADMETlab response.",
                }

        return _ensure_tool_result_shape({
            "tool": ADMETLAB_TOOL_NAME,
            "input_smiles": normalized_smiles,
            "canonical_smiles": None,
            "status": "live",
            "endpoint_predictions": endpoint_predictions,
            "warnings": warnings,
            "raw": raw,
        })

    error_message = str(fetch_result.get("error") or "ADMETlab unavailable.")
    warnings.append(f"ADMETlab HTML fallback failed: {error_message}")
    raw = {"route": None, "error": error_message}

    for ep in requested_endpoints:
        endpoint_predictions[str(ep)] = {
            "label": "unknown",
            "value": None,
            "unit": "probability",
            "note": f"ADMETlab unavailable: {error_message}",
        }

    return _ensure_tool_result_shape({
        "tool": ADMETLAB_TOOL_NAME,
        "input_smiles": normalized_smiles,
        "canonical_smiles": None,
        "status": "unavailable",
        "endpoint_predictions": endpoint_predictions,
        "warnings": warnings,
        "raw": raw,
    })

def call_protox_api(
    smiles: str,
    endpoints: list[str] | None = None,
    context: dict[str, Any] | None = None,
):
    """
    Calls ProTox-3.0 through the public API when available, with a web fallback.

    Parameters
    ----------
    smiles:
        Input molecule as SMILES.
    endpoints:
        Optional internal endpoint names requested by the caller.
    context:
        Optional dict; currently supports ``config`` and ``run_id``.
    """
    normalized_smiles = _normalize_smiles(smiles)
    requested_endpoints = _normalize_requested_endpoints(endpoints, PROTOX3_TOOL_NAME)
    context_dict = context if isinstance(context, dict) else {}
    settings = _protox3_settings(context_dict.get("config"))
    warnings: list[str] = []
    errors: list[str] = []

    if not normalized_smiles:
        errors.append("ProTox-3.0 skipped: SMILES is empty.")
        return _build_protox_result(
            input_smiles=normalized_smiles,
            status="unavailable",
            endpoint_predictions={},
            warnings=[],
            raw={"route": None},
            errors=errors,
        )

    canonical = _canonicalize_smiles(normalized_smiles)
    if not canonical.get("ok"):
        errors.append(str(canonical.get("error") or "SMILES canonicalization failed."))
        return _build_protox_result(
            input_smiles=normalized_smiles,
            status="unavailable",
            endpoint_predictions={},
            warnings=[],
            raw={"route": None},
            errors=errors,
        )

    canonical_smiles = str(canonical.get("smiles") or normalized_smiles)
    warnings.extend(canonical.get("warnings", []))

    if not settings["enabled"]:
        errors.append("ProTox-3.0 disabled by configuration.")
        return _build_protox_result(
            input_smiles=canonical_smiles,
            status="unavailable",
            endpoint_predictions={},
            warnings=warnings,
            raw={"route": None, "disabled": True},
            errors=errors,
        )

    if not settings["allow_network"]:
        if settings.get("allow_mock"):
            seed = int(hashlib.sha256(canonical_smiles.encode("utf-8")).hexdigest()[:8], 16)
            mock_ld50 = _mock_ld50_mg_per_kg(seed)
            mock_class = _mock_toxicity_class_from_ld50(mock_ld50)
            parsed = {
                "acute": {
                    "oral_ld50_mg_per_kg": {"value": mock_ld50, "unit": "mg/kg", "source": "mock"},
                    "toxicity_class": {"value": mock_class, "source": "mock"},
                }
            }
            endpoint_predictions = {
                "acute_oral_ld50_mg_per_kg": parsed["acute"]["oral_ld50_mg_per_kg"],
                "acute_toxicity_class": parsed["acute"]["toxicity_class"],
            }
            mock_warnings = list(warnings) + ["ProTox-3.0 network disabled; returning mock values (explicitly enabled)."]
            return _build_protox_result(
                input_smiles=canonical_smiles,
                status="mock",
                endpoint_predictions=endpoint_predictions,
                warnings=mock_warnings,
                raw={"route": "mock", "network_disabled": True},
                parsed=parsed,
                errors=errors,
            )

        errors.append("ProTox-3.0 network access disabled by configuration.")
        return _build_protox_result(
            input_smiles=canonical_smiles,
            status="unavailable",
            endpoint_predictions={},
            warnings=warnings,
            raw={"route": None, "network_disabled": True, "mock_disabled": True},
            errors=errors,
        )

    requested_shorthands = _requested_protox_shorthands(requested_endpoints)
    attempts = _protox_attempt_plan(requested_shorthands)
    quota_status: dict[str, Any] | None = None

    import requests as _requests

    session = _requests.Session()
    session.headers.update({"User-Agent": "Mozilla/5.0"})

    api_route = "api"
    cache_key = _protox3_cache_key(api_route, canonical_smiles, requested_shorthands)
    cached = _read_protox3_cache(settings, cache_key)
    if cached:
        cached_copy = dict(cached)
        cached_warnings = list(cached_copy.get("warnings", []))
        cached_warnings.append("Returned from local ProTox-3.0 cache.")
        cached_copy["warnings"] = list(warnings) + cached_warnings
        return _ensure_tool_result_shape(cached_copy)

    quota_status = _protox3_quota_status(settings)
    if not quota_status["allowed"]:
        errors.append(
            f"ProTox-3.0 daily quota exhausted ({quota_status['today_count']}/{quota_status['max_daily_queries']})."
        )
        return _build_protox_result(
            input_smiles=canonical_smiles,
            status="unavailable",
            endpoint_predictions={},
            warnings=warnings,
            raw={"route": None, "quota": quota_status},
            errors=errors,
        )

    api_models = ["acute_tox", "tox_targets", *list(requested_shorthands)]
    api_attempt_raw: dict[str, Any] = {"route": "api", "models": list(api_models), "quota": quota_status, "cache_key": cache_key}
    try:
        enqueue_result = _protox3_api_enqueue(session, settings, "smiles", canonical_smiles, api_models)
        api_attempt_raw["enqueue"] = enqueue_result
        if enqueue_result.get("ok") and enqueue_result.get("wait_s"):
            time.sleep(float(enqueue_result["wait_s"]))
        if enqueue_result.get("ok") and enqueue_result.get("task_id"):
            task_id = str(enqueue_result["task_id"])
            ready = _protox3_api_wait_until_ready(session, settings, task_id)
            api_attempt_raw["retrieve"] = ready
            if ready.get("ok"):
                fetched: dict[str, Any] = {}
                fetched["tox_class"] = _protox3_api_fetch_tsv(session, settings, f"{task_id}_tox_class.csv")
                fetched["result"] = _protox3_api_fetch_tsv(session, settings, f"{task_id}_result.csv")
                fetched["tox_targets"] = _protox3_api_fetch_tsv(session, settings, f"{task_id}_tox_targets.csv")
                api_attempt_raw["fetched"] = {
                    "tox_class": {k: fetched["tox_class"].get(k) for k in ("ok", "status_code", "url")},
                    "result": {k: fetched["result"].get(k) for k in ("ok", "status_code", "url")},
                    "tox_targets": {k: fetched["tox_targets"].get(k) for k in ("ok", "status_code", "url")},
                }
                api_attempt_raw["fetched_snippets"] = {}
                for key, fetch_entry in fetched.items():
                    raw_snippet, raw_truncated = _protox_truncate_snippet(
                        fetch_entry.get("raw") if isinstance(fetch_entry, dict) else ""
                    )
                    api_attempt_raw["fetched_snippets"][key] = {
                        "raw_snippet": raw_snippet,
                        "truncated": raw_truncated,
                    }
                parsed_bundle = _protox3_parse_api_payload(task_id, fetched)
                parsed = parsed_bundle.get("parsed", {})
                endpoint_predictions = parsed_bundle.get("endpoint_predictions", {})
                target_entries = parsed.get("targets", {}).get("entries", []) if isinstance(parsed, dict) else []
                if endpoint_predictions or parsed.get("acute") or target_entries:
                    result = _build_protox_result(
                        input_smiles=canonical_smiles,
                        status="live",
                        endpoint_predictions=endpoint_predictions if isinstance(endpoint_predictions, dict) else {},
                        warnings=list(warnings),
                        raw=api_attempt_raw,
                        parsed=parsed if isinstance(parsed, dict) else {},
                        errors=errors,
                    )
                    _increment_protox3_quota(settings)
                    _write_protox3_cache(settings, cache_key, result)
                    return result
            errors.append("ProTox-3.0 API attempt returned no parseable predictions.")
        else:
            errors.append("ProTox-3.0 API attempt failed to enqueue.")
    except Exception as exc:
        errors.append(f"ProTox-3.0 API attempt failed: {exc}")

    quota_status = quota_status

    for attempt in attempts:
        shorthands = tuple(attempt["shorthands"])
        cache_key = _protox3_cache_key("web", canonical_smiles, shorthands)
        cached = _read_protox3_cache(settings, cache_key)
        if cached:
            cached_copy = dict(cached)
            cached_warnings = list(cached_copy.get("warnings", []))
            cached_warnings.append("Returned from local ProTox-3.0 cache.")
            cached_copy["warnings"] = list(warnings) + cached_warnings
            return cached_copy

        try:
            attempt_result = _call_protox_web_route(session, settings, canonical_smiles, shorthands)
        except Exception as exc:
            errors.append(
                f"ProTox-3.0 web attempt ({attempt['degradation']}) failed: {exc}"
            )
            continue

        parsed = attempt_result.get("parsed", {})
        endpoint_predictions = parsed.get("endpoint_predictions", {}) if isinstance(parsed, dict) else {}
        parsed_warnings = parsed.get("warnings", []) if isinstance(parsed, dict) else []
        combined_warnings = list(warnings) + list(parsed_warnings)
        target_entries = (
            parsed.get("parsed", {}).get("targets", {}).get("entries", [])
            if isinstance(parsed, dict)
            else []
        )

        if not endpoint_predictions and not parsed.get("parsed", {}).get("acute") and not target_entries:
            errors.append(
                f"ProTox-3.0 web attempt ({attempt['degradation']}) returned no parseable predictions."
            )
            warnings.extend(list(parsed_warnings))
            continue

        raw = {
            "route": "web",
            "degradation": attempt["degradation"],
            "selected_shorthands": list(shorthands),
            "requested_shorthands": list(requested_shorthands),
            "response_size": attempt_result.get("response_size"),
            "html_snippet": attempt_result.get("html_snippet"),
            "html_snippet_truncated": attempt_result.get("html_snippet_truncated", False),
            "quota": quota_status or {},
            "cache_key": cache_key,
        }
        result = _build_protox_result(
            input_smiles=canonical_smiles,
            status="live",
            endpoint_predictions=endpoint_predictions,
            warnings=combined_warnings,
            raw=raw,
            parsed=parsed.get("parsed", {}) if isinstance(parsed, dict) else {},
            errors=errors,
        )
        _increment_protox3_quota(settings)
        _write_protox3_cache(settings, cache_key, result)
        return result

    if settings.get("allow_mock"):
        seed = int(hashlib.sha256(canonical_smiles.encode("utf-8")).hexdigest()[:8], 16)
        mock_ld50 = _mock_ld50_mg_per_kg(seed)
        mock_class = _mock_toxicity_class_from_ld50(mock_ld50)
        parsed = {
            "acute": {
                "oral_ld50_mg_per_kg": {"value": mock_ld50, "unit": "mg/kg", "source": "mock"},
                "toxicity_class": {"value": mock_class, "source": "mock"},
            }
        }
        endpoint_predictions = {
            "acute_oral_ld50_mg_per_kg": parsed["acute"]["oral_ld50_mg_per_kg"],
            "acute_toxicity_class": parsed["acute"]["toxicity_class"],
        }
        warnings = list(warnings) + ["ProTox-3.0 fallback to mock values (explicitly enabled)."]
        result = _build_protox_result(
            input_smiles=canonical_smiles,
            status="mock",
            endpoint_predictions=endpoint_predictions,
            warnings=warnings,
            raw={
                "route": "mock",
                "requested_shorthands": list(requested_shorthands),
                "quota": quota_status or {},
            },
            parsed=parsed,
            errors=errors or ["ProTox-3.0 unavailable after all configured fallbacks."],
        )
        _write_protox3_cache(settings, _protox3_cache_key("mock", canonical_smiles, requested_shorthands), result)
        return result

    errors.append("ProTox-3.0 unavailable after all configured fallbacks (mock disabled).")
    return _build_protox_result(
        input_smiles=canonical_smiles,
        status="unavailable",
        endpoint_predictions={},
        warnings=list(warnings),
        raw={
            "route": None,
            "requested_shorthands": list(requested_shorthands),
            "quota": quota_status or {},
            "mock_disabled": True,
        },
        errors=errors,
    )

TOXCSM_ENDPOINT_METADATA: dict[str, dict[str, Any]] = {
    "AMES Mutagenesis": {"endpoint": "ames", "aliases": ("ames",), "pred_type": "genomic"},
    "Carcinogenesis": {"endpoint": "carcinogenesis", "aliases": (), "pred_type": "genomic"},
    "Micronucleos": {"endpoint": "micronucleus", "aliases": (), "pred_type": "genomic"},
    "NR-AhR": {"endpoint": "nr_ahr", "aliases": (), "pred_type": "nuclear_response"},
    "NR-AR": {"endpoint": "nr_ar", "aliases": (), "pred_type": "nuclear_response"},
    "NR-AR-LBD": {"endpoint": "nr_ar_lbd", "aliases": (), "pred_type": "nuclear_response"},
    "NR-Aromatase": {"endpoint": "nr_aromatase", "aliases": (), "pred_type": "nuclear_response"},
    "NR-ER": {"endpoint": "nr_er", "aliases": (), "pred_type": "nuclear_response"},
    "NR-ER-LBD": {"endpoint": "nr_er_lbd", "aliases": (), "pred_type": "nuclear_response"},
    "NR-GR": {"endpoint": "nr_gr", "aliases": (), "pred_type": "nuclear_response"},
    "NR-PPAR-gamma": {"endpoint": "nr_ppar_gamma", "aliases": (), "pred_type": "nuclear_response"},
    "NR-TR": {"endpoint": "nr_tr", "aliases": (), "pred_type": "nuclear_response"},
    "SR-ARE": {"endpoint": "sr_are", "aliases": (), "pred_type": "stress_response"},
    "SR-ATAD5": {"endpoint": "sr_atad5", "aliases": (), "pred_type": "stress_response"},
    "SR-HSE": {"endpoint": "sr_hse", "aliases": (), "pred_type": "stress_response"},
    "SR-MMP": {"endpoint": "sr_mmp", "aliases": (), "pred_type": "stress_response"},
    "SR-p53": {"endpoint": "sr_p53", "aliases": (), "pred_type": "stress_response"},
    "Avian": {"endpoint": "avian", "aliases": (), "pred_type": "environmental"},
    "Biodegradation": {"endpoint": "biodegradation", "aliases": (), "pred_type": "environmental"},
    "Crustacean": {"endpoint": "crustacean", "aliases": (), "pred_type": "environmental"},
    "Fathead Minnow": {"endpoint": "fathead_minnow", "aliases": (), "pred_type": "environmental"},
    "Fathead Minnow (pLC50)": {"endpoint": "fathead_minnow_plc50", "aliases": (), "pred_type": "environmental"},
    "Honey Bee": {"endpoint": "honey_bee", "aliases": (), "pred_type": "environmental"},
    "Rat (Acute, LD50)": {"endpoint": "rat_acute_ld50", "aliases": (), "pred_type": "environmental"},
    "Rat (Chronic Oral, LOAEL)": {"endpoint": "rat_chronic_oral_loael", "aliases": (), "pred_type": "environmental"},
    "T. Pyriformis": {"endpoint": "t_pyriformis", "aliases": (), "pred_type": "environmental"},
    "T. Pyriformis (pIGC50)": {"endpoint": "t_pyriformis_pigc50", "aliases": (), "pred_type": "environmental"},
    "Eye Corrosion": {"endpoint": "eye_corrosion", "aliases": (), "pred_type": "organic"},
    "Eye Irritation": {"endpoint": "eye_irritation", "aliases": (), "pred_type": "organic"},
    "hERG I Inhibitor": {"endpoint": "herg_i", "aliases": ("herg",), "pred_type": "organic"},
    "hERG II Inhibitor": {"endpoint": "herg_ii", "aliases": ("herg",), "pred_type": "organic"},
    "Liver Injury I": {"endpoint": "liver_injury_i", "aliases": ("hepatotoxicity",), "pred_type": "organic"},
    "Liver Injury II": {"endpoint": "liver_injury_ii", "aliases": ("hepatotoxicity",), "pred_type": "organic"},
    "Respiratory Disease": {"endpoint": "respiratory_disease", "aliases": (), "pred_type": "organic"},
    "Skin Sensitisation": {"endpoint": "skin_sensitisation", "aliases": (), "pred_type": "organic"},
    "Maximum Tolerated Dose (log mg/kg/day)": {
        "endpoint": "maximum_tolerated_dose",
        "aliases": (),
        "pred_type": "human_dose_response",
    },
}
TOXCSM_PRED_TYPE_BY_ENDPOINT = {
    endpoint_data["endpoint"]: endpoint_data["pred_type"]
    for endpoint_data in TOXCSM_ENDPOINT_METADATA.values()
}
TOXCSM_PRED_TYPE_BY_ENDPOINT.update({"ames": "genomic", "herg": "organic", "hepatotoxicity": "organic"})


def _truncate_text(text: Any, limit: int = 400) -> str:
    value = str(text or "").strip()
    if len(value) <= limit:
        return value
    return f"{value[:limit]}..."


def _slugify_endpoint(value: Any) -> str:
    return re.sub(r"[^a-z0-9]+", "_", str(value or "").lower()).strip("_")


def _canonicalize_smiles_for_toxcsm(smiles: str) -> tuple[str | None, list[str], str | None]:
    normalized = _normalize_smiles(smiles)
    if normalized and re.search(r"[^A-Za-z0-9@+\-\[\]\(\)=#$\\/%.:*]", normalized):
        return None, [], "invalid_smiles"
    canonical = _canonicalize_smiles(smiles)
    if not canonical.get("ok"):
        return None, [], "invalid_smiles"
    return (
        str(canonical.get("smiles") or _normalize_smiles(smiles)),
        list(canonical.get("warnings", [])),
        None,
    )


def _toxcsm_backoff_seconds(attempt_index: int) -> float:
    return min(8.0, float(2 ** max(0, attempt_index - 1))) + random.uniform(0.0, 0.35)


def _toxcsm_circuit_open(pred_type: str, settings: dict[str, Any] | None = None) -> bool:
    now = time.time()
    cfg = settings if isinstance(settings, dict) else {}
    with _TOXCSM_CIRCUIT_BREAKERS_LOCK:
        state = _TOXCSM_CIRCUIT_BREAKERS.get(pred_type)
        if not state:
            return False
        opened_until = float(state.get("opened_until", 0.0))
        if opened_until and opened_until > now:
            return True
        if opened_until and opened_until <= now:
            _TOXCSM_CIRCUIT_BREAKERS.pop(pred_type, None)
    return False


def _toxcsm_record_failure(pred_type: str, settings: dict[str, Any] | None = None) -> None:
    now = time.time()
    cfg = settings if isinstance(settings, dict) else {}
    window_s = float(cfg.get("circuit_window_s", TOXCSM_CIRCUIT_BREAKER_WINDOW_S))
    threshold = float(cfg.get("circuit_threshold", TOXCSM_CIRCUIT_BREAKER_THRESHOLD))
    cooldown_s = float(cfg.get("circuit_cooldown_s", TOXCSM_CIRCUIT_BREAKER_COOLDOWN_S))
    with _TOXCSM_CIRCUIT_BREAKERS_LOCK:
        state = _TOXCSM_CIRCUIT_BREAKERS.get(pred_type)
        if state is None or (now - float(state.get("first_failure", now))) > window_s:
            state = {"count": 0.0, "first_failure": now, "opened_until": 0.0}
        state["count"] = float(state.get("count", 0.0)) + 1.0
        state["first_failure"] = float(state.get("first_failure", now))
        if state["count"] >= threshold:
            state["opened_until"] = now + cooldown_s
        _TOXCSM_CIRCUIT_BREAKERS[pred_type] = state


def _toxcsm_record_success(pred_type: str) -> None:
    with _TOXCSM_CIRCUIT_BREAKERS_LOCK:
        _TOXCSM_CIRCUIT_BREAKERS.pop(pred_type, None)


def _toxcsm_cache_get(cache_key: tuple[str, str]) -> dict[str, Any] | None:
    with _TOXCSM_CACHE_LOCK:
        cached = _TOXCSM_CACHE.get(cache_key)
    return deepcopy(cached) if cached is not None else None


def _toxcsm_cache_set(cache_key: tuple[str, str], result: dict[str, Any]) -> None:
    with _TOXCSM_CACHE_LOCK:
        _TOXCSM_CACHE[cache_key] = deepcopy(result)


def _normalize_toxcsm_pred_type(pred_type: str | None) -> str:
    normalized = str(pred_type or "all").strip().lower() or "all"
    if normalized not in TOXCSM_PRED_TYPES:
        return "all"
    return normalized


def _infer_toxcsm_pred_type(requested_endpoints: list[str] | None) -> str:
    if not requested_endpoints:
        return "all"
    categories = {
        TOXCSM_PRED_TYPE_BY_ENDPOINT.get(_slugify_endpoint(endpoint))
        for endpoint in requested_endpoints
    }
    categories.discard(None)
    if len(categories) == 1:
        return str(next(iter(categories)))
    return "all"


def _toxcsm_retryable_status(status_code: int | None) -> bool:
    return status_code in TOXCSM_RETRYABLE_HTTP_CODES


def _toxcsm_extract_confidence(payload: dict[str, Any]) -> float | None:
    for key in ("Confidence Score", "Confidence_Score", "confidence_score", "confidence"):
        if key in payload:
            return _parse_float(payload.get(key))
    return None


def _toxcsm_label_from_prediction(prediction: Any, interpretation: Any) -> str:
    prediction_text = str(prediction or "").strip().lower()
    interpretation_text = str(interpretation or "").strip().lower()
    if prediction_text in {"safe", "inactive"}:
        return "low"
    if prediction_text in {"toxic", "active"}:
        return "high"
    if "high toxicity" in interpretation_text or ("toxic" in prediction_text and "high" in interpretation_text):
        return "high"
    if "medium toxicity" in interpretation_text or "moderate toxicity" in interpretation_text:
        return "medium"
    if "low toxicity" in interpretation_text or "safety" in interpretation_text:
        return "low"
    if "toxic" in prediction_text:
        return "medium"
    return "unknown"


def _strip_toxcsm_molecule_suffix(raw_key: str) -> str:
    return re.sub(r"\s*\[Molecule\s+\d+\]\s*$", "", str(raw_key or "").strip())


def _toxcsm_payload_looks_like_result(payload: dict[str, Any]) -> bool:
    for key, value in (payload or {}).items():
        if str(key).strip().lower() == "status":
            continue
        if not isinstance(value, dict):
            continue
        if any(field in value for field in ("Prediction", "Interpretation", "Category", "Task", "SMILES")):
            return True
    return False


def _toxcsm_endpoint_descriptor(raw_endpoint: str) -> dict[str, Any]:
    metadata = TOXCSM_ENDPOINT_METADATA.get(raw_endpoint)
    if metadata:
        return metadata
    normalized_key = re.sub(r"\s+", " ", str(raw_endpoint or "").strip())
    if normalized_key and normalized_key != raw_endpoint:
        metadata = TOXCSM_ENDPOINT_METADATA.get(normalized_key)
        if metadata:
            return metadata
    slug_key = re.sub(r"[_\s]+", " ", normalized_key)
    if slug_key and slug_key != normalized_key:
        metadata = TOXCSM_ENDPOINT_METADATA.get(slug_key)
        if metadata:
            return metadata
    return {"endpoint": _slugify_endpoint(raw_endpoint), "aliases": (), "pred_type": "all"}


def _toxcsm_select_alias_payload(alias: str, items: list[dict[str, Any]]) -> dict[str, Any]:
    risk_rank = {"high": 3, "medium": 2, "low": 1, "unknown": 0}
    best_item = max(
        items,
        key=lambda item: (
            risk_rank.get(str(item.get("label", "unknown")), 0),
            item.get("confidence_score") if item.get("confidence_score") is not None else -1.0,
        ),
    )
    raw_endpoints = sorted({str(item.get("raw_endpoint", "")) for item in items if item.get("raw_endpoint")})
    return {
        "label": best_item.get("label"),
        "value": best_item.get("value"),
        "unit": best_item.get("unit"),
        "confidence": best_item.get("confidence_score"),
        "confidence_score": best_item.get("confidence_score"),
        "note": f"Derived {alias} alias from toxCSM endpoints: {', '.join(raw_endpoints)}",
        "prediction": best_item.get("prediction"),
        "raw_prediction": best_item.get("prediction"),
        "raw_score_semantics": best_item.get("raw_score_semantics"),
        "interpretation": best_item.get("interpretation"),
        "raw_endpoint": best_item.get("raw_endpoint"),
        "composite_raw_endpoints": raw_endpoints,
        "alias_reduction": "max_risk",
        "category": "alias",
        "task": "Classification",
        "smiles": best_item.get("smiles"),
    }


def _toxcsm_request_json(
    session: Any,
    method: str,
    url: str,
    *,
    files: dict[str, Any] | None = None,
    params: dict[str, Any] | None = None,
    timeout: float = TOXCSM_DEFAULT_TIMEOUT_S,
    max_retries: int = TOXCSM_DEFAULT_MAX_RETRIES,
    retryable_http_codes: set[int] | None = None,
) -> tuple[dict[str, Any] | None, dict[str, Any]]:
    import requests as _requests

    attempts: list[dict[str, Any]] = []
    normalized_max_retries = max(1, int(max_retries or 1))
    retryable_codes = set(retryable_http_codes or TOXCSM_RETRYABLE_HTTP_CODES)
    for attempt_index in range(1, normalized_max_retries + 1):
        start = time.monotonic()
        try:
            request_url = url
            request_method = method
            request_files = files
            request_params = dict(params) if isinstance(params, dict) else params
            redirect_chain: list[dict[str, Any]] = []
            for _ in range(3):
                if request_params:
                    existing_keys = {
                        key
                        for key, _ in parse_qsl(
                            urlsplit(request_url).query, keep_blank_values=True
                        )
                    }
                    if existing_keys:
                        request_params = (
                            {k: v for k, v in request_params.items() if k not in existing_keys}
                            or None
                        )
                response = session.request(
                    request_method,
                    request_url,
                    files=request_files,
                    params=request_params,
                    timeout=timeout,
                    allow_redirects=False,
                )
                status_code = getattr(response, "status_code", None)
                location = getattr(response, "headers", {}).get("Location") if status_code else None
                if status_code in {301, 302, 303, 307, 308} and location:
                    redirect_chain.append({"status_code": status_code, "location": location})
                    request_url = urljoin(request_url, location)
                    if request_params:
                        existing_keys = {key for key, _ in parse_qsl(urlsplit(request_url).query, keep_blank_values=True)}
                        if existing_keys:
                            request_params = {k: v for k, v in request_params.items() if k not in existing_keys} or None
                    if status_code == 303 and request_method.upper() != "GET":
                        request_method = "GET"
                        request_files = None
                    continue
                break
            elapsed = round(time.monotonic() - start, 3)
            status_code = getattr(response, "status_code", None)
            if status_code and status_code in retryable_codes:
                attempts.append({"attempt": attempt_index, "status_code": status_code, "elapsed_seconds": elapsed})
                if attempt_index < normalized_max_retries:
                    time.sleep(_toxcsm_backoff_seconds(attempt_index))
                    continue
            response.raise_for_status()
            try:
                payload = response.json()
            except ValueError:
                payload = None
            if not isinstance(payload, dict):
                return None, {
                    "attempts": attempts + [{
                        "attempt": attempt_index,
                        "status_code": status_code,
                        "elapsed_seconds": elapsed,
                        "error": "parse_error",
                    }],
                    "response_text": _truncate_text(getattr(response, "text", "")),
                    "redirect_chain": redirect_chain,
                }
            return payload, {
                "attempts": attempts + [{
                    "attempt": attempt_index,
                    "status_code": status_code,
                    "elapsed_seconds": elapsed,
                }],
                "response_text": _truncate_text(getattr(response, "text", "")),
                "redirect_chain": redirect_chain,
            }
        except _requests.RequestException as exc:
            elapsed = round(time.monotonic() - start, 3)
            response = getattr(exc, "response", None)
            status_code = getattr(response, "status_code", None)
            attempts.append(
                {
                    "attempt": attempt_index,
                    "status_code": status_code,
                    "elapsed_seconds": elapsed,
                    "error": str(exc),
                }
            )
            retryable = status_code in retryable_codes if isinstance(status_code, int) else True
            if attempt_index >= normalized_max_retries or not retryable:
                return None, {
                    "attempts": attempts,
                    "response_text": _truncate_text(getattr(response, "text", "")),
                    "error": str(exc),
                }
            time.sleep(_toxcsm_backoff_seconds(attempt_index))

    return None, {"attempts": attempts, "error": "request_failed"}


def _toxcsm_build_submission_files(
    *,
    smiles_string: str | None = None,
    smiles_file: str | None = None,
    sdf_file: str | None = None,
    pred_type: str = "all",
    email_address: str | None = None,
) -> dict[str, Any]:
    provided_count = sum(1 for value in (smiles_string, smiles_file, sdf_file) if value)
    if provided_count != 1:
        raise ValueError("Exactly one of smiles_string, smiles_file, or sdf_file must be provided.")

    files: dict[str, Any] = {"pred_type": (None, pred_type)}
    if email_address:
        files["email_address"] = (None, email_address)
        files["email"] = (None, email_address)

    if smiles_string:
        files["smiles_string"] = (None, smiles_string)
        return files
    if smiles_file:
        path = Path(smiles_file)
        files["smiles_file"] = (path.name, path.read_bytes(), "text/plain")
        return files

    path = Path(str(sdf_file))
    files["sdf"] = (path.name, path.read_bytes(), "chemical/x-mdl-sdfile")
    return files


def submit_toxcsm_prediction(
    *,
    smiles_string: str | None = None,
    smiles_file: str | None = None,
    sdf_file: str | None = None,
    pred_type: str = "all",
    email_address: str | None = None,
    api_urls: tuple[str, ...] | None = None,
    session: Any | None = None,
    timeout: float = TOXCSM_DEFAULT_TIMEOUT_S,
    max_retries: int = TOXCSM_DEFAULT_MAX_RETRIES,
    retryable_http_codes: set[int] | None = None,
) -> dict[str, Any]:
    import requests as _requests

    normalized_pred_type = _normalize_toxcsm_pred_type(pred_type)
    files = _toxcsm_build_submission_files(
        smiles_string=smiles_string,
        smiles_file=smiles_file,
        sdf_file=sdf_file,
        pred_type=normalized_pred_type,
        email_address=email_address,
    )
    active_session = session or _requests.Session()
    active_session.headers.update({"User-Agent": "Mozilla/5.0"})
    endpoints = api_urls or TOXCSM_API_URLS
    last_error: dict[str, Any] = {}
    for api_url in endpoints:
        payload, meta = _toxcsm_request_json(
            active_session,
            "POST",
            api_url,
            files=files,
            timeout=timeout,
            max_retries=max_retries,
            retryable_http_codes=retryable_http_codes,
        )
        meta["api_url"] = api_url
        last_error = meta
        if not payload:
            continue
        job_id = str(payload.get("job_id", "")).strip()
        if job_id:
            return {
                "status": "submitted",
                "job_id": job_id,
                "api_url": api_url,
                "pred_type": normalized_pred_type,
                "attempts": meta.get("attempts", []),
            }
        last_error["response_json"] = payload
    return {
        "status": "error",
        "job_id": "",
        "api_url": last_error.get("api_url"),
        "pred_type": normalized_pred_type,
        "attempts": last_error.get("attempts", []),
        "response_text": last_error.get("response_text"),
        "response_json": last_error.get("response_json"),
        "error": last_error.get("error", "submit_failed"),
    }


def poll_toxcsm_prediction(
    job_id: str,
    *,
    api_urls: tuple[str, ...] | None = None,
    session: Any | None = None,
    poll_interval_s: float = TOXCSM_DEFAULT_POLL_INTERVAL_S,
    timeout_s: float = TOXCSM_DEFAULT_POLL_TIMEOUT_S,
    request_timeout_s: float = TOXCSM_DEFAULT_TIMEOUT_S,
    max_retries: int = TOXCSM_DEFAULT_MAX_RETRIES,
    retryable_http_codes: set[int] | None = None,
) -> dict[str, Any]:
    import requests as _requests

    normalized_job_id = str(job_id or "").strip()
    if not normalized_job_id:
        raise ValueError("toxCSM poll requires a non-empty job_id.")

    active_session = session or _requests.Session()
    active_session.headers.update({"User-Agent": "Mozilla/5.0"})
    endpoints = api_urls or TOXCSM_API_URLS
    deadline = time.monotonic() + max(0.0, timeout_s)
    last_response: dict[str, Any] = {}

    while time.monotonic() < deadline:
        for api_url in endpoints:
            payload, meta = _toxcsm_request_json(
                active_session,
                "GET",
                api_url,
                params={"job_id": normalized_job_id},
                timeout=request_timeout_s,
                max_retries=max_retries,
                retryable_http_codes=retryable_http_codes,
            )
            meta["api_url"] = api_url
            last_response = meta
            if not payload:
                continue
            payload_status = str(payload.get("status", "")).strip().lower()
            if payload_status == "running":
                last_response["last_status"] = "running"
                break
            if payload_status in {"error", "failed", "failure"}:
                return {
                    "status": "error",
                    "job_id": normalized_job_id,
                    "api_url": api_url,
                    "attempts": meta.get("attempts", []),
                    "response_text": meta.get("response_text"),
                    "result": payload,
                    "error": str(payload.get("message") or payload.get("error") or payload_status or "poll_failed"),
                }
            if not _toxcsm_payload_looks_like_result(payload):
                return {
                    "status": "error",
                    "job_id": normalized_job_id,
                    "api_url": api_url,
                    "attempts": meta.get("attempts", []),
                    "response_text": meta.get("response_text"),
                    "result": payload,
                    "error": str(
                        payload.get("message")
                        or payload.get("error")
                        or (f"unexpected_status:{payload_status}" if payload_status else "unexpected_poll_response")
                    ),
                }
            return {
                "status": "completed",
                "job_id": normalized_job_id,
                "api_url": api_url,
                "attempts": meta.get("attempts", []),
                "result": payload,
            }
        if last_response.get("last_status") != "running":
            break
        time.sleep(max(0.0, poll_interval_s))

    if last_response.get("response_text") and last_response.get("last_status") != "running":
        return {
            "status": "error",
            "job_id": normalized_job_id,
            "api_url": last_response.get("api_url"),
            "attempts": last_response.get("attempts", []),
            "response_text": last_response.get("response_text"),
            "error": last_response.get("error", "poll_failed"),
        }
    return {
        "status": "timeout",
        "job_id": normalized_job_id,
        "api_url": last_response.get("api_url"),
        "attempts": last_response.get("attempts", []),
        "last_status": last_response.get("last_status", "submitted"),
    }


def normalize_toxcsm_response(
    raw_result: dict[str, Any],
    *,
    requested_endpoints: list[str] | None = None,
) -> tuple[dict[str, dict[str, Any]], list[dict[str, Any]]]:
    endpoint_predictions: dict[str, dict[str, Any]] = {}
    normalized_items: list[dict[str, Any]] = []
    alias_candidates: dict[str, list[dict[str, Any]]] = {}
    requested_set = {_slugify_endpoint(item) for item in (requested_endpoints or [])}

    for raw_key, payload in (raw_result or {}).items():
        if not isinstance(payload, dict):
            continue
        if str(raw_key).strip().lower() == "status":
            continue

        raw_endpoint = _strip_toxcsm_molecule_suffix(str(raw_key))
        descriptor = _toxcsm_endpoint_descriptor(raw_endpoint)
        task = str(payload.get("Task", "")).strip()
        prediction = payload.get("Prediction")
        interpretation = payload.get("Interpretation")
        confidence_score = _toxcsm_extract_confidence(payload)
        unit = str(payload.get("Unit", "")).strip()
        value = _parse_float(prediction)
        label = _toxcsm_label_from_prediction(prediction, interpretation)

        if task.lower() == "classification":
            unit = "confidence"
            value = confidence_score

        item = {
            "endpoint": descriptor["endpoint"],
            "raw_endpoint": raw_endpoint,
            "category": payload.get("Category"),
            "task": task,
            "unit": unit,
            "value": value,
            "label": label,
            "prediction": prediction,
            "raw_prediction": prediction,
            "raw_score_semantics": (
                "class_confidence" if task.lower() == "classification" else "ambiguous_score"
            ),
            "confidence_score": confidence_score,
            "interpretation": interpretation,
            "smiles": payload.get("SMILES"),
        }
        normalized_items.append(item)
        endpoint_predictions[descriptor["endpoint"]] = {
            "label": label,
            "value": value,
            "unit": unit,
            "confidence": confidence_score,
            "confidence_score": confidence_score,
            "note": f"toxCSM {task or 'prediction'} result for {raw_endpoint}",
            "prediction": prediction,
            "raw_prediction": prediction,
            "raw_score_semantics": (
                "class_confidence" if task.lower() == "classification" else "ambiguous_score"
            ),
            "interpretation": interpretation,
            "raw_endpoint": raw_endpoint,
            "category": payload.get("Category"),
            "task": task,
            "smiles": payload.get("SMILES"),
        }
        for alias in descriptor.get("aliases", ()):
            alias_candidates.setdefault(str(alias), []).append(item)

    for alias, items in alias_candidates.items():
        if alias in requested_set or alias in {"herg", "hepatotoxicity"}:
            endpoint_predictions.setdefault(alias, _toxcsm_select_alias_payload(alias, items))

    return endpoint_predictions, normalized_items


def _build_toxcsm_result(
    *,
    smiles: str,
    pred_type: str,
    status: str,
    endpoint_predictions: dict[str, Any],
    warnings: list[str],
    raw: dict[str, Any],
    parsed: dict[str, Any] | None = None,
) -> dict[str, Any]:
    merged_endpoint_predictions, tool_specific_predictions = _merge_tool_specific_predictions(
        TOXCSM_TOOL_NAME,
        endpoint_predictions,
    )
    return _ensure_tool_result_shape({
        "tool": TOXCSM_TOOL_NAME,
        "input_smiles": smiles,
        "canonical_smiles": smiles or None,
        "status": status,
        "endpoint_predictions": merged_endpoint_predictions,
        "tool_specific_predictions": tool_specific_predictions,
        "warnings": warnings,
        "parsed": parsed or {},
        "raw": {"pred_type": pred_type, **(raw or {})},
    })


def run_toxcsm_model(
    smiles,
    requested_endpoints: list[str] | None = None,
    run_id: str | None = None,
    pred_type: str | None = None,
    context: dict[str, Any] | None = None,
):
    """
    Execute toxCSM via the documented submit/poll API.
    On failures, return structured empty results instead of raising uncaught exceptions.
    """
    context_dict = context if isinstance(context, dict) else {}
    settings = _toxcsm_settings(context_dict.get("config"))
    normalized_smiles = _normalize_smiles(smiles)
    normalized_requested_endpoints = _normalize_requested_endpoints(requested_endpoints, TOXCSM_TOOL_NAME)
    canonical_smiles, canonicalization_warnings, canonicalization_error = _canonicalize_smiles_for_toxcsm(
        normalized_smiles
    )
    effective_pred_type = _normalize_toxcsm_pred_type(pred_type or _infer_toxcsm_pred_type(normalized_requested_endpoints))

    if not settings.get("enabled"):
        return _build_toxcsm_result(
            smiles=normalized_smiles,
            pred_type=effective_pred_type,
            status="unavailable",
            endpoint_predictions={},
            warnings=["toxCSM disabled by configuration."],
            raw={
                "error_type": "disabled",
                "requested_endpoints": list(normalized_requested_endpoints),
                "run_id": run_id,
                "disabled": True,
            },
        )

    if not settings.get("allow_network"):
        return _build_toxcsm_result(
            smiles=normalized_smiles,
            pred_type=effective_pred_type,
            status="unavailable",
            endpoint_predictions={},
            warnings=["toxCSM network access disabled by configuration."],
            raw={
                "error_type": "network_disabled",
                "requested_endpoints": list(normalized_requested_endpoints),
                "run_id": run_id,
                "network_disabled": True,
            },
        )

    if canonicalization_error == "invalid_smiles":
        return _build_toxcsm_result(
            smiles=normalized_smiles,
            pred_type=effective_pred_type,
            status="unavailable",
            endpoint_predictions={},
            warnings=["toxCSM skipped: invalid or unparsable SMILES."],
            raw={
                "error_type": "invalid_smiles",
                "requested_endpoints": list(normalized_requested_endpoints),
                "run_id": run_id,
            },
        )

    canonical_smiles = canonical_smiles or normalized_smiles
    cache_key = (canonical_smiles, effective_pred_type)
    cached = _toxcsm_cache_get(cache_key)
    if cached is not None:
        cached.setdefault("warnings", [])
        cached["warnings"] = canonicalization_warnings + list(cached.get("warnings", []))
        cached.setdefault("raw", {})
        cached["raw"]["cache_hit"] = True
        cached["raw"]["run_id"] = run_id
        return _ensure_tool_result_shape(cached)

    if _toxcsm_circuit_open(effective_pred_type, settings):
        return _build_toxcsm_result(
            smiles=canonical_smiles,
            pred_type=effective_pred_type,
            status="unavailable",
            endpoint_predictions={},
            warnings=["toxCSM skipped: recent repeated failures opened the circuit breaker."],
            raw={
                "error_type": "circuit_open",
                "requested_endpoints": list(normalized_requested_endpoints),
                "run_id": run_id,
            },
        )

    submit_result = submit_toxcsm_prediction(
        smiles_string=canonical_smiles,
        pred_type=effective_pred_type,
        api_urls=tuple(settings.get("api_urls") or TOXCSM_API_URLS),
        timeout=float(settings.get("timeout_s", TOXCSM_DEFAULT_TIMEOUT_S)),
        max_retries=int(settings.get("max_retries", TOXCSM_DEFAULT_MAX_RETRIES)),
    )
    if submit_result.get("status") != "submitted":
        _toxcsm_record_failure(effective_pred_type, settings)
        warnings = canonicalization_warnings + ["toxCSM submission failed."]
        if submit_result.get("response_text"):
            warnings.append(f"toxCSM response snippet: {submit_result['response_text']}")
        return _build_toxcsm_result(
            smiles=canonical_smiles,
            pred_type=effective_pred_type,
            status="error",
            endpoint_predictions={},
            warnings=warnings,
            raw={
                "error_type": "network_error",
                "requested_endpoints": list(normalized_requested_endpoints),
                "run_id": run_id,
                "submit": submit_result,
            },
        )

    poll_result = poll_toxcsm_prediction(
        str(submit_result.get("job_id", "")),
        api_urls=tuple(settings.get("api_urls") or TOXCSM_API_URLS),
        poll_interval_s=float(settings.get("poll_interval_s", TOXCSM_DEFAULT_POLL_INTERVAL_S)),
        timeout_s=float(settings.get("poll_timeout_s", TOXCSM_DEFAULT_POLL_TIMEOUT_S)),
        request_timeout_s=float(settings.get("timeout_s", TOXCSM_DEFAULT_TIMEOUT_S)),
        max_retries=int(settings.get("max_retries", TOXCSM_DEFAULT_MAX_RETRIES)),
    )
    poll_status = str(poll_result.get("status", "")).strip().lower()
    if poll_status != "completed":
        _toxcsm_record_failure(effective_pred_type, settings)
        return _build_toxcsm_result(
            smiles=canonical_smiles,
            pred_type=effective_pred_type,
            status="error" if poll_status == "error" else "unavailable",
            endpoint_predictions={},
            warnings=canonicalization_warnings + [
                "toxCSM polling failed." if poll_status == "error" else "toxCSM polling timed out."
            ],
            raw={
                "error_type": "parse_error" if poll_status == "error" else "poll_timeout",
                "requested_endpoints": list(normalized_requested_endpoints),
                "run_id": run_id,
                "submit": submit_result,
                "poll": poll_result,
            },
        )

    raw_result = poll_result.get("result", {})
    endpoint_predictions, normalized_items = normalize_toxcsm_response(
        raw_result if isinstance(raw_result, dict) else {},
        requested_endpoints=normalized_requested_endpoints,
    )
    result = _build_toxcsm_result(
        smiles=canonical_smiles,
        pred_type=effective_pred_type,
        status="live",
        endpoint_predictions=endpoint_predictions,
        warnings=canonicalization_warnings,
        parsed={"models": normalized_items},
        raw={
            "error_type": None,
            "requested_endpoints": list(normalized_requested_endpoints),
            "run_id": run_id,
            "submit": submit_result,
            "poll": poll_result,
            "response": raw_result,
            "normalized_items": normalized_items,
            "cache_hit": False,
        },
    )
    _toxcsm_record_success(effective_pred_type)
    _toxcsm_cache_set(cache_key, result)
    return result

def lookup_dilirank(drug_name: str, config: dict[str, Any] | None = None) -> dict[str, Any]:
    """Query the complete official FDA DILIrank 2.0 reference table."""
    from tools.hepatotoxicity_evidence import lookup_reference
    return lookup_reference("DILIrank", drug_name, config)


def lookup_livertox(drug_name: str, config: dict[str, Any] | None = None) -> dict[str, Any]:
    """Resolve an exact LiverTox chapter and retrieve its reported category."""
    from tools.hepatotoxicity_evidence import lookup_reference
    return lookup_reference("LiverTox", drug_name, config)


def lookup_ltkb(drug_name: str, config: dict[str, Any] | None = None) -> dict[str, Any]:
    """Query LTKB's official DILIst table; it overlaps with DILIrank."""
    from tools.hepatotoxicity_evidence import lookup_reference
    return lookup_reference("LTKB", drug_name, config)


REFERENCE_TOOLS = {"DILIrank", "LiverTox", "LTKB"}


def toxicity_provider_config_snapshot(config: dict[str, Any] | None = None) -> dict[str, Any]:
    """Return the effective, non-secret predictor configuration for contract hashing."""

    def json_value(value: Any) -> Any:
        if isinstance(value, dict):
            return {str(key): json_value(item) for key, item in sorted(value.items())}
        if isinstance(value, (list, tuple)):
            return [json_value(item) for item in value]
        if isinstance(value, Path):
            return str(value)
        return value

    return json_value(
        {
            ADMETLAB_TOOL_NAME: _admetlab_settings(config),
            DEEPTOXLAB_TOOL_NAME: _deeptoxlab_settings(config),
            PROTOX3_TOOL_NAME: _protox3_settings(config),
            TOXCSM_TOOL_NAME: _toxcsm_settings(config),
        }
    )


TARGET_ONLY_DEFAULT_THRESHOLD = 0.5


def _numeric_risk(value: Any) -> float | None:
    """Return *value* as a bounded float when it is a usable risk score."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return float(value)


def _build_target_predictions(
    requested: list[str],
    aggregated_predictions: dict[str, Any],
    *,
    threshold: float = TARGET_ONLY_DEFAULT_THRESHOLD,
) -> list[dict[str, Any]]:
    """Project aggregated results onto the requested endpoints as binary calls.

    Used by the target-only fast path: callers that only need "is this molecule
    toxic at endpoint X" get one compact record per requested endpoint instead
    of the full mergeable-endpoint table.
    """
    cutoff = float(threshold)
    predictions: list[dict[str, Any]] = []
    for endpoint in requested:
        normalized = _taxonomy_normalize(endpoint)
        entry: Any = None
        for candidate in (endpoint, normalized):
            if isinstance(aggregated_predictions.get(candidate), dict):
                entry = aggregated_predictions.get(candidate)
                break
        if entry is None:
            for key, value in aggregated_predictions.items():
                if _taxonomy_normalize(key) == normalized and isinstance(value, dict):
                    entry = value
                    break

        if not isinstance(entry, dict):
            predictions.append(
                {
                    "endpoint": endpoint,
                    "canonical_endpoint": normalized,
                    "status": "unavailable",
                    "prediction": "unknown",
                    "score": None,
                    "threshold": cutoff,
                    "tool_votes": {},
                    "tool_count": 0,
                    "aggregation_method": None,
                }
            )
            continue

        score = _numeric_risk(entry.get("endpoint_score"))
        if score is None:
            score = _numeric_risk(entry.get("mean_score"))
        tool_votes = dict(entry.get("tool_votes") or {})
        tool_count = entry.get("tool_count")
        if not isinstance(tool_count, int) or isinstance(tool_count, bool):
            tool_count = len(tool_votes)
        predictions.append(
            {
                "endpoint": endpoint,
                "canonical_endpoint": normalized,
                "status": str(entry.get("status") or ("complete" if score is not None else "incomplete")),
                "prediction": (
                    "unknown" if score is None else ("toxic" if score >= cutoff else "non-toxic")
                ),
                "score": score,
                "threshold": cutoff,
                "tool_votes": tool_votes,
                "tool_count": int(tool_count),
                "aggregation_method": entry.get("aggregation_method"),
                "basis": "tools_only",
            }
        )
    return predictions


def _formal_aggregated_entry(
    endpoint_result: dict[str, Any],
    predictions: list[dict[str, Any]],
) -> dict[str, Any]:
    audit_records = list(endpoint_result.get("audit_records", []) or [])
    audit_keys = {
        (str(item.get("tool") or ""), str(item.get("raw_endpoint") or ""))
        for item in audit_records
    }
    relevant_predictions = [
        item
        for item in predictions
        if (
            str(item.get("tool") or ""),
            str((item.get("details", {}) or {}).get("raw_endpoint") or item.get("endpoint") or ""),
        ) in audit_keys
    ]
    model_confidences = {
        str(item.get("tool") or "unknown"): item.get("model_confidence")
        for item in audit_records
        if item.get("included")
    }
    return {
        "status": endpoint_result.get("status"),
        "mean_score": endpoint_result.get("endpoint_score"),
        "endpoint_score": endpoint_result.get("endpoint_score"),
        "predictions": relevant_predictions,
        "components": audit_records,
        "tool_count": endpoint_result.get("valid_tool_count", 0),
        "final_tool_roster": list(endpoint_result.get("final_tool_roster", []) or []),
        "tool_votes": dict(endpoint_result.get("tool_votes", {}) or {}),
        "model_confidence_by_tool": model_confidences,
        "aggregation_method": endpoint_result.get("aggregation_method"),
    }


def format_prediction_results(
    raw_results,
    requested_endpoints=None,
    *,
    target_only: bool = False,
    binary_threshold: float = 0.5,
):
    """
    Standardizes output formats from different toxicity predictors.

    Parameters
    ----------
    target_only
        Fast-path mode: predictions that do not contribute to one of the
        requested endpoints (including their subendpoint components) are
        dropped instead of being merged, and the panel requires only a single
        voting tool so one provider can already answer a binary endpoint call.
    binary_threshold
        Toxic/non-toxic cut-off applied to the aggregated ``[0, 1]`` risk when
        ``target_only`` is enabled.
    """
    results = [_ensure_tool_result_shape(item) for item in (raw_results or [])]
    requested = _normalize_requested_endpoints(requested_endpoints)
    requested_set = set(requested)
    requested_norm = {_taxonomy_normalize(item) for item in requested}
    requested_fixed = [
        endpoint
        for endpoint in FIXED_TOXICITY_ENDPOINTS
        if _taxonomy_normalize(endpoint) in requested_norm
    ]

    def _is_requested_endpoint(name: str) -> bool:
        """True when an endpoint feeds one of the requested canonical endpoints."""
        if _taxonomy_normalize(name) in requested_norm:
            return True
        return any(endpoint_component_tier(fixed, name) for fixed in requested_fixed)

    endpoint_predictions: dict[str, dict[str, Any]] = {}
    toxicity_predictions: list[dict[str, Any]] = []
    aggregated_predictions: dict[str, dict[str, Any]] = {}
    model_sources: list[str] = []
    reference_sources: list[str] = []
    source_details: list[dict[str, Any]] = []
    evidence: list[dict[str, Any]] = []
    reference_evidence: list[dict[str, Any]] = []
    reference_outputs: dict[str, dict[str, Any]] = {}
    tool_outputs: dict[str, dict[str, Any]] = {}
    tool_specific_predictions: dict[str, dict[str, Any]] = {}
    structural_alerts: list[dict[str, Any]] = []
    visualization_payloads: dict[str, dict[str, Any]] = {}

    def _is_reference_tool(tool_name: str) -> bool:
        return str(tool_name or "").strip() in REFERENCE_TOOLS

    def _label_to_risk(label: str) -> str:
        value = str(label or "").lower().strip()
        if value == "high":
            return "high"
        if value in {"medium", "moderate"}:
            return "moderate"
        if value == "low":
            return "low"
        return "inconclusive"

    def _normalize_score(value: Any, unit: str | None) -> tuple[float, str]:
        unit_value = str(unit or "").lower().strip()
        try:
            numeric = float(value)
        except (TypeError, ValueError):
            return 0.0, "higher_is_toxic"

        if unit_value == "probability":
            if 0.0 <= numeric <= 1.0:
                return float(numeric), "higher_is_toxic"
            if numeric > 1.0:
                return 1.0, "higher_is_toxic"
            return 0.0, "higher_is_toxic"

        if unit_value == "mg/kg":
            clamped = max(0.0, min(numeric, 5000.0))
            return float(1.0 - (clamped / 5000.0)), "higher_is_toxic"

        if unit_value == "class":
            clamped = max(1.0, min(numeric, 6.0))
            return float(1.0 - ((clamped - 1.0) / 5.0)), "higher_is_toxic"

        if numeric > 0.0:
            return 0.5, "higher_is_toxic"
        return 0.0, "higher_is_toxic"

    def _label_to_score(label: str | None) -> float:
        value = str(label or "").lower().strip()
        if value == "high":
            return 0.85
        if value in {"medium", "moderate"}:
            return 0.5
        if value == "low":
            return 0.15
        return 0.0

    def _prediction_to_score(payload_dict: dict[str, Any]) -> tuple[float, str]:
        score, score_direction = _normalize_score(payload_dict.get("value"), payload_dict.get("unit"))
        if score == 0.0 and payload_dict.get("value") in {None, ""}:
            return _label_to_score(payload_dict.get("label")), score_direction
        return score, score_direction

    for result in results:
        tool = result.get("tool", "unknown")
        status = result.get("status", "unknown")
        is_reference_tool = _is_reference_tool(tool)
        if is_reference_tool:
            reference_outputs[tool] = deepcopy(result)
            if tool not in reference_sources:
                reference_sources.append(tool)
        elif tool not in model_sources:
            model_sources.append(tool)
        source_details.append(
            {
                "tool": tool,
                "status": status,
                "warnings": result.get("warnings", []),
                "role": "reference_evidence" if is_reference_tool else "predictor",
            }
        )
        if not is_reference_tool:
            tool_outputs[tool] = {
                "tool": tool,
                "status": status,
                "input_smiles": result.get("input_smiles"),
                "canonical_smiles": result.get("canonical_smiles"),
                "endpoint_predictions": result.get("endpoint_predictions", {}),
                "tool_specific_predictions": result.get("tool_specific_predictions", {}),
                "structural_alerts": result.get("structural_alerts", []),
                "visualization_payloads": result.get("visualization_payloads", {}),
                "parsed": result.get("parsed", {}),
                "raw": result.get("raw", {}),
                "warnings": result.get("warnings", []),
            }
            if result.get("tool_specific_predictions"):
                tool_specific_predictions[tool] = dict(result.get("tool_specific_predictions", {}))
            if result.get("structural_alerts"):
                for item in result.get("structural_alerts", []):
                    if isinstance(item, dict):
                        structural_alerts.append({"tool": tool, **item})
                    else:
                        structural_alerts.append({"tool": tool, "value": item})
            if result.get("visualization_payloads"):
                visualization_payloads[tool] = dict(result.get("visualization_payloads", {}))

        tool_predictions = result.get("endpoint_predictions", {}) or {}
        for endpoint, payload in tool_predictions.items():
            resolved = resolve_endpoint(tool, str(endpoint))
            endpoint_name = str(resolved.get("canonical_name") or endpoint)
            if target_only and not _is_requested_endpoint(endpoint_name):
                # Fast path: providers return whole panels (DeepToxLab/toxCSM);
                # anything that cannot feed a requested endpoint is dropped
                # before it reaches aggregation, the blackboard payload and the
                # report, which keeps batch records small and fast to write.
                continue
            payload_dict = dict(payload or {})
            payload_dict.setdefault("raw_endpoint", endpoint)
            payload_dict.setdefault("canonical_endpoint", endpoint_name)
            confidence = payload_dict.get("confidence")
            if confidence is None:
                confidence = payload_dict.get("confidence_score")
            if is_reference_tool:
                reference_evidence.append(
                    {
                        "endpoint": endpoint_name,
                        "raw_endpoint": str(endpoint),
                        "tool": tool,
                        "status": status,
                        "label": payload_dict.get("label"),
                        "value": payload_dict.get("value"),
                        "unit": payload_dict.get("unit"),
                        "confidence": confidence,
                        "note": payload_dict.get("note"),
                        "raw": result.get("raw", {}),
                    }
                )
                continue
            if not (resolved.get("merge_enabled") and resolved.get("kind") == "toxicity_endpoint"):
                tool_specific_predictions.setdefault(tool, {})
                tool_specific_predictions[tool].setdefault(str(endpoint), payload_dict)
                continue
            endpoint_entry = endpoint_predictions.setdefault(
                endpoint_name,
                {
                    "requested": endpoint_name in requested_set,
                    "predictions": [],
                },
            )
            endpoint_entry["predictions"].append(
                {
                    "tool": tool,
                    "status": status,
                    **payload_dict,
                    "confidence": confidence,
                }
            )

    risk_rank = {"high": 3, "medium": 2, "moderate": 2, "low": 1}
    overall_level = "unknown"
    overall_score = 0
    for endpoint_name, endpoint_entry in endpoint_predictions.items():
        for entry in endpoint_entry.get("predictions", []):
            label = str(entry.get("label", "")).lower()
            score = risk_rank.get(label, 0)
            if score > overall_score:
                overall_score = score
                overall_level = label if label in risk_rank else overall_level
            normalized_score, score_direction = _prediction_to_score(entry)
            try:
                confidence_value = float(
                    entry.get("confidence")
                    if entry.get("confidence") is not None
                    else entry.get("confidence_score")
                )
            except (TypeError, ValueError):
                confidence_value = None
            toxicity_predictions.append(
                {
                    "endpoint": endpoint_name,
                    "tool": entry.get("tool", "unknown"),
                    "risk": _label_to_risk(entry.get("label")),
                    "score": normalized_score,
                    "score_direction": score_direction,
                    "confidence": confidence_value,
                    "details": {
                        "requested": endpoint_name in requested_set,
                        "tool_status": entry.get("status"),
                        "raw_endpoint": entry.get("raw_endpoint"),
                        "composite_raw_endpoints": entry.get(
                            "composite_raw_endpoints"
                        ),
                        "alias_reduction": entry.get("alias_reduction"),
                        "label": entry.get("label"),
                        "value": entry.get("value"),
                        "unit": entry.get("unit"),
                        "raw_prediction": (
                            entry.get("raw_prediction")
                            if entry.get("raw_prediction") is not None
                            else entry.get("prediction")
                        ),
                        "raw_interpretation": entry.get("interpretation"),
                        "raw_score_semantics": (
                            "class_confidence"
                            if str(
                                entry.get("raw_prediction")
                                if entry.get("raw_prediction") is not None
                                else entry.get("prediction")
                                or ""
                            ).strip().lower()
                            in {"toxic", "active", "safe", "inactive", "not calculated"}
                            else (
                                "toxic_probability"
                                if str(entry.get("unit") or "").strip().lower() == "probability"
                                else "ambiguous_score"
                            )
                        ),
                        "note": entry.get("note"),
                        "applicability_domain_status": entry.get(
                            "applicability_domain_status"
                        ),
                        "applicability_domain_evidence": entry.get(
                            "applicability_domain_evidence"
                        ),
                    },
                }
            )
            evidence.append({
                "endpoint": endpoint_name,
                "tool": entry.get("tool", "unknown"),
                "raw_endpoint": entry.get("raw_endpoint"),
                "label": entry.get("label"),
                "value": entry.get("value"),
                "unit": entry.get("unit"),
                "confidence": entry.get("confidence") if entry.get("confidence") is not None else entry.get("confidence_score"),
                "status": entry.get("status"),
            })

    for prediction in toxicity_predictions:
        endpoint_name = str(prediction.get("endpoint", ""))
        if not endpoint_name:
            continue
        aggregated_predictions.setdefault(
            endpoint_name,
            {
                "mean_score": 0.0,
                "predictions": [],
                "components": [],
                "tool_count": 0,
            },
        )["predictions"].append(prediction)

    for endpoint_name, endpoint_entry in aggregated_predictions.items():
        valid_predictions = [
            item for item in endpoint_entry.get("predictions", [])
            if str(item.get("details", {}).get("tool_status", "")).lower() not in {"error", "skipped", "unavailable"}
        ]
        if valid_predictions:
            mean_score = sum(item.get("score", 0.0) for item in valid_predictions) / float(len(valid_predictions))
            endpoint_entry["mean_score"] = float(mean_score)
            endpoint_entry["tool_count"] = len(valid_predictions)
            endpoint_entry["components"] = [
                {
                    "tool": item.get("tool"),
                    "raw_endpoint": item.get("details", {}).get("raw_endpoint"),
                    "score": item.get("score"),
                    "label": item.get("details", {}).get("label"),
                    "value": item.get("details", {}).get("value"),
                    "unit": item.get("details", {}).get("unit"),
                    "confidence": item.get("confidence"),
                }
                for item in valid_predictions
            ]
        else:
            endpoint_entry["mean_score"] = 0.0
            endpoint_entry["tool_count"] = 0
            endpoint_entry["components"] = []

    def _synthesize_alias_endpoint(alias: str, source_endpoints: list[str]) -> None:
        if alias in aggregated_predictions:
            return
        if alias not in requested_set:
            return
        candidates: list[dict[str, Any]] = []
        for source in source_endpoints:
            entry = aggregated_predictions.get(source)
            if not isinstance(entry, dict):
                continue
            for pred in entry.get("predictions", []) or []:
                if not isinstance(pred, dict):
                    continue
                if str(pred.get("details", {}).get("tool_status", "")).lower() in {"error", "skipped", "unavailable"}:
                    continue
                candidates.append(pred)
        if not candidates:
            return
        best_by_tool: dict[str, dict[str, Any]] = {}
        for pred in candidates:
            tool = str(pred.get("tool") or "unknown")
            try:
                score_value = float(pred.get("score") or 0.0)
            except (TypeError, ValueError):
                score_value = 0.0
            existing = best_by_tool.get(tool)
            existing_score = float(existing.get("score") or 0.0) if isinstance(existing, dict) else None
            if existing is None or (existing_score is not None and score_value > existing_score):
                cloned = dict(pred)
                cloned["endpoint"] = alias
                cloned_details = dict(cloned.get("details", {}) or {})
                cloned_details["source_endpoint"] = pred.get("endpoint")
                cloned["details"] = cloned_details
                best_by_tool[tool] = cloned
        derived_predictions = list(best_by_tool.values())
        if not derived_predictions:
            return
        mean_score = sum(float(item.get("score") or 0.0) for item in derived_predictions) / float(len(derived_predictions))
        aggregated_predictions[alias] = {
            "mean_score": float(mean_score),
            "predictions": derived_predictions,
            "components": [
                {
                    "tool": item.get("tool"),
                    "raw_endpoint": item.get("details", {}).get("raw_endpoint"),
                    "source_endpoint": item.get("details", {}).get("source_endpoint"),
                    "score": item.get("score"),
                    "label": item.get("details", {}).get("label"),
                    "value": item.get("details", {}).get("value"),
                    "unit": item.get("details", {}).get("unit"),
                    "confidence": item.get("confidence"),
                }
                for item in derived_predictions
            ],
            "tool_count": len(derived_predictions),
        }

    _synthesize_alias_endpoint(
        "herg",
        ["herg_i", "herg_ii", "herg_iii", "herg_inhibitor", "herg_inhibitor_10_um"],
    )
    _synthesize_alias_endpoint(
        "ames",
        ["ames_mutagenicity", "mutagenicity"],
    )
    if target_only:
        summary_endpoints: tuple[str, ...] = tuple(requested_fixed)
        min_valid_tools = 1
    else:
        summary_endpoints = FIXED_TOXICITY_ENDPOINTS
        min_valid_tools = 2
    toxicity_summary = build_toxicity_summary(
        toxicity_predictions,
        endpoints=summary_endpoints,
        min_valid_tools=min_valid_tools,
    )
    for fixed_endpoint, endpoint_result in toxicity_summary["endpoints"].items():
        aggregated_predictions[fixed_endpoint] = _formal_aggregated_entry(
            endpoint_result, toxicity_predictions
        )
    if "dili" in aggregated_predictions:
        aggregated_predictions["hepatotoxicity"] = {
            **aggregated_predictions["dili"],
            "compatibility_alias_for": "dili",
        }

    live_sources = [
        src for src in source_details
        if src.get("status") == "live" and src.get("role") == "predictor"
    ]
    mock_sources = [
        src for src in source_details
        if src.get("status") == "mock" and src.get("role") == "predictor"
    ]
    if live_sources and not mock_sources:
        rationale = f"Overall risk level {overall_level} based on {len(model_sources)} model(s) across {len(aggregated_predictions)} mergeable endpoint(s) (all live data)."
    elif live_sources and mock_sources:
        rationale = f"Overall risk level {overall_level} based on {len(model_sources)} model(s) across {len(aggregated_predictions)} mergeable endpoint(s) (mixed live/mock)."
    elif mock_sources:
        rationale = f"Overall risk level {overall_level} based on {len(model_sources)} model(s) across {len(aggregated_predictions)} mergeable endpoint(s) (all mock data)."
    else:
        rationale = "No predictions available."

    summary = {
        "tools_used": model_sources,
        "reference_sources": reference_sources,
        "endpoint_count": len(endpoint_predictions),
        "mergeable_endpoint_count": len(aggregated_predictions),
        "tool_specific_endpoint_count": sum(len(items) for items in tool_specific_predictions.values()),
        "structural_alert_count": len(structural_alerts),
        "official_registry_endpoint_count": count_registry_endpoints(official_only=True),
        "official_total_risk_dimension_count": count_total_risk_dimensions(),
        "overall_risk_level": overall_level,
        "source_details": source_details,
        "additional_endpoints": sorted(
            endpoint for endpoint in endpoint_predictions if endpoint not in requested_set
        ),
        "endpoint_registry": endpoint_registry_snapshot(official_only=True),
    }

    if target_only:
        # Keep batch records small: the 197-entry registry snapshot and the raw
        # provider payloads dwarf the answer and are rewritten for every row.
        summary.pop("endpoint_registry", None)
        for tool_name, payload in tool_outputs.items():
            kept = {
                str(endpoint): entry
                for endpoint, entry in (payload.get("endpoint_predictions") or {}).items()
                if _is_requested_endpoint(
                    str(
                        resolve_endpoint(tool_name, str(endpoint)).get("canonical_name")
                        or endpoint
                    )
                )
            }
            payload["endpoint_predictions"] = kept
            payload.pop("raw", None)
            payload.pop("parsed", None)

    target_predictions = _build_target_predictions(
        requested,
        aggregated_predictions,
        threshold=binary_threshold,
    ) if target_only else []

    return {
        "requested_endpoints": requested,
        "endpoint_predictions": endpoint_predictions,
        "toxicity_predictions": toxicity_predictions,
        "toxicity_summary": toxicity_summary,
        "aggregated_predictions": aggregated_predictions,
        "target_predictions": target_predictions,
        "target_only": bool(target_only),
        "target_binary_threshold": float(binary_threshold) if target_only else None,
        "tool_outputs": tool_outputs,
        "tool_specific_predictions": tool_specific_predictions,
        "structural_alerts": structural_alerts,
        "visualization_payloads": visualization_payloads,
        "overall_risk": {
            "level": overall_level,
            "rationale": rationale,
        },
        "evidence": evidence,
        "reference_evidence": reference_evidence,
        "reference_outputs": reference_outputs,
        "model_sources": model_sources,
        "summary": summary,
    }
