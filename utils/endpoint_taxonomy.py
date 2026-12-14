"""Endpoint weighting helpers for toxicity risk aggregation."""
from __future__ import annotations

from typing import Any

from tools.toxicity_endpoint_registry import resolve_endpoint

# TODO(calibration): The class weights below (3.0 / 2.0 / 1.0) are heuristic,
# aligned with docs/toxicity_classification.md. They should be empirically
# re-fit by:
#   1. Running scripts/calibration_eval.py on PharmaBench ADMET subset
#   2. Minimizing Brier score over the weight tuple (primary, secondary, eco)
#      via grid search or Bayesian optimization
#   3. Validating ECE <= 0.10 on a held-out subset
# Calibration tracking should live in project docs or issues.

ENDPOINT_CLASS_WEIGHTS = {
    "hepatotoxicity": 3.0,
    "liver_injury_i": 3.0,
    "liver_injury_ii": 3.0,
    "herg": 3.0,
    "ames": 3.0,
    "micronucleus": 3.0,
    "carcinogenesis": 3.0,
    "maximum_tolerated_dose": 3.0,
    "skin_sensitisation": 2.0,
    "eye_corrosion": 2.0,
    "eye_irritation": 2.0,
    "acute_oral_ld50_mg_per_kg": 2.0,
    "acute_toxicity_class": 2.0,
    "rat_acute": 2.0,
    "rat_chronic_oral": 2.0,
    "respiratory_disease": 2.0,
    "herg_i_inhibitor": 2.0,
    "herg_ii_inhibitor": 2.0,
    "nr_ahr": 2.0,
    "nr_ar": 2.0,
    "nr_ar_lbd": 2.0,
    "nr_aromatase": 2.0,
    "nr_er": 2.0,
    "nr_er_lbd": 2.0,
    "nr_gr": 2.0,
    "nr_ppar_gamma": 2.0,
    "nr_tr": 2.0,
    "sr_are": 2.0,
    "sr_atad5": 2.0,
    "sr_hse": 2.0,
    "sr_mmp": 2.0,
    "sr_p53": 2.0,
    "honey_bee": 1.0,
    "crustacean": 1.0,
    "fathead_minnow": 1.0,
    "fathead_minnow_regression": 1.0,
    "t_pyriformis": 1.0,
    "t_pyriformis_regression": 1.0,
    "avian": 1.0,
    "biodegradation": 1.0,
}

PRIMARY_ENDPOINTS = {"hepatotoxicity", "herg", "ames"}
SECONDARY_HUMAN_ENDPOINTS = {
    "liver_injury_i",
    "liver_injury_ii",
    "micronucleus",
    "carcinogenesis",
    "maximum_tolerated_dose",
    "skin_sensitisation",
    "eye_corrosion",
    "eye_irritation",
    "acute_oral_ld50_mg_per_kg",
    "acute_toxicity_class",
    "rat_acute",
    "rat_chronic_oral",
    "respiratory_disease",
    "herg_i_inhibitor",
    "herg_ii_inhibitor",
    "nr_ahr",
    "nr_ar",
    "nr_ar_lbd",
    "nr_aromatase",
    "nr_er",
    "nr_er_lbd",
    "nr_gr",
    "nr_ppar_gamma",
    "nr_tr",
    "sr_are",
    "sr_atad5",
    "sr_hse",
    "sr_mmp",
    "sr_p53",
}
ECOTOX_ENDPOINTS = {
    "honey_bee",
    "crustacean",
    "ecotoxicity",
    "fathead_minnow",
    "fathead_minnow_regression",
    "t_pyriformis",
    "t_pyriformis_regression",
    "avian",
    "biodegradation",
}
CLINICAL_ENDPOINTS = PRIMARY_ENDPOINTS | SECONDARY_HUMAN_ENDPOINTS
DEFAULT_WEIGHT = 1.0
CLASS_WEIGHTS = {
    "primary": 3.0,
    "secondary_human": 2.0,
    "ecotox": 1.0,
    "unknown": DEFAULT_WEIGHT,
}
_CANONICAL_TAXONOMY_ANCHORS = {
    "dili": "hepatotoxicity",
    "hepatotoxicity_i": "hepatotoxicity",
    "hepatotoxicity_ii": "hepatotoxicity",
    "human_hepatotoxicity": "hepatotoxicity",
    "herg_i": "herg",
    "herg_ii": "herg",
    "herg_iii": "herg",
    "herg_inhibitor": "herg",
    "herg_inhibitor_10_um": "herg",
    "ames_mutagenicity": "ames",
    "rat_oral_acute_toxicity": "rat_acute",
    "rat_oral_acute_toxicity_ld50": "acute_oral_ld50_mg_per_kg",
    "rat_oral_chronic_toxicity_loael": "rat_chronic_oral",
    "mrtd": "maximum_tolerated_dose",
    "skin_sensitization": "skin_sensitisation",
    "biodegradability": "biodegradation",
    "fathead_minnow_lc50": "fathead_minnow",
    "fathead_minnow_toxicity": "fathead_minnow",
    "tetrahymena_pyriformis_igc50": "t_pyriformis",
    "tetrahymena_pyriformis_toxicity": "t_pyriformis",
    "crustaceans_ec50": "crustacean",
    "crustaceans_lc50": "crustacean",
    "crustacean_toxicity": "crustacean",
    "honey_bee_toxicity": "honey_bee",
    "avian_toxicity": "avian",
}
PRIMARY_REGISTRY_ENDPOINTS = {
    "dili",
    "hepatotoxicity",
    "hepatotoxicity_i",
    "hepatotoxicity_ii",
    "human_hepatotoxicity",
    "herg",
    "herg_i",
    "herg_ii",
    "herg_iii",
    "herg_inhibitor",
    "herg_inhibitor_10_um",
    "ames",
    "ames_mutagenicity",
    "carcinogenicity",
    "carcinogenesis",
}
ECOTOX_REGISTRY_CATEGORIES = {"environmental_toxicity"}
SECONDARY_REGISTRY_CATEGORIES = {
    "basic_general_toxicity",
    "organ_toxicity",
    "clinical_toxicity",
    "pathway_toxicity",
    "admetlab_unique",
    "toxcsm_unique",
    "protox_unique",
    "cell_line_toxicity",
    "off_target_effects",
}
ECOTOX_REGISTRY_ENDPOINTS = {
    "ecotoxicity",
    "biodegradability",
    "tetrahymena_pyriformis_igc50",
    "tetrahymena_pyriformis_toxicity",
    "crustaceans_ec50",
    "crustaceans_lc50",
    "crustacean_toxicity",
    "fathead_minnow_lc50",
    "fathead_minnow_toxicity",
    "honey_bee_toxicity",
    "avian_toxicity",
    "fish_lc50",
    "algae_ec50",
    "daphnia_magna_lc50",
    "vibrio_fischeri_ibc50",
    "bcf",
}


def _resolve_registry_endpoint(endpoint: str) -> dict[str, Any]:
    """Resolve endpoint metadata from the canonical registry."""
    return resolve_endpoint("", endpoint)


def _registry_metadata(endpoint: str) -> tuple[str, dict[str, Any] | None]:
    resolved = _resolve_registry_endpoint(endpoint)
    canonical_name = str(resolved.get("canonical_name") or endpoint).lower()
    registry_entry = resolved.get("registry_entry")
    if not isinstance(registry_entry, dict):
        registry_entry = None
    return canonical_name, registry_entry


def normalize_endpoint(endpoint: str) -> str:
    """Normalize endpoint IDs before taxonomy lookup."""
    normalized, _registry_entry = _registry_metadata(endpoint)
    return _CANONICAL_TAXONOMY_ANCHORS.get(normalized, normalized)


def is_placeholder(endpoint_result: dict) -> bool:
    """AD-gating: detect placeholder 0.5 defaults with no real tool backing."""
    if not isinstance(endpoint_result, dict):
        return False
    tool_count = endpoint_result.get("tool_count", 0)
    if not isinstance(tool_count, (int, float)) or isinstance(tool_count, bool):
        tool_count = 0
    mean_score = endpoint_result.get("mean_score")
    if not isinstance(mean_score, (int, float)) or isinstance(mean_score, bool):
        return False
    return tool_count <= 1 and abs(float(mean_score) - 0.5) < 1e-6


def get_endpoint_weight(endpoint: str) -> float:
    normalized = normalize_endpoint(endpoint)
    if normalized in ENDPOINT_CLASS_WEIGHTS:
        return ENDPOINT_CLASS_WEIGHTS[normalized]
    return CLASS_WEIGHTS[classify_endpoint(endpoint)]


def get_source_weight(tool_count: int) -> float:
    if tool_count >= 3:
        return 1.0
    if tool_count == 2:
        return 0.8
    if tool_count == 1:
        return 0.6
    return 0.0


def classify_endpoint(endpoint: str) -> str:
    """Return 'primary', 'secondary_human', 'ecotox', or 'unknown'."""
    normalized = normalize_endpoint(endpoint)
    if normalized in PRIMARY_ENDPOINTS:
        return "primary"
    if normalized in SECONDARY_HUMAN_ENDPOINTS:
        return "secondary_human"
    if normalized in ECOTOX_ENDPOINTS:
        return "ecotox"

    canonical_name, registry_entry = _registry_metadata(endpoint)
    category = ""
    if registry_entry is not None:
        category = str(registry_entry.get("category") or "")
    if canonical_name in PRIMARY_REGISTRY_ENDPOINTS or canonical_name.startswith("ames_"):
        return "primary"
    if canonical_name in ECOTOX_REGISTRY_ENDPOINTS or category in ECOTOX_REGISTRY_CATEGORIES:
        return "ecotox"
    if category in SECONDARY_REGISTRY_CATEGORIES:
        return "secondary_human"
    return "unknown"


def get_endpoint_metadata(endpoint: str) -> dict[str, Any]:
    """Return display and taxonomy metadata for an endpoint."""
    canonical_name, registry_entry = _registry_metadata(endpoint)
    if registry_entry is not None:
        display_name = registry_entry.get("display_name") or canonical_name
        category = registry_entry.get("category") or "unknown"
    else:
        display_name = canonical_name
        category = "unknown"

    return {
        "endpoint": endpoint,
        "canonical_name": canonical_name,
        "display_name": display_name,
        "category": category,
        "endpoint_class": classify_endpoint(canonical_name),
        "endpoint_weight": get_endpoint_weight(canonical_name),
    }
