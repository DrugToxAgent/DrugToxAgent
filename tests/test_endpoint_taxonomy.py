import pathlib
import sys

from tools.toxicity_endpoint_registry import endpoint_registry_snapshot

PROJECT_ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from utils.endpoint_taxonomy import (
    DEFAULT_WEIGHT,
    PRIMARY_ENDPOINTS,
    classify_endpoint,
    get_endpoint_metadata,
    get_endpoint_weight,
    get_source_weight,
    is_placeholder,
)


def test_primary_endpoint_weight():
    assert get_endpoint_weight("hepatotoxicity") == 3.0


def test_primary_endpoint_weight_is_case_insensitive():
    assert get_endpoint_weight("hERG") == 3.0


def test_secondary_endpoint_weight():
    assert get_endpoint_weight("skin_sensitisation") == 2.0


def test_eco_endpoint_weight():
    assert get_endpoint_weight("honey_bee") == 1.0


def test_unknown_endpoint_defaults_to_eco_tier():
    assert get_endpoint_weight("new_endpoint") == DEFAULT_WEIGHT


def test_is_placeholder_true_for_single_tool_midpoint():
    assert is_placeholder({"tool_count": 1, "mean_score": 0.5}) is True


def test_is_placeholder_false_for_two_tools():
    assert is_placeholder({"tool_count": 2, "mean_score": 0.5}) is False


def test_is_placeholder_false_for_non_midpoint():
    assert is_placeholder({"tool_count": 1, "mean_score": 0.51}) is False


def test_is_placeholder_handles_none_and_non_numeric_mean_score():
    assert is_placeholder({"tool_count": 0, "mean_score": None}) is False
    assert is_placeholder({"tool_count": 1, "mean_score": None}) is False
    assert is_placeholder({"tool_count": None, "mean_score": None}) is False
    assert is_placeholder({"tool_count": 1, "mean_score": True}) is False


def test_get_source_weight_boundaries():
    assert get_source_weight(0) == 0.0
    assert get_source_weight(1) == 0.6
    assert get_source_weight(2) == 0.8
    assert get_source_weight(3) == 1.0
    assert get_source_weight(4) == 1.0


def test_classify_primary_endpoint():
    assert classify_endpoint("hepatotoxicity") == "primary"


def test_classify_secondary_human_endpoint():
    assert classify_endpoint("micronucleus") == "secondary_human"


def test_classify_ecotox_endpoint():
    assert classify_endpoint("honey_bee") == "ecotox"


def test_classify_alias_endpoint():
    assert classify_endpoint("DILI") == "primary"


def test_classify_unknown_endpoint():
    assert classify_endpoint("novel_endpoint") == "unknown"


def test_primary_endpoints_remain_confidence_anchors_only():
    assert PRIMARY_ENDPOINTS == {"hepatotoxicity", "herg", "ames"}


def test_resolver_only_aliases_classify_to_expected_tiers():
    cases = {
        "Hepatotoxicity I": "primary",
        "rat oral acute toxicity ld50": "secondary_human",
        "fathead minnow lc50": "ecotox",
    }
    for endpoint, expected in cases.items():
        assert classify_endpoint(endpoint) == expected


def test_resolver_only_aliases_get_expected_weights():
    cases = {
        "Hepatotoxicity I": 3.0,
        "rat oral acute toxicity ld50": 2.0,
        "fathead minnow lc50": 1.0,
    }
    for endpoint, expected in cases.items():
        assert get_endpoint_weight(endpoint) == expected


def test_registry_category_classification_for_representative_endpoints():
    cases = {
        "carcinogenicity": "primary",
        "nephrotoxicity": "secondary_human",
        "nr_ahr": "secondary_human",
        "bcf": "ecotox",
    }
    for endpoint, expected in cases.items():
        assert classify_endpoint(endpoint) == expected


def test_registry_category_weight_fallback_for_representative_endpoints():
    cases = {
        "carcinogenicity": 3.0,
        "nephrotoxicity": 2.0,
        "bcf": 1.0,
    }
    for endpoint, expected in cases.items():
        assert get_endpoint_weight(endpoint) == expected


def test_official_registry_endpoints_have_taxonomy_classes():
    snapshot = endpoint_registry_snapshot(official_only=True)

    unknown = [
        endpoint
        for endpoint in snapshot
        if classify_endpoint(endpoint) == "unknown"
    ]

    assert unknown == []


def test_registry_variants_classify_to_expected_tiers():
    cases = {
        "hepatotoxicity_i": "primary",
        "herg_i": "primary",
        "ames_mutagenicity": "primary",
        "rat_oral_acute_toxicity_ld50": "secondary_human",
        "ecotoxicity": "ecotox",
        "fathead_minnow_lc50": "ecotox",
    }
    for endpoint, expected in cases.items():
        assert classify_endpoint(endpoint) == expected


def test_registry_variants_get_expected_weights():
    cases = {
        "hepatotoxicity_i": 3.0,
        "herg_i": 3.0,
        "ames_mutagenicity": 3.0,
        "rat_oral_acute_toxicity_ld50": 2.0,
        "ecotoxicity": 1.0,
        "fathead_minnow_lc50": 1.0,
    }
    for endpoint, expected in cases.items():
        assert get_endpoint_weight(endpoint) == expected


def test_endpoint_metadata_uses_registry_entry_when_available():
    metadata = get_endpoint_metadata("hepatotoxicity_i")

    assert metadata["canonical_name"] == "hepatotoxicity_i"
    assert metadata["display_name"] == "Hepatotoxicity I"
    assert metadata["category"] == "organ_toxicity"
    assert metadata["endpoint_class"] == "primary"
    assert metadata["endpoint_weight"] == 3.0


def test_endpoint_metadata_preserves_unknown_endpoint_fallback():
    metadata = get_endpoint_metadata("novel_endpoint")

    assert metadata["canonical_name"] == "novel_endpoint"
    assert metadata["display_name"] == "novel_endpoint"
    assert metadata["category"] == "unknown"
    assert metadata["endpoint_class"] == "unknown"
    assert metadata["endpoint_weight"] == DEFAULT_WEIGHT
