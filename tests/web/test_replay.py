"""Tests for web.backend.replay case JSON file loader."""
import json
from pathlib import Path
from unittest.mock import patch

import pytest

from web.backend.replay import case_exists, get_case, list_cases


def _make_case(tmp_path: Path, case_id: str, drug_name: str = "Test") -> Path:
    case_data = {
        "meta": {"case_id": case_id, "drug_name": drug_name, "smiles": "CCO"},
        "state": {"run_id": case_id, "smiles": "CCO"},
        "derived": {},
    }
    path = tmp_path / f"{case_id}.json"
    path.write_text(json.dumps(case_data), encoding="utf-8")
    return path


def test_list_cases_empty(tmp_path):
    with patch("web.backend.replay.CASES_DIR", tmp_path):
        cases = list_cases()
    assert cases == []


def test_list_cases_returns_meta_only(tmp_path):
    _make_case(tmp_path, "acetaminophen", "Acetaminophen")
    _make_case(tmp_path, "fostamatinib", "Fostamatinib")

    with patch("web.backend.replay.CASES_DIR", tmp_path):
        cases = list_cases()

    assert len(cases) == 2
    for entry in cases:
        assert "case_id" in entry
        assert "drug_name" in entry
        assert "state" not in entry
        assert "derived" not in entry


def test_get_case_full(tmp_path):
    _make_case(tmp_path, "fostamatinib", "Fostamatinib")

    with patch("web.backend.replay.CASES_DIR", tmp_path):
        case = get_case("fostamatinib")

    assert case["meta"]["drug_name"] == "Fostamatinib"
    assert "state" in case
    assert "derived" in case


def test_get_case_missing_raises(tmp_path):
    with patch("web.backend.replay.CASES_DIR", tmp_path):
        with pytest.raises(FileNotFoundError):
            get_case("nonexistent")


def test_case_exists(tmp_path):
    _make_case(tmp_path, "fostamatinib")

    with patch("web.backend.replay.CASES_DIR", tmp_path):
        assert case_exists("fostamatinib") is True
        assert case_exists("nonexistent") is False
