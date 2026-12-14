from __future__ import annotations

import json
import math
from pathlib import Path

import pytest

from tools.solubility_tools import (
    ESOL_FORMULA_VERSION,
    SolubilityConfig,
    predict_admetsar,
    predict_esol,
    predict_solubility_run,
)


class FakeResponse:
    def __init__(self, payload, status_code: int = 200):
        self._payload = payload
        self.status_code = status_code
        self.text = json.dumps(payload)
        self.headers: dict[str, str] = {}

    def json(self):
        return self._payload

    def raise_for_status(self):
        if self.status_code >= 400:
            raise RuntimeError(f"HTTP {self.status_code}")


class FakeSession:
    def __init__(self, *, post_payloads, get_payloads):
        self.post_payloads = list(post_payloads)
        self.get_payloads = list(get_payloads)
        self.posts: list[dict] = []
        self.gets: list[dict] = []

    def post(self, url, **kwargs):
        self.posts.append({"url": url, **kwargs})
        payload = self.post_payloads.pop(0)
        return payload if isinstance(payload, FakeResponse) else FakeResponse(payload)

    def get(self, url, **kwargs):
        self.gets.append({"url": url, **kwargs})
        payload = self.get_payloads.pop(0)
        return payload if isinstance(payload, FakeResponse) else FakeResponse(payload)


def compound_payload(smiles: list[str], *, missing_index: int | None = None):
    keys = [f"compound{i + 1}" for i in range(len(smiles))]
    return {
        "compounds": keys,
        "smis": dict(zip(keys, smiles)),
        "profiles": {
            key: [
                {
                    "property": "Applicability Domain",
                    "value": {"class": "warning", "content": "Warning"},
                }
            ]
            for key in keys
        },
        "regressions": {
            key: (
                []
                if index == missing_index
                else [{"property": "Water solubility", "unit": "logS", "value": -1.0 - index}]
            )
            for index, key in enumerate(keys)
        },
    }


def config(tmp_path: Path, **overrides) -> SolubilityConfig:
    values = {
        "raw_response_cache_dir": str(tmp_path / "cache"),
        "poll_interval_seconds": 0,
        "poll_max_attempts": 3,
        "max_retries": 1,
    }
    values.update(overrides)
    return SolubilityConfig(**values)


def test_admetsar_batches_at_twenty_and_preserves_contract_audit(tmp_path: Path):
    smiles = ["C" * (index + 1) for index in range(21)]
    session = FakeSession(
        post_payloads=[{"result": "task-1"}, {"result": "task-2"}],
        get_payloads=[
            True,
            compound_payload(smiles[:20]),
            True,
            compound_payload(smiles[20:]),
        ],
    )

    result = predict_admetsar(smiles, config=config(tmp_path), session=session)

    assert [len(call["json"]["smis"]) for call in session.posts] == [20, 1]
    assert all(call["json"]["endpoints"] == ["ws"] for call in session.posts)
    assert [batch["task_id"] for batch in result["batches"]] == ["task-1", "task-2"]
    assert len(result["records"]) == 21
    first = result["records"][0]
    assert first["raw_property"] == "Water solubility"
    assert first["raw_unit"] == "logS"
    assert first["raw_value"] == -1.0
    assert first["applicability_domain"] == {"class": "warning", "content": "Warning"}
    assert first["confidence"] == "not_provided"
    assert Path(first["raw_response_ref"]).exists()


@pytest.mark.parametrize(
    "regression",
    [
        [],
        [{"property": "Water solubility", "unit": "mg/L", "value": -1.0}],
        [{"property": "Water solubility", "unit": "logS", "value": "nan"}],
        [
            {"property": "Water solubility", "unit": "logS", "value": -1.0},
            {"property": "Water solubility", "unit": "logS", "value": -1.1},
        ],
    ],
)
def test_admetsar_rejects_missing_wrong_unit_nonfinite_or_nonunique_values(
    tmp_path: Path,
    regression,
):
    payload = compound_payload(["CCO"])
    payload["regressions"]["compound1"] = regression
    session = FakeSession(
        post_payloads=[{"result": "bad-contract"}],
        get_payloads=[True, payload],
    )

    result = predict_admetsar(["CCO"], config=config(tmp_path), session=session)

    assert result["status"] == "failed"
    assert result["records"] == []
    assert result["failure_reason"].startswith("admetsar_contract_invalid")


def test_admetsar_polling_is_bounded(tmp_path: Path):
    session = FakeSession(
        post_payloads=[{"result": "slow-task"}],
        get_payloads=[False, False, False],
    )

    result = predict_admetsar(
        ["CCO"],
        config=config(tmp_path, poll_max_attempts=3),
        session=session,
    )

    assert result["status"] == "failed"
    assert result["failure_reason"] == "admetsar_poll_limit_exceeded"
    assert len(session.gets) == 3


def test_admetsar_retries_transient_http_failure_with_finite_bound(tmp_path: Path):
    session = FakeSession(
        post_payloads=[FakeResponse({"error": "busy"}, status_code=503), {"result": "retry-task"}],
        get_payloads=[True, compound_payload(["CCO"])],
    )

    result = predict_admetsar(
        ["CCO"],
        config=config(tmp_path, max_retries=2, retry_backoff_seconds=0),
        session=session,
    )

    assert result["status"] == "complete"
    assert len(session.posts) == 2
    assert [attempt["status_code"] for attempt in result["request_attempts"][:2]] == [
        503,
        200,
    ]
    assert all(Path(attempt["raw_response_ref"]).exists() for attempt in result["request_attempts"])


def test_admetsar_records_every_failed_http_attempt_and_raw_body(tmp_path: Path):
    session = FakeSession(
        post_payloads=[
            FakeResponse({"error": "busy-1"}, status_code=503),
            FakeResponse({"error": "busy-2"}, status_code=503),
        ],
        get_payloads=[],
    )

    result = predict_admetsar(
        ["CCO"],
        config=config(tmp_path, max_retries=2, retry_backoff_seconds=0),
        session=session,
    )

    assert result["status"] == "failed"
    assert len(result["request_attempts"]) == 2
    for index, attempt in enumerate(result["request_attempts"], start=1):
        assert attempt["method"] == "POST"
        assert attempt["attempt"] == index
        assert attempt["status_code"] == 503
        assert attempt["accessed_at"]
        assert attempt["response_headers"] == {}
        raw = json.loads(Path(attempt["raw_response_ref"]).read_text(encoding="utf-8"))
        assert raw["response_body"] == {"error": f"busy-{index}"}


def test_admetsar_reuses_request_cache_without_http(tmp_path: Path):
    first_session = FakeSession(
        post_payloads=[{"result": "cached-task"}],
        get_payloads=[True, compound_payload(["CCO", "CCN"])],
    )
    first = predict_admetsar(
        ["CCO", "CCN"],
        config=config(tmp_path),
        session=first_session,
    )
    second_session = FakeSession(post_payloads=[], get_payloads=[])

    second = predict_admetsar(
        ["CCO", "CCN"],
        config=config(tmp_path),
        session=second_session,
    )

    assert first["records"] == second["records"]
    assert second["cache_hit"] is True
    assert second_session.posts == []
    assert second_session.gets == []


def test_admetsar_preserves_returned_status_confidence_warning_and_raw_records(tmp_path: Path):
    payload = compound_payload(["CCO"])
    payload["regressions"]["compound1"][0].update(
        {"status": "estimated", "confidence": 0.73, "warning": "provider warning"}
    )
    session = FakeSession(
        post_payloads=[{"result": "metadata-task"}],
        get_payloads=[True, payload],
    )

    result = predict_admetsar(["CCO"], config=config(tmp_path), session=session)

    record = result["records"][0]
    assert record["source_status"] == "estimated"
    assert record["confidence"] == 0.73
    assert record["warning"] == "provider warning"
    assert record["raw_regression_record"]["confidence"] == 0.73
    assert record["raw_profile_records"] == payload["profiles"]["compound1"]


def test_corrupt_admetsar_cache_triggers_whole_run_esol_fallback(tmp_path: Path):
    first_session = FakeSession(
        post_payloads=[{"result": "cache-to-corrupt"}],
        get_payloads=[True, compound_payload(["CCO", "CCN"])],
    )
    predict_admetsar(["CCO", "CCN"], config=config(tmp_path), session=first_session)
    cache_path = next((tmp_path / "cache" / "requests").glob("*.json"))
    cache_path.write_text("{truncated", encoding="utf-8")

    result = predict_solubility_run(
        parent_smiles="CCO",
        candidate_smiles={"candidate-a": "CCN"},
        enabled=True,
        config=config(tmp_path),
        session=FakeSession(post_payloads=[], get_payloads=[]),
    )

    assert result["status"] == "complete"
    assert result["actual_provider"] == "rdkit_esol"
    assert result["fallback_reason"].startswith("admetsar_cache_invalid")
    assert result["parent"]["provider"] == "rdkit_esol"
    assert result["candidates"]["candidate-a"]["provider"] == "rdkit_esol"


def test_esol_uses_frozen_rdkit_descriptor_formula():
    record = predict_esol("CCO")
    descriptors = record["descriptors"]
    expected = (
        0.26121066137801696
        - 0.7416739523408995 * descriptors["MolLogP"]
        - 0.0066138847738667125 * descriptors["MolWt"]
        + 0.003451545565957996 * descriptors["NumRotatableBonds"]
        - 0.42624840441316975 * descriptors["aromatic_proportion"]
    )

    assert record["formula_version"] == ESOL_FORMULA_VERSION
    assert record["raw_unit"] == "logS"
    assert math.isclose(record["logS"], expected, rel_tol=0, abs_tol=1e-12)


def test_partial_admetsar_result_recomputes_parent_and_every_candidate_with_esol(
    tmp_path: Path,
):
    session = FakeSession(
        post_payloads=[{"result": "partial-task"}],
        get_payloads=[True, compound_payload(["CCO", "CCN", "CCC"], missing_index=1)],
    )

    result = predict_solubility_run(
        parent_smiles="CCO",
        candidate_smiles={"candidate-a": "CCN", "candidate-b": "CCC"},
        enabled=True,
        config=config(tmp_path),
        session=session,
    )

    assert result["status"] == "complete"
    assert result["actual_provider"] == "rdkit_esol"
    assert result["fallback_occurred"] is True
    assert result["fallback_reason"].startswith("admetsar_contract_invalid")
    assert result["provider_attempts"]["admetsar2"]["task_ids"] == ["partial-task"]
    assert set(result["candidates"]) == {"candidate-a", "candidate-b"}
    assert all(row["provider"] == "rdkit_esol" for row in result["candidates"].values())
    assert result["parent"]["provider"] == "rdkit_esol"
    assert result["candidates"]["candidate-a"]["delta_logS"] == pytest.approx(
        result["candidates"]["candidate-a"]["candidate_logS"]
        - result["parent"]["parent_logS"]
    )


def test_dual_provider_failure_marks_ranking_incomplete_without_neutral_values(
    tmp_path: Path,
):
    session = FakeSession(
        post_payloads=[{"result": "bad-task"}],
        get_payloads=[True, compound_payload(["CCO", "not-a-smiles"], missing_index=1)],
    )

    result = predict_solubility_run(
        parent_smiles="CCO",
        candidate_smiles={"candidate-a": "not-a-smiles"},
        enabled=True,
        config=config(tmp_path),
        session=session,
    )

    assert result["status"] == "incomplete"
    assert result["actual_provider"] == "rdkit_esol"
    assert result["candidates"] == {}
    assert result["missing_subject_ids"] == ["candidate-a"]
    assert "neutral" not in json.dumps(result).lower()


def test_disabled_run_does_not_call_a_provider(tmp_path: Path):
    session = FakeSession(post_payloads=[], get_payloads=[])

    result = predict_solubility_run(
        parent_smiles="CCO",
        candidate_smiles={"candidate-a": "CCN"},
        enabled=False,
        config=config(tmp_path),
        session=session,
    )

    assert result == {
        "enabled": False,
        "status": "disabled",
        "status_statement": "not enabled, not calculated, not used in ranking",
        "status_statement_zh": "未启用、未计算、未参与排序",
        "requested_provider": "admetsar2",
        "actual_provider": None,
        "fallback_occurred": False,
        "fallback_reason": None,
        "parent": None,
        "candidates": {},
        "provider_attempts": {},
        "missing_subject_ids": [],
    }
    assert session.posts == []
    assert session.gets == []
