from __future__ import annotations

import json
from pathlib import Path

import pytest

from tools.admetopt_client import (
    ADMEToptConfig,
    ADMEToptError,
    build_admetopt_request_hash,
    discover_scaffolds,
    download_admetopt_job,
    load_manual_import_artifact,
    normalize_admetopt_result,
    poll_admetopt_job,
    submit_admetopt_job,
)


class _FakeResponse:
    def __init__(self, payload, status_code: int = 200, headers: dict | None = None):
        self._payload = payload
        self.status_code = status_code
        self.text = payload if isinstance(payload, str) else json.dumps(payload)
        self.headers = dict(headers or {})

    def raise_for_status(self):
        if self.status_code >= 400:
            raise RuntimeError(f"http_error:{self.status_code}")

    def json(self):
        if isinstance(self._payload, str):
            raise ValueError("not_json")
        return self._payload


class _FakeSession:
    def __init__(self, get_payloads=None, post_payloads=None):
        self.get_payloads = list(get_payloads or [])
        self.post_payloads = list(post_payloads or [])
        self.get_calls = []
        self.post_calls = []
        self.headers = {}

    def get(self, url, params=None, timeout=None):
        self.get_calls.append({"url": url, "params": params, "timeout": timeout})
        payload = self.get_payloads.pop(0)
        return _FakeResponse(payload)

    def post(self, url, data=None, json=None, timeout=None):
        self.post_calls.append({"url": url, "data": data, "json": json, "timeout": timeout})
        payload = self.post_payloads.pop(0)
        return _FakeResponse(payload)


def _sample_discovery_payload():
    return {
        "error": None,
        "result": {
            "ad": {"bbb": True, "hia": True},
            "cmps": [
                {
                    "id": [4, 5, 6, 7, 8, 9],
                    "smi": "[*]c1ccccc1[*]",
                    "cmp_svg": "<svg />",
                    "sca_svg": "<svg />",
                    "sca_svg_small": "<svg />",
                },
                {
                    "id": [1, 2, 3],
                    "smi": "[*]C1CCCCC1[*]",
                    "cmp_svg": "<svg />",
                    "sca_svg": "<svg />",
                    "sca_svg_small": "<svg />",
                },
            ],
            "p_mw": "46.07",
            "p_alogp": "1.31",
            "p_hba": 1,
            "p_hbd": 1,
            "p_rb": 0,
            "p_logs": "-0.10",
        },
    }


def _sample_completed_payload():
    return {
        "rec_sca": [
            {
                "id": [1, 2, 3],
                "smi": "CCN",
                "sca": "[*]c1ccccc1[*]",
                "qed": 0.64,
                "sa": 3.1,
            },
            {
                "id": [4, 5, 6],
                "smi": "CCC",
                "sca": "[*]C1CCCCC1[*]",
                "qed": 0.51,
                "sa": 2.8,
            },
        ],
    }


def test_request_hash_is_stable_across_key_order():
    left = {"query_mol": "CCO", "query_prop": {"hia": "positive", "tox": "non-toxic"}}
    right = {"query_prop": {"tox": "non-toxic", "hia": "positive"}, "query_mol": "CCO"}
    assert build_admetopt_request_hash(left) == build_admetopt_request_hash(right)


def test_manual_import_artifact_preserves_hash_and_payload(tmp_path: Path):
    payload = _sample_completed_payload()
    artifact = tmp_path / "admetopt_download.json"
    artifact.write_text(json.dumps(payload), encoding="utf-8")

    loaded = load_manual_import_artifact(artifact)

    assert loaded["source_mode"] == "manual_import"
    assert loaded["job_id"] is None
    assert loaded["artifact_path"] == str(artifact)
    assert loaded["artifact_sha256"]
    assert loaded["payload"]["rec_sca"]


def test_submit_requires_explicit_authorization():
    session = _FakeSession(post_payloads=[{"job_id": "job-123"}])
    config = ADMEToptConfig(mode="experimental_http", allow_external_submission=False)

    with pytest.raises(ADMEToptError, match="submission_not_authorized"):
        submit_admetopt_job(
            "CCO",
            "c1ccccc1",
            {"hia": "positive"},
            {},
            config=config,
            session=session,
        )


def test_submit_builds_expected_payload_when_authorized():
    session = _FakeSession(post_payloads=[{"result": "job-123"}])
    config = ADMEToptConfig(mode="experimental_http", allow_external_submission=True)

    result = submit_admetopt_job(
        "CCO",
        "[*]c1ccccc1[*]",
        {"hia": "positive"},
        {"beam_size": 8},
        config=config,
        session=session,
        discovery_result={
            "scaffolds": ["[*]c1ccccc1[*]"],
            "entries": [{"smi": "[*]c1ccccc1[*]", "id": [1, 2, 3]}],
        },
    )

    assert result["job_id"] == "job-123"
    assert result["request_hash"]
    assert session.post_calls[0]["json"]["query_mol"]["smi"] == "CCO"
    assert session.post_calls[0]["json"]["query_mol"]["sca"] == "[*]c1ccccc1[*]"
    assert session.post_calls[0]["json"]["query_mol"]["id"] == [1, 2, 3]
    assert session.post_calls[0]["json"]["query_prop"] == {"hia": "positive"}
    assert session.post_calls[0]["json"]["opt"] == {"beam_size": 8}


def test_discover_scaffolds_reads_observed_response_shape():
    session = _FakeSession(get_payloads=[_sample_discovery_payload()])
    config = ADMEToptConfig(mode="experimental_http", allow_external_submission=True)

    result = discover_scaffolds("CCO", config=config, session=session)

    assert result["scaffolds"] == ["[*]c1ccccc1[*]", "[*]C1CCCCC1[*]"]
    assert result["properties"]["p_mw"] == "46.07"
    assert result["entries"][0]["id"] == [4, 5, 6, 7, 8, 9]


def test_discovery_uses_short_request_timeout_without_shortening_job_window(tmp_path):
    fake = _FakeSession(get_payloads=[_sample_discovery_payload()])
    config = ADMEToptConfig(
        timeout_seconds=180,
        request_timeout_seconds=12,
        raw_response_cache_dir=tmp_path,
    )

    discover_scaffolds("CCO", config=config, session=fake)

    assert fake.get_calls[0]["timeout"] == 12
    assert config.timeout_seconds == 180


def test_poll_job_returns_completed_payload_without_recreating_job():
    session = _FakeSession(get_payloads=[
        "",
        _sample_completed_payload(),
    ])
    config = ADMEToptConfig(mode="experimental_http", allow_external_submission=True, poll_interval_seconds=0.0)

    result = poll_admetopt_job("job-123", config=config, session=session, sleep_fn=lambda _: None)

    assert result["job_id"] == "job-123"
    assert result["status"] == "completed"
    assert len(result["rec_sca"]) == 2
    assert session.get_calls[0]["params"]["r"] == "job-123"
    assert session.get_calls[1]["params"]["r"] == "job-123"


def test_download_job_captures_raw_payload():
    session = _FakeSession(get_payloads=[",smi,qed,sa,sca\n0,CCN,0.64,3.1,[*]c1ccccc1[*]\n"])
    config = ADMEToptConfig(mode="experimental_http", allow_external_submission=True)

    result = download_admetopt_job("job-123", config=config, session=session)

    assert result["job_id"] == "job-123"
    assert "CCN" in result["payload_text"]
    assert session.get_calls[0]["params"] == {"r": "job-123", "download": "true"}


def test_normalize_result_builds_candidates_and_provenance():
    payload = _sample_completed_payload()
    normalized = normalize_admetopt_result(
        raw_result=payload,
        parent_smiles="CCO",
        selected_scaffold="c1ccccc1",
        source_mode="manual_import",
        source_artifact_id="artifact-123",
        request_payload={"query_mol": "CCO", "query_prop": {"hia": "positive"}},
        protected_substructures=["CC"],
        protected_scaffold_source="parent_murcko_minus_replaceable_region",
    )

    assert normalized["optimization_run_id"]
    assert len(normalized["candidates"]) == 2
    assert normalized["candidates"][0]["candidate_id"]
    assert normalized["candidates"][0]["source_mode"] == "manual_import"
    assert normalized["candidates"][0]["replaceable_scaffold"] == "c1ccccc1"
    assert normalized["candidates"][0]["provenance"]["request_hash"]
    assert normalized["candidates"][0]["admetopt_metadata"]["smi"] == "CCN"


def test_manual_import_and_http_download_preserve_normalization_parity():
    payload = _sample_completed_payload()
    manual = normalize_admetopt_result(
        raw_result=payload,
        parent_smiles="CCO",
        selected_scaffold="c1ccccc1",
        source_mode="manual_import",
        source_artifact_id="artifact-123",
        request_payload={"query_mol": "CCO"},
    )
    http = normalize_admetopt_result(
        raw_result=payload,
        parent_smiles="CCO",
        selected_scaffold="c1ccccc1",
        source_mode="experimental_http",
        source_artifact_id="job-123",
        request_payload={"query_mol": "CCO"},
    )

    assert [item["canonical_smiles"] for item in manual["candidates"]] == [
        item["canonical_smiles"] for item in http["candidates"]
    ]
    assert manual["optimization_run_id"] != http["optimization_run_id"]


def test_manual_import_artifact_supports_download_csv(tmp_path: Path):
    artifact = tmp_path / "admetopt_download.csv"
    artifact.write_text(",smi,qed,sa,sca\n0,CCN,0.64,3.1,[*]c1ccccc1[*]\n", encoding="utf-8")

    loaded = load_manual_import_artifact(artifact)

    assert loaded["source_mode"] == "manual_import"
    assert "CCN" in loaded["payload"]


def test_normalize_result_rejects_empty_batches():
    with pytest.raises(ADMEToptError, match="no_candidates"):
        normalize_admetopt_result(
            raw_result={"job_id": "job-123", "status": "completed", "rec_sca": []},
            parent_smiles="CCO",
            selected_scaffold="c1ccccc1",
            source_mode="manual_import",
            source_artifact_id="artifact-123",
            request_payload={"query_mol": "CCO"},
        )
