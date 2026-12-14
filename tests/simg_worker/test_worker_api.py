import threading
from concurrent.futures import ThreadPoolExecutor

from fastapi.testclient import TestClient

from simg_worker.app import create_app
from simg_worker.contract import empty_result


def ready_result(smiles):
    result = empty_result(
        smiles,
        "ready",
        canonical_smiles=smiles,
        runtime={
            "worker_version": "test",
            "device": "cpu",
            "requested_device": "cpu",
            "python": "3.10.20",
            "torch": "2.11.0+cu128",
            "torch_geometric": "2.7.0",
            "pytorch_lightning": "2.5.2",
            "rdkit": "2025.3.5",
        },
        provenance={
            "repository": "https://github.com/gomesgroup/simg",
            "repository_remote": "https://github.com/gomesgroup/simg.git",
            "repository_commit": "8667245c122324fda44af1d4966a770b9da7d947",
            "configured_repository_commit": "8667245c122324fda44af1d4966a770b9da7d947",
            "source_verification": "git_head_clean",
            "lp_checkpoint": {"sha256": "a" * 64},
            "nbo_checkpoint": {"sha256": "b" * 64},
            "geometry_method": "ETKDGv3+MMFF94",
            "conformer_seed": 12648430,
        },
        timing={
            "chemistry_ms": 1.0,
            "inference_ms": 2.0,
            "serialization_ms": 1.0,
            "total_ms": 4.0,
        },
    )
    result["atoms"] = [
        {"atom_index": 0, "symbol": "H", "xyz": [0.0, 0.0, 0.0], "layout": [0.0, 0.0]}
    ]
    return result


class FakeRuntime:
    def __init__(self):
        self.calls = []

    def health(self):
        return {
            "status": "ready",
            "model_loaded": True,
            "device": "cpu",
            "warnings": [],
        }

    def analyze(self, smiles):
        self.calls.append(smiles)
        return ready_result(smiles)


def test_health_reports_persistent_model_readiness():
    runtime = FakeRuntime()
    with TestClient(create_app(lambda: runtime)) as client:
        response = client.get("/health")

    assert response.status_code == 200
    assert response.json()["model_loaded"] is True
    assert response.json()["device"] == "cpu"


def test_analyze_uses_the_lifespan_runtime_instance():
    runtime = FakeRuntime()
    with TestClient(create_app(lambda: runtime)) as client:
        first = client.post("/v1/analyze", json={"smiles": "CCO"})
        second = client.post("/v1/analyze", json={"smiles": "CCN"})

    assert first.json()["status"] == "ready"
    assert second.json()["status"] == "ready"
    assert runtime.calls == ["CCO", "CCN"]


def test_model_startup_failure_keeps_worker_available_for_degraded_contract():
    def fail_to_load():
        raise RuntimeError("checkpoint missing")

    with TestClient(create_app(fail_to_load)) as client:
        health = client.get("/health")
        analysis = client.post("/v1/analyze", json={"smiles": "CCO"})

    assert health.status_code == 503
    assert health.json()["status"] == "error"
    assert analysis.status_code == 200
    assert analysis.json()["status"] == "unavailable"
    assert analysis.json()["errors"][0]["code"] == "model_unavailable"


def test_invalid_request_body_returns_the_simg_contract():
    with TestClient(create_app(FakeRuntime)) as client:
        response = client.post("/v1/analyze", json={"smiles": 123})

    assert response.status_code == 200
    assert response.json()["status"] == "unsupported"
    assert response.json()["errors"][0]["code"] == "invalid_request"


def test_runtime_exception_does_not_escape_the_worker_route():
    class FailingRuntime(FakeRuntime):
        def analyze(self, smiles):
            raise RuntimeError("kernel failed")

    with TestClient(create_app(FailingRuntime)) as client:
        response = client.post("/v1/analyze", json={"smiles": "CCO"})

    assert response.status_code == 200
    assert response.json()["status"] == "error"
    assert response.json()["errors"][0]["code"] == "worker_dispatch_failed"


def test_malformed_runtime_result_is_classified_at_the_http_boundary():
    class MalformedRuntime(FakeRuntime):
        def analyze(self, smiles):
            return {"status": "ready", "nodes": []}

    with TestClient(create_app(MalformedRuntime)) as client:
        response = client.post("/v1/analyze", json={"smiles": "CCO"})

    assert response.status_code == 200
    assert response.json()["status"] == "error"
    assert response.json()["errors"][0]["code"] == "invalid_runtime_contract"


def test_concurrent_request_is_rejected_instead_of_queued_behind_inference():
    class BlockingRuntime(FakeRuntime):
        def __init__(self):
            super().__init__()
            self.started = threading.Event()
            self.release = threading.Event()

        def analyze(self, smiles):
            self.started.set()
            self.release.wait(timeout=2)
            return ready_result(smiles)

    runtime = BlockingRuntime()
    with TestClient(create_app(lambda: runtime)) as client:
        with ThreadPoolExecutor(max_workers=1) as executor:
            first = executor.submit(client.post, "/v1/analyze", json={"smiles": "CCO"})
            assert runtime.started.wait(timeout=1)
            second = client.post("/v1/analyze", json={"smiles": "CCN"})
            runtime.release.set()
            first_response = first.result(timeout=2)

    assert first_response.json()["status"] == "ready"
    assert second.json()["status"] == "unavailable"
    assert second.json()["errors"][0]["code"] == "worker_busy"
