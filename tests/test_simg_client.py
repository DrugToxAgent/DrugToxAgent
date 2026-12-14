"""Host-side SIMG* HTTP adapter tests.

These tests do not import Torch, PyG, Lightning, RDKit, or the worker runtime.
"""

from __future__ import annotations

import socket
import threading
import unittest
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from unittest.mock import patch
from urllib.error import URLError

from simg_worker.contract import empty_result


class FakeResponse:
    def __init__(self, payload, status_code=200):
        self.payload = payload
        self.status_code = status_code


class FakeTransport:
    def __init__(self, responses=None, error=None):
        self.responses = list(responses or [])
        self.error = error
        self.calls = []

    def request(self, method, url, *, json_body=None, timeout=0):
        self.calls.append(
            {"method": method, "url": url, "json_body": json_body, "timeout": timeout}
        )
        if self.error is not None:
            raise self.error
        return self.responses.pop(0)


def ready_result(smiles="CCO"):
    result = empty_result(
        smiles,
        "ready",
        canonical_smiles="CCO",
        runtime={
            "device": "cpu",
            "requested_device": "cpu",
            "worker_version": "test",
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
        {"atom_index": 0, "symbol": "O", "xyz": [0.0, 0.0, 0.0], "layout": [0.0, 0.0]}
    ]
    return result


class SimgClientTests(unittest.TestCase):
    def test_ready_response_uses_health_check_and_json_contract(self):
        from tools.simg_client import SimgClient

        transport = FakeTransport(
            [
                FakeResponse({"status": "ready", "model_loaded": True}),
                FakeResponse(ready_result()),
            ]
        )
        client = SimgClient(transport=transport, now=lambda: 10.0)

        result = client.analyze(" CCO ")

        self.assertEqual(result["status"], "ready")
        self.assertEqual(result["canonical_smiles"], "CCO")
        self.assertEqual([call["method"] for call in transport.calls], ["GET", "POST"])
        self.assertEqual(transport.calls[1]["json_body"], {"smiles": "CCO"})

    def test_ready_result_is_cached_and_returned_as_a_copy(self):
        from tools.simg_client import SimgClient

        clock = [10.0]
        transport = FakeTransport(
            [
                FakeResponse({"status": "ready", "model_loaded": True}),
                FakeResponse(ready_result()),
            ]
        )
        client = SimgClient(transport=transport, now=lambda: clock[0], cache_ttl=60)

        first = client.analyze("CCO")
        first["atoms"].clear()
        clock[0] = 20.0
        second = client.analyze("CCO")

        self.assertEqual(len(transport.calls), 2)
        self.assertEqual(len(second["atoms"]), 1)
        self.assertTrue(second["runtime"]["cache"]["hit"])
        self.assertEqual(second["runtime"]["cache"]["age_seconds"], 10.0)

    def test_connection_refusal_degrades_to_unavailable(self):
        from tools.simg_client import SimgClient

        client = SimgClient(transport=FakeTransport(error=URLError("refused")))

        result = client.analyze("CCO")

        self.assertEqual(result["status"], "unavailable")
        self.assertEqual(result["errors"][0]["code"], "worker_unavailable")
        self.assertIn("toxicity report", result["warnings"][0].lower())

    def test_health_timeout_is_classified_as_timeout(self):
        from tools.simg_client import SimgClient

        client = SimgClient(transport=FakeTransport(error=socket.timeout("slow")))

        result = client.analyze("CCO")

        self.assertEqual(result["status"], "timeout")
        self.assertEqual(result["errors"][0]["stage"], "health_check")

    def test_inference_timeout_is_classified_as_timeout(self):
        from tools.simg_client import SimgClient

        class InferenceTimeoutTransport(FakeTransport):
            def request(self, method, url, *, json_body=None, timeout=0):
                if method == "GET":
                    return FakeResponse({"status": "ready", "model_loaded": True})
                raise TimeoutError("inference exceeded deadline")

        result = SimgClient(transport=InferenceTimeoutTransport()).analyze("CCO")

        self.assertEqual(result["status"], "timeout")
        self.assertEqual(result["errors"][0]["stage"], "inference_request")

    def test_unhealthy_worker_degrades_without_posting(self):
        from tools.simg_client import SimgClient

        transport = FakeTransport(
            [FakeResponse({"status": "error", "model_loaded": False, "warnings": ["bad ckpt"]}, 503)]
        )

        result = SimgClient(transport=transport).analyze("CCO")

        self.assertEqual(result["status"], "unavailable")
        self.assertEqual(len(transport.calls), 1)
        self.assertIn("bad ckpt", result["warnings"])

    def test_malformed_worker_contract_becomes_error(self):
        from tools.simg_client import SimgClient

        transport = FakeTransport(
            [
                FakeResponse({"status": "ready", "model_loaded": True}),
                FakeResponse({"status": "ready", "nodes": []}),
            ]
        )

        result = SimgClient(transport=transport).analyze("CCO")

        self.assertEqual(result["status"], "error")
        self.assertEqual(result["errors"][0]["code"], "invalid_worker_contract")

    def test_run_simg_analysis_never_propagates_adapter_failure(self):
        from tools.structure_tools import run_simg_analysis

        with patch("tools.simg_client.get_simg_client") as get_client:
            get_client.return_value.analyze.side_effect = RuntimeError("unexpected")
            result = run_simg_analysis("CCO")

        self.assertEqual(result["status"], "error")
        self.assertIn("unexpected", result["warnings"][0])

    def test_concurrent_inference_requests_are_not_serialized_by_cache_lock(self):
        from tools.simg_client import SimgClient

        class ConcurrentTransport(FakeTransport):
            def __init__(self):
                super().__init__()
                self.started = 0
                self.started_lock = threading.Lock()
                self.both_started = threading.Event()
                self.release = threading.Event()

            def request(self, method, url, *, json_body=None, timeout=0):
                if method == "GET":
                    return FakeResponse({"status": "ready", "model_loaded": True})
                with self.started_lock:
                    self.started += 1
                    if self.started == 2:
                        self.both_started.set()
                self.release.wait(timeout=2)
                return FakeResponse(ready_result(json_body["smiles"]))

        transport = ConcurrentTransport()
        client = SimgClient(transport=transport, now=lambda: 1.0)
        client._health_checked_at = 1.0
        with ThreadPoolExecutor(max_workers=2) as executor:
            first = executor.submit(client.analyze, "CCO")
            second = executor.submit(client.analyze, "CCN")
            both_started = transport.both_started.wait(timeout=0.5)
            transport.release.set()
            first_result = first.result(timeout=2)
            second_result = second.result(timeout=2)

        self.assertTrue(both_started)
        self.assertEqual(first_result["status"], "ready")
        self.assertEqual(second_result["status"], "ready")

    def test_concurrent_failed_health_checks_share_one_probe(self):
        class BlockingFailureTransport(FakeTransport):
            def __init__(self):
                super().__init__()
                self.started = threading.Event()
                self.release = threading.Event()
                self.health_calls = 0
                self.calls_lock = threading.Lock()

            def request(self, method, url, *, json_body=None, timeout=0):
                self.assert_health_request(method)
                with self.calls_lock:
                    self.health_calls += 1
                self.started.set()
                self.release.wait(timeout=2)
                raise socket.timeout("worker health probe timed out")

            @staticmethod
            def assert_health_request(method):
                if method != "GET":
                    raise AssertionError(f"Unexpected request method: {method}")

        from tools.simg_client import SimgClient

        transport = BlockingFailureTransport()
        client = SimgClient(transport=transport, now=lambda: 1.0)
        with ThreadPoolExecutor(max_workers=3) as executor:
            futures = [executor.submit(client.analyze, smiles) for smiles in ("CCO", "CCN", "CCC")]
            self.assertTrue(transport.started.wait(timeout=0.5))
            transport.release.set()
            results = [future.result(timeout=2) for future in futures]

        self.assertEqual(transport.health_calls, 1)
        self.assertEqual([result["status"] for result in results], ["timeout"] * 3)
        self.assertEqual(
            [result["input_smiles"] for result in results],
            ["CCO", "CCN", "CCC"],
        )


if __name__ == "__main__":
    unittest.main()
