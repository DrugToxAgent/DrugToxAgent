import pathlib
import sys
import unittest


PROJECT_ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


class TestToxicityEndpointRegistry(unittest.TestCase):
    def test_official_aliases_resolve_to_granular_canonical_endpoint(self):
        from tools.toxicity_endpoint_registry import resolve_endpoint

        self.assertEqual(
            resolve_endpoint("DeepToxLab", "DILI")["canonical_name"],
            "dili",
        )
        self.assertEqual(
            resolve_endpoint("toxCSM", "liver_injury_i")["canonical_name"],
            "hepatotoxicity_i",
        )
        self.assertTrue(resolve_endpoint("DeepToxLab", "DILI")["merge_enabled"])

    def test_compatibility_aliases_are_still_available(self):
        from tools.toxicity_endpoint_registry import resolve_endpoint

        self.assertEqual(
            resolve_endpoint("", "hepatotoxicity")["canonical_name"],
            "hepatotoxicity",
        )
        self.assertEqual(
            resolve_endpoint("ADMETlab 3.0", "herg")["canonical_name"],
            "herg",
        )
        self.assertEqual(
            resolve_endpoint("", "herg")["canonical_name"],
            "herg",
        )
        self.assertEqual(
            resolve_endpoint("ADMETlab 3.0", "ames")["canonical_name"],
            "ames",
        )
        self.assertEqual(
            resolve_endpoint("", "ames")["canonical_name"],
            "ames",
        )

    def test_unknown_endpoint_remains_tool_specific(self):
        from tools.toxicity_endpoint_registry import resolve_endpoint

        resolved = resolve_endpoint("ProTox-3.0", "tox_targets")
        self.assertEqual(resolved["canonical_name"], "tox_targets")
        self.assertFalse(resolved["merge_enabled"])
        self.assertEqual(resolved["kind"], "tool_specific_prediction")

    def test_official_registry_count_and_total_risk_dimensions_are_locked(self):
        from tools.toxicity_endpoint_registry import (
            STRUCTURAL_ALERT_COUNT,
            count_registry_endpoints,
            count_total_risk_dimensions,
            endpoint_registry_snapshot,
        )

        snapshot = endpoint_registry_snapshot(official_only=True)
        self.assertEqual(len(snapshot), 197)
        self.assertEqual(count_registry_endpoints(official_only=True), 197)
        self.assertEqual(STRUCTURAL_ALERT_COUNT, 9)
        self.assertEqual(count_total_risk_dimensions(), 206)


if __name__ == "__main__":
    unittest.main()
