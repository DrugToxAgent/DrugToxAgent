"""
Structure alert -> endpoint mapping policy tests.

Covers:
  - tools/structure_alert_policy: label resolution, fallbacks, identity, switch
  - agents.structure_agent._to_toxicophore_matches: mapped labeling output
  - agents.consensus_agent: mapped alerts trigger conflicts (integration)
"""

import unittest

from tools.structure_alert_policy import (
    DISABLED,
    endpoints_for_pattern,
    labels_for_pattern,
    load_policy,
    policy_identity,
)
from agents.structure_agent import _to_toxicophore_matches
from agents.consensus_agent import _extract_structure_risks, detect_conflicts


class TestPolicyLoading(unittest.TestCase):
    def test_policy_loads_with_mappings(self):
        policy = load_policy()
        self.assertIsInstance(policy, dict)
        mappings = policy.get("mappings") or {}
        self.assertIn("brenk_nitro_aromatic", mappings)

    def test_policy_identity_has_hash(self):
        identity = policy_identity()
        self.assertTrue(identity["policy_id"])
        self.assertEqual(len(identity["policy_sha256"]), 64)
        self.assertEqual(identity["disabled"], DISABLED)

    def test_known_pattern_resolves(self):
        self.assertEqual(labels_for_pattern("brenk_nitro_aromatic"), ("ames", "high"))
        self.assertEqual(labels_for_pattern("brenk_organophosphorothioate"), ("neurotoxicity", "high"))
        self.assertEqual(labels_for_pattern("brenk_hydrazine"), ("dili", "moderate"))

    def test_unmapped_pattern_falls_back_to_legacy(self):
        # Deliberately unmapped false-positive-prone SMARTS.
        self.assertEqual(labels_for_pattern("brenk_nitroso"), ("unknown", "low"))
        self.assertEqual(labels_for_pattern("brenk_aniline"), ("unknown", "low"))

    def test_unknown_pattern_falls_back_to_legacy(self):
        self.assertEqual(labels_for_pattern("no_such_pattern"), ("unknown", "low"))

    def test_multi_endpoint_pattern_returns_all_pairs(self):
        pairs = endpoints_for_pattern("surechembl_nitrosamine")
        self.assertEqual(
            pairs,
            [
                {"endpoint": "ames", "severity": "high"},
                {"endpoint": "carcinogenicity", "severity": "high"},
            ],
        )

    def test_unmapped_pattern_has_no_endpoint_pairs(self):
        self.assertEqual(endpoints_for_pattern("brenk_azo"), [])

    def test_all_mapped_endpoints_exist_in_registry_namespace(self):
        from utils.endpoint_taxonomy import normalize_endpoint

        for name, entry in (load_policy().get("mappings") or {}).items():
            for pair in entry.get("endpoints") or []:
                # Every mapped endpoint must resolve through the taxonomy so
                # the consensus join works; unknown resolutions (the literal
                # "unknown" legacy label) are not allowed here.
                normalized = normalize_endpoint(str(pair["endpoint"]))
                self.assertNotEqual(
                    normalized, "unknown",
                    f"{name} maps to unresolvable endpoint {pair['endpoint']!r}",
                )


class TestToxicophoreMatches(unittest.TestCase):
    def _matches(self, smiles):
        from tools.structure_tools import match_smarts_patterns

        return match_smarts_patterns(smiles)

    def test_nitrobenzene_gets_ames_high_label(self):
        toxicophores = _to_toxicophore_matches(self._matches("O=[N+]([O-])c1ccccc1"))
        by_name = {t["name"]: t for t in toxicophores}
        self.assertEqual(by_name["brenk_nitro_aromatic"]["toxicity_type"], "ames")
        self.assertEqual(by_name["brenk_nitro_aromatic"]["severity"], "high")
        # False-positive-prone SMARTS stay legacy-labeled even when they fire.
        self.assertEqual(by_name["brenk_nitroso"]["toxicity_type"], "unknown")
        self.assertEqual(by_name["brenk_nitroso"]["severity"], "low")

    def test_unmatched_patterns_produce_no_entries(self):
        toxicophores = _to_toxicophore_matches(self._matches("CC(C)Cc1ccc(cc1)C(C)C(=O)O"))
        self.assertEqual(toxicophores, [])

    def test_multi_endpoint_pattern_emits_one_entry_per_endpoint(self):
        toxicophores = _to_toxicophore_matches(self._matches("CN(N=O)C"))
        nitrosamine = [t for t in toxicophores if t["name"] == "surechembl_nitrosamine"]
        self.assertEqual(len(nitrosamine), 2)
        self.assertEqual({t["toxicity_type"] for t in nitrosamine}, {"ames", "carcinogenicity"})

    def test_atom_indices_preserved(self):
        toxicophores = _to_toxicophore_matches(self._matches("C1CO1"))
        epoxide = [t for t in toxicophores if t["name"] == "brenk_epoxide"]
        self.assertEqual(len(epoxide), 1)
        self.assertTrue(epoxide[0]["atom_indices"])


class TestConsensusIntegration(unittest.TestCase):
    """Mapped alerts participate in conflict detection; legacy labels stay inert."""

    def test_extract_structure_risks_uses_mapped_labels(self):
        state = {
            "structure_features": {
                "toxicophores": [
                    {"name": "brenk_nitro_aromatic", "toxicity_type": "ames", "severity": "high"}
                ]
            }
        }
        self.assertEqual(_extract_structure_risks(state), {"ames": "high"})

    def test_legacy_unknown_labels_stay_inert(self):
        state = {
            "structure_features": {
                "toxicophores": [
                    {"name": "brenk_nitroso", "toxicity_type": "unknown", "severity": "low"}
                ]
            }
        }
        self.assertEqual(_extract_structure_risks(state), {"unknown": "low"})

    def test_mapped_alert_triggers_conflict_with_tool_votes(self):
        matches = self._nitro_matches()
        state = {
            "structure_features": {"toxicophores": _to_toxicophore_matches(matches)},
            "aggregated_predictions": {"ames": {"mean_score": 0.05}},
        }
        conflicts = detect_conflicts(state)
        self.assertEqual([c["endpoint"] for c in conflicts], ["ames"])

    def test_mapped_alert_agreeing_with_tools_yields_no_conflict(self):
        matches = self._nitro_matches()
        state = {
            "structure_features": {"toxicophores": _to_toxicophore_matches(matches)},
            "aggregated_predictions": {"ames": {"mean_score": 0.9}},
        }
        self.assertEqual(detect_conflicts(state), [])

    def test_one_level_gap_is_not_a_conflict(self):
        # structure high vs toxicity moderate is a 1-level gap: no debate.
        matches = self._nitro_matches()
        state = {
            "structure_features": {"toxicophores": _to_toxicophore_matches(matches)},
            "aggregated_predictions": {"ames": {"mean_score": 0.35}},
        }
        self.assertEqual(detect_conflicts(state), [])

    @staticmethod
    def _nitro_matches():
        from tools.structure_tools import match_smarts_patterns

        return match_smarts_patterns("O=[N+]([O-])c1ccccc1")


if __name__ == "__main__":
    unittest.main()
