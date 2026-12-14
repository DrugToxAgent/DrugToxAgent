"""
Tests for utils/chemistry_utils.py — SMILES canonicalization and validation.
"""

import pathlib
import sys
import unittest
from unittest.mock import patch

PROJECT_ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from utils.chemistry_utils import canonicalize_smiles, is_valid_smiles


class CanonicalizeSmilesTests(unittest.TestCase):
    def test_canonicalizes_ethanol(self):
        result = canonicalize_smiles("OCC")
        # RDKit canonical ethanol is "CCO"
        self.assertEqual(result, "CCO")

    def test_canonicalizes_benzene(self):
        result = canonicalize_smiles("c1ccccc1")
        self.assertEqual(result, "c1ccccc1")

    def test_returns_empty_on_invalid_smiles(self):
        result = canonicalize_smiles("NOT_A_SMILES")
        self.assertEqual(result, "")

    def test_returns_original_on_empty_string(self):
        result = canonicalize_smiles("")
        self.assertEqual(result, "")

    def test_returns_empty_on_garbage_smiles(self):
        """Totally unparseable input must return empty string, not the garbage."""
        result = canonicalize_smiles("$$$")
        self.assertEqual(result, "")


class IsValidSmilesTests(unittest.TestCase):
    def test_valid_smiles(self):
        self.assertTrue(is_valid_smiles("CCO"))

    def test_valid_complex_smiles(self):
        self.assertTrue(is_valid_smiles("CC(=O)Oc1ccccc1C(=O)O"))  # aspirin

    def test_invalid_smiles(self):
        self.assertFalse(is_valid_smiles("NOT_VALID"))

    def test_empty_smiles_is_invalid(self):
        """Empty string must not be treated as a valid molecule."""
        self.assertFalse(is_valid_smiles(""))

    def test_whitespace_only_is_invalid(self):
        self.assertFalse(is_valid_smiles("   "))

    def test_partial_smiles(self):
        self.assertFalse(is_valid_smiles("C(C"))


# ═══════════════════════════════════════════════════════════════════════
# From test_phase3_bugfixes_e2e.py: C1 canonicalize invalid
# ═══════════════════════════════════════════════════════════════════════

class TestC1CanonicalizeInvalidReturnsEmpty(unittest.TestCase):
    """When RDKit is available and rejects a SMILES, return "" not the original."""

    def test_invalid_smiles_returns_empty(self):
        result = canonicalize_smiles("NOT_A_SMILES")
        self.assertEqual(result, "")

    def test_garbage_smiles_returns_empty(self):
        result = canonicalize_smiles("$$$")
        self.assertEqual(result, "")

    def test_valid_smiles_canonicalizes(self):
        result = canonicalize_smiles("OCC")
        self.assertEqual(result, "CCO")

    def test_empty_still_returns_empty(self):
        result = canonicalize_smiles("")
        self.assertEqual(result, "")

    def test_rdkit_unavailable_returns_original(self):
        """When RDKit cannot be imported, return original as best-effort."""
        with patch.dict("sys.modules", {"rdkit": None, "rdkit.Chem": None}):
            # Force reimport with RDKit blocked
            import importlib
            import utils.chemistry_utils as chem
            importlib.reload(chem)
            result = chem.canonicalize_smiles("OCC")
            self.assertEqual(result, "OCC")
        # Restore
        importlib.reload(chem)


# ═══════════════════════════════════════════════════════════════════════
# From test_systematic_bugfixes_e2e.py: C1 empty SMILES
# ═══════════════════════════════════════════════════════════════════════

class TestC1EmptySmilesRejected(unittest.TestCase):
    """Empty and whitespace-only strings must not pass SMILES validation."""

    def test_empty_string_invalid(self):
        self.assertFalse(is_valid_smiles(""))

    def test_whitespace_only_invalid(self):
        self.assertFalse(is_valid_smiles("   "))

    def test_valid_smiles_still_pass(self):
        self.assertTrue(is_valid_smiles("CCO"))

    def test_canonicalize_empty_returns_empty(self):
        self.assertEqual(canonicalize_smiles(""), "")

    def test_canonicalize_valid_still_works(self):
        self.assertEqual(canonicalize_smiles("OCC"), "CCO")

# ═══════════════════════════════════════════════════════════════════════
# From test_bugfixes_e2e.py: B1, B6, B7
# ═══════════════════════════════════════════════════════════════════════

class TestB1LooksLikeSmilesAromaticChars(unittest.TestCase):
    """Aromatic SMILES must be correctly identified as SMILES."""

    def _import(self):
        from tools.literature_tools import _looks_like_smiles
        return _looks_like_smiles

    def test_benzene_detected(self):
        looks = self._import()
        self.assertTrue(looks("c1ccccc1"))

    def test_toluene_detected(self):
        looks = self._import()
        self.assertTrue(looks("Cc1ccccc1"))

    def test_pyridine_detected(self):
        looks = self._import()
        self.assertTrue(looks("c1ccncc1"))

    def test_thiophene_detected(self):
        looks = self._import()
        self.assertTrue(looks("c1ccsc1"))

    def test_furan_detected(self):
        looks = self._import()
        self.assertTrue(looks("c1ccoc1"))

    def test_imidazole_detected(self):
        looks = self._import()
        self.assertTrue(looks("c1cnc[nH]1"))

    def test_aromatic_phosphorus_detected(self):
        looks = self._import()
        self.assertTrue(looks("c1ccpcc1"))

    def test_aromatic_boron_detected(self):
        looks = self._import()
        self.assertTrue(looks("c1ccbcb1"))

    def test_drug_like_smiles_detected(self):
        """Real-world drug SMILES with mixed aromatic/aliphatic atoms."""
        looks = self._import()
        self.assertTrue(looks("CC(=O)Oc1ccccc1C(=O)O"))  # aspirin

    def test_non_smiles_rejected(self):
        looks = self._import()
        self.assertFalse(looks("aspirin"))


class TestB6NormalizeScoreDirection(unittest.TestCase):
    """Direction label must be 'higher_is_toxic' when higher score = more toxic."""

    def _import(self):
        from agents.toxicity_agent import _normalize_score
        return _normalize_score

    def test_mg_kg_high_ld50_is_low_toxicity(self):
        """LD50=5000 mg/kg -> score~0.0 (low toxicity), direction=higher_is_toxic."""
        norm = self._import()
        score, direction = norm(5000.0, "mg/kg")
        self.assertAlmostEqual(score, 0.0)
        self.assertEqual(direction, "higher_is_toxic")

    def test_mg_kg_low_ld50_is_high_toxicity(self):
        """LD50=50 mg/kg -> score~0.975 (high toxicity), direction=higher_is_toxic."""
        norm = self._import()
        score, direction = norm(50.0, "mg/kg")
        self.assertGreater(score, 0.9)
        self.assertEqual(direction, "higher_is_toxic")

    def test_class_1_is_high_toxicity(self):
        """Toxicity class 1 -> score~1.0 (most toxic), direction=higher_is_toxic."""
        norm = self._import()
        score, direction = norm(1.0, "class")
        self.assertAlmostEqual(score, 1.0)
        self.assertEqual(direction, "higher_is_toxic")

    def test_class_5_is_low_toxicity(self):
        """Toxicity class 5 -> score~0.2 (least toxic), direction=higher_is_toxic."""
        norm = self._import()
        score, direction = norm(5.0, "class")
        self.assertAlmostEqual(score, 0.2)
        self.assertEqual(direction, "higher_is_toxic")

    def test_probability_direction(self):
        """Probability scores must use 'higher_is_toxic'."""
        norm = self._import()
        _, direction = norm(0.8, "probability")
        self.assertEqual(direction, "higher_is_toxic")


if __name__ == "__main__":
    unittest.main()
