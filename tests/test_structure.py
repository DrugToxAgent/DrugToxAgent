"""
Tests for agents/structure_agent.py and tools/structure_tools.py.

Covers:
  - Structure agent error handling (tool call exceptions)
  - MMFF force field null guard
  - simg_analysis key in early return
  - MMFF null handling in prepare_ligand_for_docking
  - Single docking preparation call
"""

import pathlib
import sys
import unittest
from unittest.mock import patch, MagicMock

PROJECT_ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


# ═══════════════════════════════════════════════════════════════════════
# From test_verified_bugfixes.py: H2, H4, M12
# ═══════════════════════════════════════════════════════════════════════

class TestH2StructureAgentErrorHandling(unittest.TestCase):
    """Tool calls in structure_agent_node must not crash the entire agent."""

    @patch("agents.structure_agent.prepare_ligand_for_docking",
           side_effect=RuntimeError("RDKit conformer generation failed"))
    @patch("agents.structure_agent.get_rdkit_features")
    @patch("agents.structure_agent.extract_toxicophores")
    @patch("agents.structure_agent.run_simg_analysis")
    def test_docking_failure_does_not_crash(self, mock_simg, mock_tox, mock_rdkit, mock_dock):
        mock_rdkit.return_value = {
            "valid": True, "canonical_smiles": "CCO",
            "descriptors": {"MW": 46}, "warnings": [],
        }
        mock_tox.return_value = []
        mock_simg.return_value = {"status": "not_configured"}

        from agents.structure_agent import structure_agent_node
        state = {
            "smiles": "CCO",
            "drug_name": "ethanol",
            "target_endpoints": ["DILI"],
            "agent_status": {},
            "rescue": {},
        }
        result = structure_agent_node(state)
        self.assertIsInstance(result, dict)
        self.assertIn("structure_features", result)


class TestH4MMFFNullGuard(unittest.TestCase):
    """prepare_ligand_for_docking must survive MMFF returning None."""

    def test_source_contains_null_guard(self):
        """Verify the ff is None guard exists in the conformer loop."""
        import inspect
        from tools.structure_tools import prepare_ligand_for_docking
        source = inspect.getsource(prepare_ligand_for_docking)
        self.assertIn("if ff is None", source,
                       "MMFF null guard must be present in prepare_ligand_for_docking")

    def test_rdkit_missing_returns_safe_dict(self):
        """When RDKit is unavailable, prepare_ligand_for_docking returns a safe dict."""
        from tools.structure_tools import prepare_ligand_for_docking
        with patch("tools.structure_tools._load_rdkit", return_value=None):
            result = prepare_ligand_for_docking("CCO")
            self.assertIsInstance(result, dict)
            self.assertEqual(result.get("status"), "rdkit_missing")


class TestM12SimgAnalysisKey(unittest.TestCase):
    """Structure agent early return must include simg_analysis in logged payload."""

    def test_source_contains_simg_analysis_in_early_return(self):
        import inspect
        from agents.structure_agent import structure_agent_node
        source = inspect.getsource(structure_agent_node)
        self.assertIn('"simg_analysis"', source,
                       "Early return payload must include simg_analysis key")

    def test_no_smiles_returns_safe_structure_features(self):
        from agents.structure_agent import structure_agent_node
        state = {
            "smiles": "",
            "drug_name": None,
            "target_endpoints": [],
            "agent_status": {},
            "rescue": {},
        }
        result = structure_agent_node(state)
        self.assertIn("structure_features", result)
        sf = result["structure_features"]
        self.assertIn("descriptors", sf)
        self.assertIn("toxicophores", sf)


# ═══════════════════════════════════════════════════════════════════════
# From test_tools_error_handling.py: TestMMFFNullHandling
# ═══════════════════════════════════════════════════════════════════════

class TestMMFFNullHandling(unittest.TestCase):
    """H3: verify that a None result from MMFFGetMoleculeProperties is handled."""

    @patch("tools.structure_tools._load_rdkit")
    def test_mmff_properties_none_returns_graceful_error(self, mock_load):
        from tools.structure_tools import prepare_ligand_for_docking

        chem_mock = MagicMock()
        all_chem_mock = MagicMock()

        mol = MagicMock()
        chem_mock.MolFromSmiles.return_value = mol
        chem_mock.AddHs.return_value = mol
        chem_mock.MolToSmiles.return_value = "CCO"
        chem_mock.RemoveHs.return_value = mol

        all_chem_mock.ETKDGv3.return_value = MagicMock()
        all_chem_mock.EmbedMultipleConfs.return_value = [0, 1, 2]
        all_chem_mock.MMFFGetMoleculeProperties.return_value = None

        mock_load.return_value = {
            "Chem": chem_mock,
            "Descriptors": MagicMock(),
            "rdMolDescriptors": MagicMock(),
            "AllChem": all_chem_mock,
            "rdMolAlign": MagicMock(),
        }

        result = prepare_ligand_for_docking("CCO")

        self.assertFalse(result["docking_ready"])
        self.assertEqual(result["status"], "mmff_parameterization_failed")
        self.assertIn("MMFF parameterization failed", result["warnings"][0])
        self.assertIsInstance(result["warnings"], list)
        self.assertEqual(result["input_smiles"], "CCO")

    @patch("tools.structure_tools._load_rdkit")
    def test_mmff_properties_valid_proceeds_normally(self, mock_load):
        from tools.structure_tools import prepare_ligand_for_docking

        chem_mock = MagicMock()
        all_chem_mock = MagicMock()

        mol = MagicMock()
        chem_mock.MolFromSmiles.return_value = mol
        chem_mock.AddHs.return_value = mol
        chem_mock.MolToSmiles.return_value = "CCO"
        chem_mock.RemoveHs.return_value = mol

        all_chem_mock.ETKDGv3.return_value = MagicMock()
        all_chem_mock.EmbedMultipleConfs.return_value = [0]

        mmff_props = MagicMock()
        all_chem_mock.MMFFGetMoleculeProperties.return_value = mmff_props

        ff_mock = MagicMock()
        ff_mock.CalcEnergy.return_value = 10.5
        all_chem_mock.MMFFGetMoleculeForceField.return_value = ff_mock

        conformer = MagicMock()
        atom = MagicMock()
        atom.GetIdx.return_value = 0
        atom.GetSymbol.return_value = "C"
        position = MagicMock()
        position.x = 0.0
        position.y = 0.0
        position.z = 0.0
        conformer.GetAtomPosition.return_value = position
        mol.GetConformer.return_value = conformer
        mol.GetAtoms.return_value = [atom]

        mock_load.return_value = {
            "Chem": chem_mock,
            "Descriptors": MagicMock(),
            "rdMolDescriptors": MagicMock(),
            "AllChem": all_chem_mock,
            "rdMolAlign": MagicMock(),
        }

        result = prepare_ligand_for_docking("CCO")

        self.assertTrue(result["docking_ready"])
        self.assertEqual(result["status"], "ready")
        all_chem_mock.MMFFGetMoleculeForceField.assert_called_once_with(
            mol, mmff_props, confId=0
        )


# ═══════════════════════════════════════════════════════════════════════
# From test_bugfixes_e2e.py: B4
# ═══════════════════════════════════════════════════════════════════════

class TestB4SingleDockingPreparation(unittest.TestCase):
    """structure_agent_node must call prepare_ligand_for_docking exactly once."""

    @patch("agents.structure_agent.prepare_ligand_for_docking")
    @patch("agents.structure_agent.get_rdkit_features")
    @patch("agents.structure_agent.match_smarts_patterns")
    @patch("agents.structure_agent.run_simg_analysis")
    @patch("agents.structure_agent.record_provenance")
    @patch("agents.structure_agent.log_agent_execution")
    @patch("agents.structure_agent.publish")
    def test_docking_called_once(
        self, mock_pub, mock_log, mock_prov, mock_simg,
        mock_smarts, mock_rdkit, mock_docking,
    ):
        mock_rdkit.return_value = {"molecular_weight": 300}
        mock_smarts.return_value = []
        mock_docking.return_value = {
            "status": "ok",
            "docking_ready": True,
            "three_d_generated": True,
            "conformers": [],
            "ligand_formats": {},
            "warnings": [],
        }
        mock_simg.return_value = {}

        from agents.structure_agent import structure_agent_node
        state = {"smiles": "CCO", "drug_name": "ethanol"}
        result = structure_agent_node(state)

        self.assertEqual(mock_docking.call_count, 1)
        self.assertIn("structure_features", result)


class TestDockingIntegration(unittest.TestCase):
    """Docking adapters should flow into structure_agent state safely."""

    @patch("agents.structure_agent.run_docking_workflow")
    @patch("agents.structure_agent.prepare_ligand_for_docking")
    @patch("agents.structure_agent.get_rdkit_features")
    @patch("agents.structure_agent.match_smarts_patterns")
    @patch("agents.structure_agent.run_simg_analysis")
    @patch("agents.structure_agent.record_provenance")
    @patch("agents.structure_agent.log_agent_execution")
    @patch("agents.structure_agent.publish")
    def test_structure_agent_persists_docking_scores(
        self,
        mock_publish,
        mock_log,
        mock_record,
        mock_simg,
        mock_smarts,
        mock_rdkit,
        mock_prepare,
        mock_run_docking,
    ):
        mock_rdkit.return_value = {
            "valid": True,
            "canonical_smiles": "CCO",
            "rdkit_available": True,
            "toolkit": "rdkit",
            "descriptors": {"molecular_weight": 46.07},
            "warnings": [],
        }
        mock_smarts.return_value = []
        mock_simg.return_value = {"status": "unavailable", "warnings": []}
        mock_prepare.return_value = {
            "input_smiles": "CCO",
            "status": "ready",
            "docking_ready": True,
            "three_d_generated": True,
            "conformers": [],
            "atom_positions": [],
            "ligand_formats": {"mol_block": "mol"},
            "warnings": [],
        }
        mock_run_docking.return_value = {
            "status": "completed",
            "engine": "autodock_vina",
            "docking_ready": True,
            "ligand_formats": {"mol_block": "mol"},
            "warnings": [],
            "docking_scores": [
                {
                    "target": "BRAF",
                    "score": -8.2,
                    "score_unit": "kcal/mol",
                }
            ],
        }

        from agents.structure_agent import structure_agent_node

        result = structure_agent_node(
            {
                "run_id": "run-docking",
                "smiles": "CCO",
                "drug_name": "ethanol",
                "target_protein": {
                    "name": "BRAF",
                    "box_center": [1, 2, 3],
                    "box_size": [20, 20, 20],
                },
            }
        )

        self.assertEqual(
            result["structure_features"]["docking_scores"][0]["score"],
            -8.2,
        )
        published = mock_publish.call_args.kwargs["payload"]
        self.assertEqual(published["docking"]["status"], "completed")
        self.assertEqual(
            published["docking"]["docking_scores"][0]["target"],
            "BRAF",
        )

    def test_run_docking_workflow_reports_missing_vina_binary(self):
        from tools.structure_tools import run_docking_workflow

        preparation = {
            "input_smiles": "CCO",
            "status": "ready",
            "docking_ready": True,
            "three_d_generated": True,
            "ligand_formats": {"mol_block": "mock"},
            "warnings": [],
        }
        config = {
            "structure_docking": {
                "preferred_engine": "autodock_vina",
                "autodock_vina": {
                    "enabled": True,
                    "binary": "",
                },
                "swissdock": {
                    "enabled": False,
                },
            }
        }
        result = run_docking_workflow(
            "CCO",
            preparation,
            {
                "name": "mock-target",
                "receptor_pdbqt_path": "D:/missing/receptor.pdbqt",
                "box_center": [0, 0, 0],
                "box_size": [20, 20, 20],
            },
            config=config,
        )

        self.assertIn(result["status"], {"not_available", "disabled"})
        self.assertTrue(
            any("AutoDock Vina" in warning for warning in result["warnings"])
        )

    def test_run_docking_workflow_requires_opt_in_for_swissdock(self):
        from tools.structure_tools import run_docking_workflow

        preparation = {
            "input_smiles": "CCO",
            "status": "ready",
            "docking_ready": True,
            "three_d_generated": True,
            "ligand_formats": {"mol_block": "mock"},
            "warnings": [],
        }
        config = {
            "structure_docking": {
                "preferred_engine": "swissdock",
                "autodock_vina": {"enabled": False},
                "swissdock": {"enabled": True, "allow_remote_submission": False},
            }
        }
        result = run_docking_workflow(
            "CCO",
            preparation,
            {
                "name": "mock-target",
                "pdb_block": "HEADER TEST\nEND\n",
                "box_center": [0, 0, 0],
                "box_size": [20, 20, 20],
            },
            config=config,
        )

        self.assertEqual(result["engine"], "swissdock")
        self.assertEqual(result["status"], "disabled")
        self.assertTrue(
            any("allow_remote_submission" in warning for warning in result["warnings"])
        )


if __name__ == "__main__":
    unittest.main()
