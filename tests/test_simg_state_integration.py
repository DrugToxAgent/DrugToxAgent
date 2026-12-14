"""SIMG* state propagation tests for the Structure Agent."""

from __future__ import annotations

import unittest
from unittest.mock import patch

from simg_worker.contract import empty_result


class SimgStateIntegrationTests(unittest.TestCase):
    def test_structure_agent_persists_simg_result_and_warning(self):
        from agents.structure_agent import structure_agent_node

        simg = empty_result(
            "CCO",
            "unavailable",
            warnings=["worker offline"],
            errors=[{"code": "worker_unavailable", "message": "offline"}],
        )
        preparation = {
            "status": "ready",
            "docking_ready": True,
            "three_d_generated": True,
            "conformers": [],
            "atom_positions": [],
            "ligand_formats": {},
            "warnings": [],
        }
        with (
            patch(
                "agents.structure_agent.get_rdkit_features",
                return_value={
                    "valid": True,
                    "canonical_smiles": "CCO",
                    "rdkit_available": True,
                    "toolkit": "rdkit",
                    "descriptors": {"molecular_weight": 46.07},
                    "warnings": [],
                },
            ),
            patch("agents.structure_agent.extract_toxicophores", return_value=[]),
            patch("agents.structure_agent.prepare_ligand_for_docking", return_value=preparation),
            patch("agents.structure_agent.run_simg_analysis", return_value=simg),
            patch("agents.structure_agent.log_agent_execution"),
            patch("agents.structure_agent.record_provenance"),
            patch("agents.structure_agent.publish") as publish,
        ):
            result = structure_agent_node(
                {"run_id": "run-simg", "smiles": "CCO", "drug_name": "ethanol"}
            )

        self.assertEqual(result["structure_features"]["simg_analysis"], simg)
        published = publish.call_args.kwargs["payload"]
        self.assertEqual(published["three_d_features"]["simg_analysis"], simg)
        self.assertTrue(
            any(
                flag.get("name") == "simg" and flag.get("detail") == "worker offline"
                for flag in published["risk_flags"]
            )
        )

    def test_missing_smiles_has_supported_contract_status_in_state(self):
        from agents.structure_agent import structure_agent_node

        with (
            patch("agents.structure_agent.log_agent_execution"),
            patch("agents.structure_agent.publish"),
        ):
            result = structure_agent_node({"run_id": "missing", "smiles": ""})

        simg = result["structure_features"]["simg_analysis"]
        self.assertEqual(simg["status"], "unsupported")
        self.assertIn("contract_version", simg)


if __name__ == "__main__":
    unittest.main()
