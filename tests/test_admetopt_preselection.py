from __future__ import annotations

from copy import deepcopy
from itertools import permutations

import pytest
from rdkit import Chem
from rdkit.Chem import QED
from rdkit.Contrib.SA_Score import sascorer

from utils.admetopt_preselection import (
    PreselectionConfig,
    derive_protected_region,
    preselect_candidates,
    select_evaluation_cohort,
)


def _candidate(candidate_id: str, smiles: str, *, index: int = 0) -> dict:
    return {
        "optimization_run_id": "opt-1",
        "candidate_id": candidate_id,
        "source_mode": "manual_import",
        "source_artifact_id": "artifact-1",
        "admetopt_job_id": None,
        "admetopt_result_index": index,
        "parent_smiles": "CCOc1ccccc1",
        "parent_canonical_smiles": "CCOc1ccccc1",
        "candidate_smiles": smiles,
        "canonical_smiles": smiles,
        "replaceable_scaffold": "CCO",
        "protected_substructures": ["c1ccccc1"],
        "protected_scaffold_source": "explicit",
        "scaffold_retention": None,
        "parent_similarity": None,
        "qed": 0.01,
        "sa_score": 9.0,
        "admetopt_metadata": {"qed": 0.01, "sa": 9.0, "row": index},
        "provenance": {"request_hash": "request-1", "row": index},
        "eligibility_status": "pending",
        "eligibility_failures": [],
    }


def test_explicit_protected_substructure_cannot_overlap_replaceable_atoms():
    region = derive_protected_region(
        "c1ccc(-c2ccncc2)cc1",
        "[*]c1ccccc1",
        ["c1ccccc1"],
        min_protected_heavy_atoms=4,
    )

    assert region["status"] == "protected_replaceable_overlap"
    assert region["protected_atom_indices"] == []


def test_ambiguous_explicit_protection_overlapping_any_replaceable_match_fails_closed():
    region = derive_protected_region(
        "COCC",
        "CC",
        ["C"],
        min_protected_heavy_atoms=1,
    )

    assert region["status"] == "protected_replaceable_overlap"
    assert region["protected_atom_indices"] == []


def test_inferred_protection_subtracts_replaceable_atoms_from_parent_murcko():
    parent = "c1ccc(-c2ccncc2)cc1"
    region = derive_protected_region(
        parent,
        "[*]c1ccccc1",
        [],
        min_protected_heavy_atoms=4,
    )

    parent_mol = Chem.MolFromSmiles(parent)
    protected_symbols = {
        parent_mol.GetAtomWithIdx(index).GetSymbol()
        for index in region["protected_atom_indices"]
    }
    assert region["status"] == "ok"
    assert region["mode"] == "inferred"
    assert region["protected_heavy_atom_count"] == 6
    assert protected_symbols == {"C", "N"}
    assert any(parent_mol.GetAtomWithIdx(index).GetSymbol() == "N" for index in region["protected_atom_indices"])


def test_undersized_inferred_protection_is_undefined():
    region = derive_protected_region(
        "CC(=O)Oc1ccccc1C(=O)O",
        "[*]c1ccccc1[*]",
        [],
        min_protected_heavy_atoms=4,
    )

    assert region["status"] == "protected_scaffold_undefined"
    assert region["protected_atom_indices"] == []


def test_local_qed_and_sa_replace_admet_values_but_preserve_generation_metadata():
    candidate = _candidate("cand-1", "COc1ccccc1")

    result = preselect_candidates(
        parent_smiles="CCOc1ccccc1",
        candidates=[candidate],
        replaceable_scaffold="CCO",
        protected_substructures=["c1ccccc1"],
        config=PreselectionConfig(
            evaluation_k=1,
            min_parent_similarity=0.0,
            max_sa=10.0,
        ),
    )

    enriched = result["enriched_candidates"][0]
    mol = Chem.MolFromSmiles(enriched["canonical_smiles"])
    assert enriched["qed"] == pytest.approx(QED.qed(mol))
    assert enriched["sa_score"] == pytest.approx(sascorer.calculateScore(mol))
    assert enriched["qed"] != candidate["admetopt_metadata"]["qed"]
    assert enriched["sa_score"] != candidate["admetopt_metadata"]["sa"]
    assert enriched["admetopt_metadata"] == candidate["admetopt_metadata"]
    assert enriched["parent_similarity"] is not None
    assert enriched["scaffold_retention"] == 1.0


def test_parent_identity_is_excluded_and_canonical_duplicates_merge_provenance():
    parent = _candidate("parent", "CCOc1ccccc1", index=0)
    first = _candidate("dup-a", "COc1ccccc1", index=1)
    duplicate = _candidate("dup-b", "c1ccccc1OC", index=2)

    result = preselect_candidates(
        parent_smiles="CCOc1ccccc1",
        candidates=[duplicate, parent, first],
        replaceable_scaffold="CCO",
        protected_substructures=["c1ccccc1"],
        config=PreselectionConfig(
            evaluation_k=5,
            min_parent_similarity=0.0,
            max_sa=10.0,
        ),
    )

    enriched = result["enriched_candidates"]
    parent_row = next(item for item in enriched if item["canonical_smiles"] == Chem.MolToSmiles(Chem.MolFromSmiles("CCOc1ccccc1")))
    unique_row = next(item for item in enriched if item["canonical_smiles"] == Chem.MolToSmiles(Chem.MolFromSmiles("COc1ccccc1")))
    assert len(enriched) == 2
    assert parent_row["eligibility_status"] == "ineligible"
    assert "parent_identical" in parent_row["eligibility_failures"]
    assert len(unique_row["provenance"]["generation_records"]) == 2
    assert [item["admetopt_result_index"] for item in unique_row["provenance"]["generation_records"]] == [1, 2]
    assert [item["canonical_smiles"] for item in result["cohort"]] == [unique_row["canonical_smiles"]]


def test_pareto_maxmin_selection_is_deterministic_under_input_permutation():
    candidates = [
        {
            "candidate_id": "a",
            "canonical_smiles": "CCOc1ccccc1",
            "scaffold_retention": 1.0,
            "parent_similarity": 0.70,
            "qed": 0.80,
            "sa_score": 3.0,
            "eligibility_status": "eligible",
        },
        {
            "candidate_id": "b",
            "canonical_smiles": "CCNc1ccccc1",
            "scaffold_retention": 0.95,
            "parent_similarity": 0.80,
            "qed": 0.70,
            "sa_score": 2.5,
            "eligibility_status": "eligible",
        },
        {
            "candidate_id": "c",
            "canonical_smiles": "O=C(O)c1ccccc1",
            "scaffold_retention": 0.90,
            "parent_similarity": 0.60,
            "qed": 0.90,
            "sa_score": 2.0,
            "eligibility_status": "eligible",
        },
        {
            "candidate_id": "dominated",
            "canonical_smiles": "CCc1ccccc1",
            "scaffold_retention": 0.80,
            "parent_similarity": 0.50,
            "qed": 0.40,
            "sa_score": 4.0,
            "eligibility_status": "eligible",
        },
    ]

    outputs = []
    for permuted in permutations(candidates):
        selected = select_evaluation_cohort([deepcopy(item) for item in permuted], evaluation_k=2)
        outputs.append(tuple(item["candidate_id"] for item in selected))

    assert len(set(outputs)) == 1
    assert len(outputs[0]) == 2
    assert "dominated" not in outputs[0]


def test_pareto_front_metadata_is_complete_beyond_evaluation_k():
    candidates = [
        {
            "candidate_id": "best",
            "canonical_smiles": "CCO",
            "scaffold_retention": 1.0,
            "parent_similarity": 1.0,
            "qed": 1.0,
            "sa_score": 1.0,
            "eligibility_status": "eligible",
        },
        {
            "candidate_id": "dominated",
            "canonical_smiles": "CCC",
            "scaffold_retention": 0.8,
            "parent_similarity": 0.8,
            "qed": 0.8,
            "sa_score": 3.0,
            "eligibility_status": "eligible",
        },
    ]

    selected = select_evaluation_cohort(candidates, evaluation_k=1)

    assert [item["candidate_id"] for item in selected] == ["best"]
    assert candidates[0]["preselection_pareto_front"] == 1
    assert candidates[1]["preselection_pareto_front"] == 2


def test_representative_candidates_have_complete_local_features():
    result = preselect_candidates(
        parent_smiles="c1ccc(-c2ccncc2)cc1",
        candidates=[
            _candidate("cand-1", "C1CCCCC1-c1ccncc1", index=1),
            _candidate("cand-2", "COc1ccc(-c2ccncc2)cc1", index=2),
        ],
        replaceable_scaffold="[*]c1ccccc1",
        protected_substructures=[],
        config=PreselectionConfig(
            evaluation_k=2,
            min_protected_heavy_atoms=4,
            min_inferred_scaffold_coverage=0.8,
            min_parent_similarity=0.0,
            max_sa=10.0,
        ),
    )

    assert result["status"] == "completed"
    for candidate in result["enriched_candidates"]:
        assert candidate["canonical_smiles"]
        assert candidate["scaffold_retention"] is not None
        assert candidate["parent_similarity"] is not None
        assert candidate["qed"] is not None
        assert candidate["sa_score"] is not None
