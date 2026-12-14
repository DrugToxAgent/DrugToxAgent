"""Local chemistry normalization and preselection for ADMETopt candidates."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class PreselectionConfig:
    evaluation_k: int = 10
    min_protected_heavy_atoms: int = 4
    min_inferred_scaffold_coverage: float = 0.8
    min_parent_similarity: float = 0.35
    max_sa: float = 6.0


def _backend():
    try:
        from rdkit import Chem, DataStructs
        from rdkit.Chem import QED, rdFMCS, rdFingerprintGenerator
        from rdkit.Chem.Scaffolds import MurckoScaffold
        from rdkit.Contrib.SA_Score import sascorer

        return Chem, DataStructs, QED, rdFMCS, rdFingerprintGenerator, MurckoScaffold, sascorer
    except Exception:
        return None


def _query_mol(Chem: Any, value: str):
    query = Chem.MolFromSmiles(value)
    if query is None:
        query = Chem.MolFromSmarts(value)
    if query is None:
        return None
    dummy_indices = [atom.GetIdx() for atom in query.GetAtoms() if atom.GetAtomicNum() == 0]
    if not dummy_indices:
        return query
    editable = Chem.RWMol(query)
    for atom_index in sorted(dummy_indices, reverse=True):
        editable.RemoveAtom(atom_index)
    stripped = editable.GetMol()
    Chem.SanitizeMol(stripped)
    return stripped


def _mapped_atoms(parent: Any, query: Any) -> list[set[int]]:
    """Map a query whose attachment-marker atoms have already been removed."""
    matches: list[set[int]] = []
    for match in parent.GetSubstructMatches(query, uniquify=True):
        mapped = {
            int(parent_index)
            for query_index, parent_index in enumerate(match)
            if query.GetAtomWithIdx(query_index).GetAtomicNum() > 0
        }
        if mapped:
            matches.append(mapped)
    return matches


def derive_protected_region(
    parent_smiles: str,
    replaceable_scaffold: str,
    protected_substructures: list[str] | None,
    *,
    min_protected_heavy_atoms: int = 4,
) -> dict[str, Any]:
    backend = _backend()
    if backend is None:
        return {"status": "chemistry_features_unavailable", "protected_atom_indices": []}
    Chem, _, _, _, _, MurckoScaffold, _ = backend
    parent = Chem.MolFromSmiles(parent_smiles)
    replaceable = _query_mol(Chem, replaceable_scaffold) if replaceable_scaffold else None
    if parent is None or replaceable is None:
        return {"status": "protected_scaffold_undefined", "protected_atom_indices": []}
    replaceable_matches = _mapped_atoms(parent, replaceable)
    if not replaceable_matches:
        return {"status": "protected_scaffold_undefined", "protected_atom_indices": []}
    replaceable_atoms = set().union(*replaceable_matches)

    explicit = [str(item) for item in (protected_substructures or []) if str(item).strip()]
    if explicit:
        protected_atoms: set[int] = set()
        for value in explicit:
            query = _query_mol(Chem, value)
            matches = _mapped_atoms(parent, query) if query is not None else []
            if not matches:
                return {"status": "protected_scaffold_undefined", "protected_atom_indices": []}
            if any(match & replaceable_atoms for match in matches):
                return {
                    "status": "protected_replaceable_overlap",
                    "mode": "explicit",
                    "protected_atom_indices": [],
                }
            protected_atoms.update(matches[0])
        return {
            "status": "ok",
            "mode": "explicit",
            "protected_atom_indices": sorted(protected_atoms),
            "protected_heavy_atom_count": len(protected_atoms),
            "protected_substructures": explicit,
        }

    murcko = MurckoScaffold.GetScaffoldForMol(parent)
    murcko_matches = _mapped_atoms(parent, murcko) if murcko is not None else []
    if not murcko_matches:
        return {"status": "protected_scaffold_undefined", "protected_atom_indices": []}
    protected_atoms = murcko_matches[0] - replaceable_atoms
    if len(protected_atoms) < max(int(min_protected_heavy_atoms), 1):
        return {
            "status": "protected_scaffold_undefined",
            "mode": "inferred",
            "protected_atom_indices": [],
        }
    return {
        "status": "ok",
        "mode": "inferred",
        "protected_atom_indices": sorted(protected_atoms),
        "protected_heavy_atom_count": len(protected_atoms),
        "protected_substructures": [],
    }


def _fingerprint(generator: Any, mol: Any):
    return generator.GetFingerprint(mol)


def _scaffold_retention(
    parent: Any,
    candidate: Any,
    region: dict[str, Any],
    protected_substructures: list[str],
    Chem: Any,
    rdFMCS: Any,
) -> float | None:
    if region.get("mode") == "explicit":
        for value in protected_substructures:
            query = _query_mol(Chem, value)
            if query is None or not candidate.HasSubstructMatch(query):
                return 0.0
        return 1.0

    atom_indices = list(region.get("protected_atom_indices", []) or [])
    if not atom_indices:
        return None
    fragment_smiles = Chem.MolFragmentToSmiles(parent, atomsToUse=atom_indices, canonical=True)
    protected = Chem.MolFromSmiles(fragment_smiles)
    if protected is None or protected.GetNumHeavyAtoms() == 0:
        return None
    if candidate.HasSubstructMatch(protected):
        return 1.0
    mcs = rdFMCS.FindMCS(
        [protected, candidate],
        timeout=2,
        atomCompare=rdFMCS.AtomCompare.CompareElements,
        bondCompare=rdFMCS.BondCompare.CompareOrder,
        ringMatchesRingOnly=True,
        completeRingsOnly=False,
    )
    if mcs.canceled:
        return None
    return float(mcs.numAtoms) / float(protected.GetNumHeavyAtoms())


def _dominates(left: dict[str, Any], right: dict[str, Any]) -> bool:
    names = ("scaffold_retention", "parent_similarity", "qed", "inverted_sa")
    return all(left[name] >= right[name] for name in names) and any(
        left[name] > right[name] for name in names
    )


def _pareto_fronts(candidates: list[dict[str, Any]]) -> list[list[dict[str, Any]]]:
    remaining = sorted(candidates, key=_stable_candidate_key)
    fronts: list[list[dict[str, Any]]] = []
    while remaining:
        front = [
            item for item in remaining
            if not any(_dominates(other, item) for other in remaining if other is not item)
        ]
        fronts.append(sorted(front, key=_stable_candidate_key))
        selected_ids = {id(item) for item in front}
        remaining = [item for item in remaining if id(item) not in selected_ids]
    return fronts


def _stable_candidate_key(candidate: dict[str, Any]) -> tuple[str, str]:
    return str(candidate.get("canonical_smiles") or ""), str(candidate.get("candidate_id") or "")


def _maxmin_subset(
    front: list[dict[str, Any]],
    count: int,
    previously_selected: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    backend = _backend()
    if backend is None or count <= 0:
        return []
    Chem, DataStructs, _, _, rdFingerprintGenerator, _, _ = backend
    generator = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    ordered = sorted(front, key=_stable_candidate_key)
    fingerprints = {
        id(item): _fingerprint(generator, Chem.MolFromSmiles(item["canonical_smiles"]))
        for item in ordered + previously_selected
    }
    chosen: list[dict[str, Any]] = []
    pool = list(ordered)
    while pool and len(chosen) < count:
        reference = previously_selected + chosen
        if not reference:
            pick = min(
                pool,
                key=lambda item: (
                    -sum(float(item[name]) for name in ("scaffold_retention", "parent_similarity", "qed", "inverted_sa")),
                    _stable_candidate_key(item),
                ),
            )
        else:
            pick = min(
                pool,
                key=lambda item: (
                    -min(
                        1.0 - float(DataStructs.TanimotoSimilarity(fingerprints[id(item)], fingerprints[id(other)]))
                        for other in reference
                    ),
                    _stable_candidate_key(item),
                ),
            )
        chosen.append(pick)
        pool.remove(pick)
    return chosen


def select_evaluation_cohort(
    candidates: list[dict[str, Any]],
    *,
    evaluation_k: int,
) -> list[dict[str, Any]]:
    eligible: list[dict[str, Any]] = []
    for candidate in candidates:
        if candidate.get("eligibility_status") != "eligible":
            continue
        row = candidate
        row["inverted_sa"] = -float(row["sa_score"])
        eligible.append(row)
    fronts = _pareto_fronts(eligible)
    for front_index, front in enumerate(fronts, start=1):
        for row in front:
            row["preselection_pareto_front"] = front_index
    selected: list[dict[str, Any]] = []
    for front in fronts:
        remaining = max(int(evaluation_k), 0) - len(selected)
        if remaining <= 0:
            break
        if len(front) <= remaining:
            selected.extend(front)
        else:
            selected.extend(_maxmin_subset(front, remaining, selected))
            break
    return selected


def _generation_record(candidate: dict[str, Any]) -> dict[str, Any]:
    return {
        "candidate_id": candidate.get("candidate_id"),
        "candidate_smiles": candidate.get("candidate_smiles"),
        "canonical_smiles": candidate.get("canonical_smiles"),
        "admetopt_result_index": candidate.get("admetopt_result_index"),
        "admetopt_metadata": candidate.get("admetopt_metadata"),
        "provenance": candidate.get("provenance"),
    }


def preselect_candidates(
    *,
    parent_smiles: str,
    candidates: list[dict[str, Any]],
    replaceable_scaffold: str,
    protected_substructures: list[str] | None,
    config: PreselectionConfig | None = None,
) -> dict[str, Any]:
    active = config or PreselectionConfig()
    backend = _backend()
    if backend is None:
        return {"status": "chemistry_features_unavailable", "enriched_candidates": [], "cohort": []}
    Chem, DataStructs, QED, rdFMCS, rdFingerprintGenerator, _, sascorer = backend
    parent = Chem.MolFromSmiles(parent_smiles)
    if parent is None:
        return {"status": "chemistry_features_unavailable", "enriched_candidates": [], "cohort": []}
    parent_canonical = Chem.MolToSmiles(parent)
    region = derive_protected_region(
        parent_smiles,
        replaceable_scaffold,
        protected_substructures,
        min_protected_heavy_atoms=active.min_protected_heavy_atoms,
    )
    if region.get("status") != "ok":
        return {"status": region.get("status"), "protected_region": region, "enriched_candidates": [], "cohort": []}

    generator = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    parent_fp = _fingerprint(generator, parent)
    grouped: dict[str, list[dict[str, Any]]] = {}
    invalid: list[dict[str, Any]] = []
    for source in candidates:
        row = dict(source)
        mol = Chem.MolFromSmiles(str(row.get("candidate_smiles") or row.get("canonical_smiles") or ""))
        if mol is None:
            row.update({"canonical_smiles": "", "eligibility_status": "ineligible", "eligibility_failures": ["invalid_canonical_smiles"]})
            invalid.append(row)
            continue
        canonical = Chem.MolToSmiles(mol)
        row["canonical_smiles"] = canonical
        grouped.setdefault(canonical, []).append(row)

    enriched: list[dict[str, Any]] = []
    for canonical in sorted(grouped):
        sources = sorted(
            grouped[canonical],
            key=lambda item: (int(item.get("admetopt_result_index") or 0), str(item.get("candidate_id") or "")),
        )
        row = dict(sources[0])
        provenance = dict(row.get("provenance") or {})
        provenance["generation_records"] = [_generation_record(item) for item in sources]
        row["provenance"] = provenance
        mol = Chem.MolFromSmiles(canonical)
        retention = _scaffold_retention(parent, mol, region, list(protected_substructures or []), Chem, rdFMCS)
        similarity = float(DataStructs.TanimotoSimilarity(parent_fp, _fingerprint(generator, mol)))
        row.update(
            {
                "parent_canonical_smiles": parent_canonical,
                "canonical_smiles": canonical,
                "scaffold_retention": retention,
                "parent_similarity": similarity,
                "qed": float(QED.qed(mol)),
                "sa_score": float(sascorer.calculateScore(mol)),
            }
        )
        failures: list[str] = []
        if canonical == parent_canonical:
            failures.append("parent_identical")
        required_retention = 1.0 if region.get("mode") == "explicit" else active.min_inferred_scaffold_coverage
        if retention is None:
            failures.append("protected_scaffold_retention_unavailable")
        elif retention < required_retention:
            failures.append("protected_scaffold_retention_below_minimum")
        if similarity < active.min_parent_similarity:
            failures.append("parent_similarity_below_minimum")
        if row["sa_score"] > active.max_sa:
            failures.append("sa_above_maximum")
        row["eligibility_failures"] = failures
        row["eligibility_status"] = "ineligible" if failures else "eligible"
        enriched.append(row)
    enriched.extend(sorted(invalid, key=_stable_candidate_key))
    cohort = select_evaluation_cohort(enriched, evaluation_k=active.evaluation_k)
    return {
        "status": "completed" if cohort else "no_eligible_candidates",
        "protected_region": region,
        "enriched_candidates": enriched,
        "cohort": cohort,
    }
