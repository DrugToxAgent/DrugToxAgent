"""
One-off benchmark: does the Tier-1 structure-alert mapping inflate
conflict counts or the equivocal rate on a small reference set?

Compares two labeling regimes per compound:
  legacy  = every match -> (unknown, low)  [inert in conflict detection]
  mapped  = policy table applied            [this change]

Runs detect_conflicts + the full consensus verdict path offline (no LLM:
LLM unavailable -> deterministic heuristic/fallback), so the equivocal rate
measured here is the pure-code worst case; the LLM debate can only resolve
more, not fewer.

Usage: python scripts/benchmark_structure_alert_conflicts.py
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tools.structure_tools import match_smarts_patterns
from tools import structure_alert_policy
from agents.structure_agent import _to_toxicophore_matches
from agents.consensus_agent import (
    _extract_structure_risks,
    _extract_toxicity_risks,
    detect_conflicts,
    consensus_agent_node,
)
from unittest import mock


# Small reference set: positives chosen to trip specific Tier-1 alerts,
# negatives are common benign drugs. Tool votes are simulated with two
# regimes to see conflict behavior under agreement and disagreement.
COMPOUNDS = {
    # (smiles, note)
    "nitrobenzene": "O=[N+]([O-])c1ccccc1",
    "chloramphenicol": "OC[C@H](NC(=O)C(Cl)Cl)[C@H](O)c1ccc([N+](=O)[O-])cc1",
    "parathion": "CCOP(=S)(OCC)Oc1ccc([N+](=O)[O-])cc1",
    "ethylene_oxide": "C1CO1",
    "acrylamide": "C=CC(N)=O",
    "styrene_oxide": "c1ccccc1C1CO1",
    "isoniazid": "NNC(=O)c1ccncc1",
    "NDMA": "CN(N=O)C",
    "methyl_methanesulfonate": "COS(=O)(=O)C",
    "tdi": "Cc1ccc(N=C=O)cc1N=C=O",
    "ibuprofen": "CC(C)Cc1ccc(cc1)C(C)C(=O)O",
    "toluene": "Cc1ccccc1",
    "acetaminophen": "CC(=O)Nc1ccc(O)cc1",
    "amoxicillin": "CC1(C)SC2C(NC(=O)C(N)c3ccc(O)cc3)C(=O)N2C1C(=O)O",
    "metformin": "CN(C)C(=N)N=C(N)N",
    "atorvastatin": "CC(C)c1c(C(=O)Nc2ccccc2)c(-c2ccccc2)c(-c2ccc(F)cc2)n1CCC(O)CC(O)CC(=O)O",
}

# Simulated tool panels: "clean" (all tools benign) should maximize the
# chance that a real alert fires a conflict; "hot" (tools toxic) should
# produce none. Neither regime should depend on unmapped alerts.
SIMULATED_TOOLS = {
    "clean": {ep: {"mean_score": 0.05} for ep in
              ("dili", "herg", "ames", "carcinogenicity", "respiratory_toxicity", "neurotoxicity", "skin_sensitization")},
    "hot": {ep: {"mean_score": 0.9} for ep in
            ("dili", "herg", "ames", "carcinogenicity", "respiratory_toxicity", "neurotoxicity", "skin_sensitization")},
}


def toxicophores_for(smiles: str, mapped: bool) -> list[dict]:
    matches = match_smarts_patterns(smiles)
    if mapped:
        return _to_toxicophore_matches(matches)
    with mock.patch.object(structure_alert_policy, "DISABLED", True), \
         mock.patch.dict("os.environ", {"STRUCTURE_ALERT_MAPPING_DISABLED": "1"}):
        return _to_toxicophore_matches(matches)


def run(smiles: str, tool_panel: dict, mapped: bool) -> dict:
    state = {
        "run_id": "bench",
        "smiles": smiles,
        "drug_name": "",
        "structure_features": {"toxicophores": toxicophores_for(smiles, mapped)},
        "aggregated_predictions": tool_panel,
    }
    conflicts = detect_conflicts(state)
    with mock.patch("models.llm_client.get_llm_client", side_effect=RuntimeError("offline")):
        result = consensus_agent_node(state)
    assessment = result["final_toxicity_assessment"]
    return {
        "conflicts": sorted({c["endpoint"] for c in conflicts}),
        "verdict": assessment.get("verdict"),
    }


def main() -> None:
    rows = []
    for panel_name, panel in SIMULATED_TOOLS.items():
        for name, smiles in COMPOUNDS.items():
            legacy = run(smiles, panel, mapped=False)
            mapped = run(smiles, panel, mapped=True)
            rows.append({
                "panel": panel_name,
                "compound": name,
                "legacy_conflicts": legacy["conflicts"],
                "mapped_conflicts": mapped["conflicts"],
                "legacy_verdict": legacy["verdict"],
                "mapped_verdict": mapped["verdict"],
            })

    print(f"{'panel':6s} {'compound':24s} {'legacy':12s} {'mapped':12s} verdict(legacy->mapped)")
    n_conf_legacy = n_conf_mapped = n_equiv_legacy = n_equiv_mapped = 0
    for r in rows:
        lc, mc = r["legacy_conflicts"], r["mapped_conflicts"]
        n_conf_legacy += len(lc)
        n_conf_mapped += len(mc)
        n_equiv_legacy += r["legacy_verdict"] == "equivocal"
        n_equiv_mapped += r["mapped_verdict"] == "equivocal"
        print(
            f"{r['panel']:6s} {r['compound']:24s} {','.join(lc) or '-':12s} "
            f"{','.join(mc) or '-':12s} {r['legacy_verdict']} -> {r['mapped_verdict']}"
        )
    print()
    print(f"total conflicts: legacy={n_conf_legacy}  mapped={n_conf_mapped}")
    print(f"equivocal rate:  legacy={n_equiv_legacy}/{len(rows)}  mapped={n_equiv_mapped}/{len(rows)}")


if __name__ == "__main__":
    main()
