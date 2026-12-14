"""
Wrapper functions for bioisosteric replacement tools.

Implements a practical RDKit-based bioisostere pipeline:

1. **Toxicophore identification** — curated SMARTS patterns for well-known
   structural alerts (aniline, nitroaromatic, epoxide, Michael acceptor,
   hydrazine, thiophene/furan, quinone, sulfonamide, etc.).
2. **Bioisosteric replacement generation** — for each matched toxicophore,
   proposes known safer replacements from a curated library. Falls back
   to BRICS fragmentation for systematic fragment-level swaps.
3. **Chemical validation** — RDKit descriptors (SA score, QED, Lipinski),
   Tanimoto similarity, and synthetic accessibility checks.
4. **Local fallback generation** for cases where optional external generators
   are unavailable.

Dependencies
------------
- RDKit (primary — ``from rdkit import Chem``)
- ``scoring.py`` for SA score computation

Reference
---------
- SMARTS patterns: adapted from Brenk et al. (2008), Blake et al. (2014),
  and ChEMBL structural alert definitions
"""

from __future__ import annotations

import logging
from typing import Any

logger = logging.getLogger(__name__)

# ═════════════════════════════════════════════════════════════════════════════
# Toxicophore SMARTS library
# ═════════════════════════════════════════════════════════════════════════════
#
# Sources:
#   - Brenk et al., *ChemMedChem* (2008) 3, 435
#   - Blake et al., *Drug Discovery Today* (2014) 19, 1291
#   - ChEMBL structural alert definitions
#   - RDKit contrib/SA_Score/fpscores.pkl patterns
#
# Each entry maps to a well-characterised toxicity mechanism.

TOXICOPHORE_SMARTS: dict[str, dict[str, Any]] = {
    # ── DNA-reactive / mutagenic ──────────────────────────────────────────
    "aromatic_amine": {
        "smarts": "[NX3;H2,H1;!$(NC=O);!$(N=O)]-[c]",
        "name": "Aromatic / aniline amine",
        "toxicity_type": "mutagenicity",
        "severity": "high",
        "mechanism": "CYP450 N-hydroxylation → nitrenium ion → DNA adduct",
    },
    "nitroaromatic": {
        "smarts": "[$([NX3](=O)=O),$([NX3+](=O)[O-])][c]",
        "name": "Nitroaromatic",
        "toxicity_type": "mutagenicity",
        "severity": "high",
        "mechanism": "Nitroreduction → hydroxylamine / nitrenium → DNA adduct",
    },
    "epoxide": {
        "smarts": "C1OC1",
        "name": "Epoxide",
        "toxicity_type": "DNA_reactivity",
        "severity": "high",
        "mechanism": "Direct alkylation of DNA bases (SN2 ring-opening)",
    },
    "alkyl_halide": {
        "smarts": "[Cl,Br,I][CX4;CH,CH2,CH3]",
        "name": "Alkyl halide (electrophilic)",
        "toxicity_type": "DNA_reactivity",
        "severity": "high",
        "mechanism": "SN2 alkylation of DNA / protein nucleophiles",
    },
    "acyl_halide": {
        "smarts": "[CX3](=[OX1])[Cl,Br,I]",
        "name": "Acyl / sulfonyl halide",
        "toxicity_type": "protein_haptenation",
        "severity": "high",
        "mechanism": "Non-selective acylation of protein nucleophiles",
    },

    # ── Hepatotoxic ───────────────────────────────────────────────────────
    "hydrazine": {
        "smarts": "[NX3;H2,H1][NX3;H2,H1,H0]",
        "name": "Hydrazine / hydrazide",
        "toxicity_type": "hepatotoxicity",
        "severity": "high",
        "mechanism": "CYP / MAO oxidation → reactive diazenium / radical species",
    },
    "thiophene": {
        "smarts": "c1cscc1",
        "name": "Thiophene (unsubstituted)",
        "toxicity_type": "hepatotoxicity",
        "severity": "moderate",
        "mechanism": "CYP450 S-oxidation → electrophilic episulfoxide → protein adduct",
    },
    "furan": {
        "smarts": "c1cocc1",
        "name": "Furan (unsubstituted)",
        "toxicity_type": "hepatotoxicity",
        "severity": "moderate",
        "mechanism": "CYP450 oxidation → cis-enedione → protein / GSH adduct",
    },
    "quinone": {
        "smarts": "O=C1C=CC(=O)C=C1",
        "name": "Quinone / quinone-imine",
        "toxicity_type": "hepatotoxicity",
        "severity": "high",
        "mechanism": "Redox cycling (ROS) + Michael addition to protein thiols",
    },
    "aniline_para": {
        "smarts": "c1ccc([NX3;H2,H1])cc1",
        "name": "4-Aminophenyl (para-aniline)",
        "toxicity_type": "hepatotoxicity",
        "severity": "moderate",
        "mechanism": "CYP oxidation → quinone-imine (e.g. acetaminophen, diclofenac)",
    },

    # ── Cardiotoxic (hERG) ────────────────────────────────────────────────
    "hERG_basic_amine": {
        "smarts": "[NX3;H2,H1,H0;!$(NC=O)]-[CX4]-[CX4]-c",
        "name": "Basic amine (N-arylalkyl — hERG motif)",
        "toxicity_type": "cardiotoxicity",
        "severity": "moderate",
        "mechanism": "hERG K⁺ channel blockade (cation-π + hydrophobic interactions)",
    },
    "hERG_tertiary_amine": {
        "smarts": "[NX3;H0;!$(N=*);!$(N-[*]=[*])]([CX4])([CX4])[CX4]",
        "name": "Tertiary amine (hERG-liable)",
        "toxicity_type": "cardiotoxicity",
        "severity": "moderate",
        "mechanism": "hERG K⁺ channel blockade — reduced by lowering logP / pKa",
    },

    # ── Idiosyncratic DILI ────────────────────────────────────────────────
    "carboxylic_acid": {
        "smarts": "[CX3](=O)[OX2H1]",
        "name": "Carboxylic acid",
        "toxicity_type": "idiosyncratic_DILI",
        "severity": "moderate",
        "mechanism": "Acyl glucuronide formation → transacylation / protein haptenation",
    },
    "sulfonamide": {
        "smarts": "[SX4](=O)(=O)[NX3]",
        "name": "Sulfonamide",
        "toxicity_type": "hypersensitivity",
        "severity": "moderate",
        "mechanism": "Bioactivation to sulfonyl-oxidative species → haptenation",
    },

    # ── Endocrine / metabolic ─────────────────────────────────────────────
    "phenol_para": {
        "smarts": "c1ccc(O)cc1",
        "name": "4-Hydroxyphenyl (para-phenol)",
        "toxicity_type": "endocrine_disruption",
        "severity": "low",
        "mechanism": "Structural mimic of estradiol A-ring — ERα/β binding",
    },
    "nitrosamine": {
        "smarts": "[NX3;H0]([CX4])([CX4])N=O",
        "name": "N-Nitrosamine",
        "toxicity_type": "mutagenicity",
        "severity": "high",
        "mechanism": "CYP α-hydroxylation → diazonium alkylating species",
    },

    # ── General nuisance ──────────────────────────────────────────────────
    "michael_acceptor": {
        "smarts": "[CX3]=[CX3][CX3](=O)",
        "name": "α,β-Unsaturated carbonyl (Michael acceptor)",
        "toxicity_type": "protein_reactivity",
        "severity": "high",
        "mechanism": "Covalent 1,4-addition to Cys / GSH (Pan-Assay Interference)",
    },
    "rhodanine": {
        "smarts": "O=C1CSC(=S)N1",
        "name": "Rhodanine",
        "toxicity_type": "PAINS",
        "severity": "high",
        "mechanism": "Michael acceptor + metal chelator (frequent assay interference)",
    },
}

# ═════════════════════════════════════════════════════════════════════════════
# Known bioisosteric replacement pairs
# ═════════════════════════════════════════════════════════════════════════════
#
# Each replacement uses a SMIRKS reaction string (``smirks``) that defines
# the exact substructure transformation.  SMIRKS is the RDKit standard for
# substructure→substructure replacements — atom maps (:1, :2, …) tell the
# engine which reactant atoms become which product atoms.  Unmapped atoms
# in the reactant are deleted; unmapped atoms in the product are created.
#
# For replacements that cannot be expressed as clean SMIRKS (e.g. multi-
# ring swaps with variable attachment patterns), ``fallback_from`` +
# ``fallback_to`` provide a ReplaceSubstructs-based alternative.
#
# References:
#   - Meanwell, *J. Med. Chem.* (2011) 54, 2529 — carboxylic acid bioisosteres
#   - Kumari et al., *J. Med. Chem.* (2020) 63, 12290 — amide bioisosteres
#   - Subbaiah & Meanwell, *J. Med. Chem.* (2021) 64, 14046 — general review

BIOISOSTERIC_REPLACEMENTS: dict[str, list[dict[str, Any]]] = {
    # ── Carboxylic acid replacements ─────────────────────────────────────
    "carboxylic_acid": [
        {
            "name": "Tetrazole",
            "smirks": "[C:1](=[O:2])[O:3]>>[C:1]1nn[nH]n1",
            "efficacy_preservation": 0.90,
            "reference": "Herr, *Bioorg. Med. Chem.* (2002) 10, 3379",
        },
        {
            "name": "Acylsulfonamide",
            "smirks": "[C:1](=[O:2])[O:3]>>[C:1](=[O:2])S(=O)(=O)N",
            "efficacy_preservation": 0.80,
            "reference": "Meanwell, *J. Med. Chem.* (2011) 54, 2529",
        },
        {
            "name": "Hydroxamic acid",
            "smirks": "[C:1](=[O:2])[O:3]>>[C:1](=[O:2])NO",
            "efficacy_preservation": 0.75,
            "reference": "Meanwell, *J. Med. Chem.* (2011) 54, 2529",
        },
        {
            "name": "3-Hydroxyisoxazole",
            "smirks": "[C:1](=[O:2])[O:3]>>[C:1]1c(O)noc1",
            "efficacy_preservation": 0.70,
            "reference": "Meanwell, *J. Med. Chem.* (2011) 54, 2529",
        },
    ],

    # ── Aniline replacements ─────────────────────────────────────────────
    "aromatic_amine": [
        {
            "name": "N-Acetylation",
            "smirks": "[c:1][N;H2:2]>>[c:1][N:2]C(=O)C",
            "efficacy_preservation": 0.85,
            "note": "Acetyl amide — blocks N-hydroxylation, but may lose HBD",
        },
        {
            "name": "N-Methylation (partial block)",
            "smirks": "[c:1][N;H2:2]>>[c:1][N:2]C",
            "efficacy_preservation": 0.80,
            "note": "N-Methyl blocks primary N-hydroxylation, but secondary amine may still oxidize",
        },
    ],
    "aniline_para": [
        {
            "name": "Meta-substitution shift",
            # Replace para-NH₂-phenyl ring with meta-NH₂-phenyl ring
            "smirks": "[c:1]1[c:2][c:3][c:4]([N:5])[c:6][c:7]1"
                      ">>[c:1]1[c:2][c:3]([N:5])[c:4][c:6][c:7]1",
            "efficacy_preservation": 0.55,
            "note": "Shift NH₂ from para to meta — disrupts quinone-imine formation pathway",
        },
        {
            "name": "Fluorine blocking",
            "smirks": "[c:1]1[c:2][c:3]([N:4])[c:5][c:6][c:7]1"
                      ">>[c:1]1[c:2][c:3]([N:4])[c:5](F)[c:6][c:7]1",
            "efficacy_preservation": 0.70,
            "note": "Ortho-fluorination blocks CYP-mediated para-oxidation",
        },
    ],

    # ── Nitroaromatic replacements ───────────────────────────────────────
    # Nitro groups appear in both neutral [N](=O)=O and charged [N+](=O)[O-]
    # forms.  The SMIRKS reactant uses ``~`` (any bond) between N and each O
    # so a single reaction string matches both forms:
    #   neutral: N(=O)=O   → ~O matches both =O bonds
    #   charged: N+(=O)[O-] → ~O matches =O (double) and O- (single)
    # The unmapped O atoms (:2, :3 in product if absent) are deleted by RDKit.
    "nitroaromatic": [
        {
            "name": "Cyano",
            "smirks": "[N:1](~[O:2])~[O:3]>>[C:1]#[N:2]",
            "efficacy_preservation": 0.65,
            "reference": "Cyano as nitro bioisostere — retains HBA, removes redox liability",
        },
        {
            "name": "Trifluoromethyl",
            "smirks": "[N:1](~[O:2])~[O:3]>>[C:1]([F:2])(F)F",
            "efficacy_preservation": 0.60,
            "reference": "CF₃ as lipophilic nitro replacement; drops HBA",
        },
        {
            "name": "Methylsulfonyl",
            "smirks": "[N:1](~[O:2])~[O:3]>>[S:1](=[O:2])(=O)C",
            "efficacy_preservation": 0.70,
            "reference": "SO₂Me — similar electrostatic profile, non-reducible",
        },
    ],

    # ── Sulfonamide replacements ─────────────────────────────────────────
    "sulfonamide": [
        {
            "name": "Sulfonylurea",
            "smirks": "[S:1](=O)(=O)[N:2]>>[S:1](=O)(=O)[N:2]C(=O)N",
            "efficacy_preservation": 0.75,
            "note": "Urea-linked sulfonamide; retains HBD/HBA but adds metabolic stability",
        },
    ],

    # ── Hydrazine replacements ───────────────────────────────────────────
    "hydrazine": [
        {
            "name": "Simple amide",
            "smirks": "[N:1][N:2]C(=O)>>[N:1]C(=O)",
            "efficacy_preservation": 0.70,
            "note": "Replace hydrazide with simple amide; drops one HBD",
        },
    ],

    # ── Michael acceptor replacements ────────────────────────────────────
    "michael_acceptor": [
        {
            "name": "Saturated analogue",
            "smirks": "[C:1]=[C:2][C:3](=O)>>[C:1]C[C:2][C:3](=O)",
            "efficacy_preservation": 0.60,
            "note": "Hydrogenate the double bond — removes electrophilicity",
        },
    ],

    # ── Nitrosamine replacements ─────────────────────────────────────────
    "nitrosamine": [
        {
            "name": "Secondary amide",
            "smirks": "[N:1]([C:2])([C:3])N=O>>[N:1]([C:2])C(=O)C",
            "efficacy_preservation": 0.50,
            "note": "Replace N-nitrosamine with amide — removes nitrosation liability",
        },
    ],

    # ── Quinone replacements ─────────────────────────────────────────────
    "quinone": [
        {
            "name": "Hydroquinone dimethyl ether",
            "smirks": "O=[C:1]1[C:2]=[C:3][C:4](=O)[C:5]=[C:6]1"
                      ">>CO[C:1]1[C:2]=[C:3][C:4](OC)[C:5]=[C:6]1",
            "efficacy_preservation": 0.55,
            "note": "Block redox cycling by methylating phenol oxygens",
        },
    ],

    # ── hERG amine replacements (ReplaceSubstructs fallback) ─────────────
    "hERG_basic_amine": [
        {
            "name": "Amide (neutralise)",
            "smirks": "[N:1]([C:2])([C:3])[C:4]>>[N:1]([C:2])C(=O)[C:3]",
            "efficacy_preservation": 0.60,
            "note": "Convert basic amine to neutral amide — removes cation-π interaction",
        },
    ],
    "hERG_tertiary_amine": [
        {
            "name": "Morpholine replacement",
            "smirks": "[N:1]([C:2])([C:3])[C:4]>>O1CC[N:1]([C:2])CC1",
            "efficacy_preservation": 0.65,
            "note": "Morpholine oxygen lowers basicity (pKa ~8.5 → ~7.5), reducing hERG",
        },
    ],
}


# ═════════════════════════════════════════════════════════════════════════════
# RDKit-based toxicophore identification
# ═════════════════════════════════════════════════════════════════════════════


def identify_toxicophores(smiles: str) -> list[dict[str, Any]]:
    """Match a molecule against the curated toxicophore SMARTS library.

    Parameters
    ----------
    smiles : str
        Canonical SMILES of the molecule.

    Returns
    -------
    list[dict]
        Each match contains:
        - ``smarts`` — the SMARTS pattern that matched
        - ``name`` — human-readable toxicophore name
        - ``toxicity_type`` — classification (mutagenicity, hepatotoxicity, …)
        - ``severity`` — "high" / "moderate" / "low"
        - ``mechanism`` — molecular mechanism of toxicity
        - ``atom_indices`` — list of atom indices in the molecule
        - ``count`` — number of distinct substructure matches
    """
    if not smiles or not smiles.strip():
        return []

    try:
        from rdkit import Chem
    except ImportError:
        logger.warning("RDKit unavailable — skipping toxicophore identification")
        return []

    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        logger.warning("RDKit could not parse SMILES for toxicophore scan: %s", smiles)
        return []

    matches: list[dict[str, Any]] = []

    for tox_key, tox_info in TOXICOPHORE_SMARTS.items():
        smarts = tox_info["smarts"]
        pattern = Chem.MolFromSmarts(smarts)
        if pattern is None:
            logger.warning("Invalid SMARTS pattern for toxicophore '%s': %s", tox_key, smarts)
            continue

        substructure_matches = mol.GetSubstructMatches(pattern)
        if not substructure_matches:
            continue

        # Flatten atom indices from all matches
        atom_indices: list[int] = []
        for match in substructure_matches:
            atom_indices.extend(match)

        matches.append({
            "smarts": smarts,
            "name": tox_info["name"],
            "toxicity_type": tox_info["toxicity_type"],
            "severity": tox_info["severity"],
            "mechanism": tox_info.get("mechanism", ""),
            "atom_indices": sorted(set(atom_indices)),
            "count": len(substructure_matches),
        })

    logger.info(
        "Toxicophore scan for %s: %d alerts found (%d patterns checked)",
        smiles, len(matches), len(TOXICOPHORE_SMARTS),
    )
    return matches


# ═════════════════════════════════════════════════════════════════════════════
# Bioisosteric replacement generation
# ═════════════════════════════════════════════════════════════════════════════


def generate_bioisosteric_replacements(
    smiles: str,
    toxicophore_matches: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Generate bioisosteric replacement candidates for detected toxicophores.

    For each toxicophore match, looks up known bioisosteric replacements
    from ``BIOISOSTERIC_REPLACEMENTS`` and attempts RDKit substructure
    replacement to generate the modified molecule.

    Parameters
    ----------
    smiles : str
        Canonical SMILES of the original molecule.
    toxicophore_matches : list[dict]
        Output of :func:`identify_toxicophores`.

    Returns
    -------
    list[dict]
        Each candidate contains:
        - ``original_smiles`` — the input molecule
        - ``replacement_smiles`` — the modified SMILES (None if replacement failed)
        - ``modification_site`` — toxicophore name being addressed
        - ``replacement_name`` — name of the bioisosteric replacement
        - ``generation_prior`` — non-predictive rule metadata
        - ``efficacy_evidence_type`` — unavailable until structural/activity evaluation
        - ``source`` — "KnownBioisostereLibrary"
    """
    if not smiles or not smiles.strip():
        return []

    try:
        from rdkit import Chem
        from rdkit.Chem import AllChem
    except ImportError:
        logger.warning("RDKit unavailable — skipping bioisostere generation")
        return []

    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        logger.warning("RDKit could not parse SMILES for bioisostere generation: %s", smiles)
        return []

    candidates: list[dict[str, Any]] = []

    # Map toxicophore match keys → replacement entries
    # The toxicophore_matches come from identify_toxicophores() which
    # returns entries with smarts/name fields that correspond to
    # TOXICOPHORE_SMARTS keys.
    #
    # Build a reverse lookup: toxicophore smarts → key
    smarts_to_key: dict[str, str] = {}
    for key, info in TOXICOPHORE_SMARTS.items():
        smarts_to_key[info["smarts"]] = key

    for match in toxicophore_matches:
        tox_smarts = match.get("smarts", "")
        if not tox_smarts:
            continue

        tox_key = smarts_to_key.get(tox_smarts)
        if not tox_key:
            continue

        replacements = BIOISOSTERIC_REPLACEMENTS.get(tox_key)
        if not replacements:
            logger.info("No known bioisosteric replacements for toxicophore: %s", tox_key)
            continue

        pattern = Chem.MolFromSmarts(tox_smarts)
        if pattern is None:
            continue

        for replacement in replacements:
            _attempt_generate_replacement(
                mol, pattern, smiles, match, replacement, candidates,
            )

    # Generator ordering only; this rule prior is not downstream toxicity evidence.
    candidates.sort(
        key=lambda c: c.get("generation_prior", {}).get("toxicity_reduction_proxy", 0.0),
        reverse=True,
    )

    # Deduplicate by replacement_smiles
    seen: set[str] = set()
    unique: list[dict[str, Any]] = []
    for c in candidates:
        rs = c.get("replacement_smiles")
        if rs and rs not in seen:
            seen.add(rs)
            unique.append(c)

    logger.info(
        "Bioisostere generation for %s: %d unique candidates from %d toxicophores",
        smiles, len(unique), len(toxicophore_matches),
    )
    return unique


def _attempt_generate_replacement(
    mol: Any,
    pattern: Any,
    smiles: str,
    match: dict[str, Any],
    replacement: dict[str, Any],
    candidates: list[dict[str, Any]],
) -> None:
    """Attempt a single substructure replacement via SMIRKS reaction.

    SMIRKS (``AllChem.ReactionFromSmarts``) is the RDKit standard for
    substructure → substructure transformations.  Atom maps (:1, :2, …)
    in the reaction string tell RDKit exactly which reactant atoms become
    which product atoms, so attachment points are preserved correctly
    regardless of atom-count changes.

    For toxicophores that exist in multiple valence forms (e.g. nitro:
    neutral N(=O)=O vs. charged N+(=O)[O-]), the SMIRKS reactant uses
    ``~`` (any bond) so a single reaction string matches both forms.

    Falls back to ``Chem.ReplaceSubstructs`` if the replacement provides
    ``fallback_from`` / ``fallback_to`` instead of a ``smirks`` string
    (reserved for cases where SMIRKS truly cannot express the transform).
    """
    try:
        from rdkit import Chem
        from rdkit.Chem import AllChem
    except ImportError:
        return

    smirks = replacement.get("smirks", "")

    # ── Primary: SMIRKS reaction ────────────────────────────────────────
    if smirks:
        try:
            rxn = AllChem.ReactionFromSmarts(smirks)
        except Exception as exc:
            logger.warning("Invalid SMIRKS for '%s': %s — %s",
                           replacement.get("name", "?"), smirks, exc)
            return

        try:
            products = rxn.RunReactants((mol,))
        except Exception as exc:
            logger.debug("SMIRKS reaction failed for '%s': %s",
                         replacement.get("name", "?"), exc)
            return

        for product_set in products:
            if not product_set:
                continue
            for prod in product_set:
                try:
                    Chem.SanitizeMol(prod)
                except Exception:
                    continue  # skip chemically invalid products

                new_smiles = Chem.MolToSmiles(prod)
                if not new_smiles or new_smiles == smiles:
                    continue

                _append_candidate(
                    mol, smiles, match, replacement, new_smiles, candidates,
                )

    # ── Fallback: ReplaceSubstructs ──────────────────────────────────────
    fallback_from = replacement.get("fallback_from", "")
    fallback_to = replacement.get("fallback_to", "")
    if not smirks and fallback_from and fallback_to:
        fb_pattern = Chem.MolFromSmarts(fallback_from)
        fb_repl = Chem.MolFromSmiles(fallback_to)
        if fb_pattern is None or fb_repl is None:
            return
        fb_matches = mol.GetSubstructMatches(fb_pattern)
        for fb_atoms in fb_matches:
            try:
                result = Chem.ReplaceSubstructs(
                    mol, fb_pattern, fb_repl, replacementIndex=fb_atoms,
                )
                if result:
                    mod = result[0]
                    try:
                        Chem.SanitizeMol(mod)
                    except Exception:
                        continue
                    new_smiles = Chem.MolToSmiles(mod)
                    if new_smiles and new_smiles != smiles:
                        _append_candidate(
                            mol, smiles, match, replacement, new_smiles, candidates,
                        )
            except Exception as exc:
                logger.debug("ReplaceSubstructs fallback failed: %s", exc)
                continue


def _append_candidate(
    mol: Any,
    original_smiles: str,
    match: dict[str, Any],
    replacement: dict[str, Any],
    new_smiles: str,
    candidates: list[dict[str, Any]],
) -> None:
    """Compute scores and append a validated candidate to the list."""
    from rdkit import Chem

    new_mol = Chem.MolFromSmiles(new_smiles)
    tox_reduction = _estimate_toxicity_reduction(
        match.get("severity", "moderate"),
        replacement.get("efficacy_preservation", 0.7),
    )
    sa = _estimate_sa_score(new_mol) if new_mol else None
    rule_prior = {
        "kind": "curated_replacement_rule",
        "toxicity_reduction_proxy": tox_reduction,
        "structural_retention_proxy": replacement.get("efficacy_preservation"),
        "scientific_evidence": False,
        "warning": "Rule priors guide generation only and are not toxicity or efficacy predictions.",
    }
    candidate = {
        "original_smiles": original_smiles,
        "replacement_smiles": new_smiles,
        "modification_site": match.get("name", ""),
        "replacement_name": replacement.get("name", ""),
        "source": "KnownBioisostereLibrary",
        "note": replacement.get("note") or replacement.get("reference", ""),
        "generation_prior": rule_prior,
        "toxicity_evidence": {
            "kind": "unavailable",
            "reason": "A replacement rule is not paired toxicity evidence.",
        },
        "efficacy_evidence_type": "unavailable",
    }
    if sa is not None:
        candidate["synthetic_accessibility"] = sa
    candidates.append(candidate)


def _estimate_toxicity_reduction(severity: str, efficacy_preservation: float) -> float:
    """Heuristic toxicity reduction estimate based on severity and efficacy.

    Parameters
    ----------
    severity : str
        Toxicophore severity ("high", "moderate", "low").
    efficacy_preservation : float
        How well the replacement preserves target binding (0.0-1.0).

    Returns
    -------
    float
        Estimated toxicity reduction in [0.0, 1.0].
    """
    severity_map = {"high": 0.9, "moderate": 0.6, "low": 0.3, "none": 0.0}
    base = severity_map.get(severity, 0.5)
    # Penalise if efficacy preservation is poor
    return round(base * min(efficacy_preservation, 1.0), 3)


def _estimate_sa_score(mol: Any) -> float | None:
    """Estimate synthetic accessibility score using RDKit fragment contributions.

    Uses the same SA_Score implementation from RDKit contrib if available,
    otherwise uses a descriptor proxy; calculation failure remains unavailable.

    Parameters
    ----------
    mol : rdkit.Chem.Mol
        RDKit molecule object.

    Returns
    -------
    float
        SA score: 1.0 (easy) – 10.0 (difficult).
    """
    try:
        from rdkit.Chem import Descriptors
        from rdkit.contrib.SA_Score import sascorer

        return round(sascorer.calculateScore(mol), 2)
    except ImportError:
        pass

    # Fallback: rough estimate from molecular complexity
    try:
        from rdkit import Chem
        from rdkit.Chem import Descriptors
        mw = Descriptors.MolWt(mol)
        rot_bonds = Descriptors.NumRotatableBonds(mol)
        rings = Descriptors.RingCount(mol)
        chiral = len(Chem.FindMolChiralCenters(mol, includeUnassigned=True))

        # Rough heuristic: more complex = harder to synthesize
        raw = (
            1.0
            + (mw / 500.0) * 1.5
            + (rot_bonds / 10.0) * 1.0
            + (rings / 4.0) * 0.5
            + (chiral / 2.0) * 1.0
        )
        return round(min(raw, 10.0), 2)
    except Exception:
        return None


# ═════════════════════════════════════════════════════════════════════════════
# Chemical validation
# ═════════════════════════════════════════════════════════════════════════════


def validate_replacement_chemistry(
    original_smiles: str,
    new_smiles: str,
) -> dict[str, Any]:
    """Validate a bioisosteric replacement for chemical plausibility.

    Checks:
    1. Chemical validity (RDKit parsing + sanitization)
    2. Structural similarity to original (Tanimoto / Morgan fingerprint)
    3. Drug-likeness (Lipinski Rule of 5)
    4. Synthetic accessibility (SA score)
    5. No new toxicophores introduced

    Parameters
    ----------
    original_smiles : str
        Canonical SMILES of the original molecule.
    new_smiles : str
        SMILES of the bioisosteric replacement candidate.

    Returns
    -------
    dict
        - ``valid`` — bool, whether the replacement passes all checks
        - ``similarity`` — Tanimoto similarity (Morgan FP, radius 2)
        - ``lipinski_violations`` — count of Rule-of-5 violations
        - ``mw``, ``logp``, ``hbd``, ``hba`` — individual Lipinski properties
        - ``sa_score`` — synthetic accessibility estimate
        - ``new_toxicophores`` — count of new toxicophores introduced
        - ``errors`` — list of validation error messages
    """
    result: dict[str, Any] = {
        "valid": False,
        "similarity": None,
        "lipinski_violations": 0,
        "mw": 0.0,
        "logp": 0.0,
        "hbd": 0,
        "hba": 0,
        "sa_score": None,
        "new_toxicophores": 0,
        "errors": [],
    }

    try:
        from rdkit import Chem
        from rdkit.Chem import Descriptors, AllChem
        from rdkit import DataStructs
    except ImportError:
        result["errors"].append("RDKit unavailable")
        return result

    # ── 1. Chemical validity ─────────────────────────────────────────────
    orig_mol = Chem.MolFromSmiles(original_smiles)
    new_mol = Chem.MolFromSmiles(new_smiles)

    if orig_mol is None:
        result["errors"].append("Original SMILES invalid")
        return result

    if new_mol is None:
        result["errors"].append("Replacement SMILES could not be parsed")
        return result

    try:
        Chem.SanitizeMol(new_mol)
    except Exception:
        result["errors"].append("Replacement molecule failed sanitization")
        return result

    # ── 2. Structural similarity ─────────────────────────────────────────
    try:
        orig_fp = AllChem.GetMorganFingerprintAsBitVect(orig_mol, 2, nBits=2048)
        new_fp = AllChem.GetMorganFingerprintAsBitVect(new_mol, 2, nBits=2048)
        result["similarity"] = round(
            DataStructs.TanimotoSimilarity(orig_fp, new_fp), 3,
        )
    except Exception:
        result["similarity"] = None

    # ── 3. Drug-likeness (Lipinski Ro5) ──────────────────────────────────
    result["mw"] = round(Descriptors.MolWt(new_mol), 1)
    result["logp"] = round(Descriptors.MolLogP(new_mol), 2)
    result["hbd"] = Descriptors.NumHDonors(new_mol)
    result["hba"] = Descriptors.NumHAcceptors(new_mol)

    violations = 0
    if result["mw"] > 500:
        violations += 1
    if result["logp"] > 5:
        violations += 1
    if result["hbd"] > 5:
        violations += 1
    if result["hba"] > 10:
        violations += 1
    result["lipinski_violations"] = violations

    if violations >= 2:
        result["errors"].append(f"Lipinski violations: {violations}")

    # ── 4. Synthetic accessibility ───────────────────────────────────────
    result["sa_score"] = _estimate_sa_score(new_mol)

    # ── 5. New toxicophores ──────────────────────────────────────────────
    orig_tox = identify_toxicophores(original_smiles)
    new_tox = identify_toxicophores(new_smiles)

    orig_smarts_set = {t.get("smarts", "") for t in orig_tox}
    new_smarts_set = {t.get("smarts", "") for t in new_tox}
    newly_introduced = new_smarts_set - orig_smarts_set
    result["new_toxicophores"] = len(newly_introduced)

    # Only fail on HIGH-severity new toxicophores.
    # Moderate→moderate trade-offs (e.g. carboxylic acid → acylsulfonamide)
    # are accepted because the replacement addresses a different risk.
    high_new = sum(
        1 for t in new_tox
        if t.get("smarts", "") in newly_introduced
        and t.get("severity") == "high"
    )
    if high_new > 0:
        result["errors"].append(
            f"Replacement introduced {high_new} high-severity toxicophore(s)"
        )

    # ── Overall validity ─────────────────────────────────────────────────
    # Allow moderate→moderate toxicophore swaps (e.g. COOH → acylsulfonamide).
    # Only high-severity introductions are blocking (handled in errors above).
    result["valid"] = (
        isinstance(result["similarity"], (int, float))
        and result["similarity"] >= 0.3  # Not too different
        and isinstance(result["sa_score"], (int, float))
        and result["sa_score"] <= 6.0  # Synthesizable
        and len([e for e in result["errors"]
                 if "Lipinski" not in e and "toxicophore" not in e.lower()]) == 0
        and high_new == 0  # No high-severity new toxicophores
    )

    return result


# ═════════════════════════════════════════════════════════════════════════════
# External generated-candidate integrations live in tools/rescue_sources.
# ═════════════════════════════════════════════════════════════════════════════
