from __future__ import annotations

import re
from typing import Any


TOOL_ADMETLAB = "ADMETlab 3.0"
TOOL_TOXCSM = "toxCSM"
TOOL_PROTOX = "ProTox-3.0"
TOOL_DEEPTOXLAB = "DeepToxLab"
# Legacy label retained only to normalize historical artifacts; no active adapter uses it.
TOOL_ADMETAI = "ADMET-AI"

STRUCTURAL_ALERT_COUNT = 9
OFFICIAL_UNIQUE_ENDPOINT_COUNT = 197


def _normalize_name(value: Any) -> str:
    text = str(value or "").strip().lower()
    text = re.sub(r"[\s\-]+", "_", text)
    return re.sub(r"[^a-z0-9_:]+", "_", text).strip("_")


def _entry(
    canonical_name: str,
    display_name: str,
    category: str,
    source_tools: list[str],
    *,
    score_normalizer: str = "probability",
    merge_enabled: bool = True,
    count_toward_total: bool = True,
    aliases: dict[str, list[str]] | None = None,
) -> dict[str, Any]:
    return {
        "canonical_name": canonical_name,
        "display_name": display_name,
        "category": category,
        "kind": "toxicity_endpoint",
        "merge_enabled": merge_enabled,
        "count_toward_total": count_toward_total,
        "score_normalizer": score_normalizer,
        "aliases": aliases or {"default": [canonical_name]},
        "source_tools": list(source_tools),
    }


COMPATIBILITY_ENDPOINTS: dict[str, dict[str, Any]] = {
    "hepatotoxicity": _entry(
        "hepatotoxicity",
        "Hepatotoxicity (compatibility alias)",
        "compatibility_alias",
        [TOOL_ADMETLAB, TOOL_TOXCSM, TOOL_PROTOX, TOOL_DEEPTOXLAB, TOOL_ADMETAI],
        count_toward_total=False,
        aliases={
            TOOL_ADMETLAB: ["hepatotoxicity", "human hepatotoxicity"],
            TOOL_TOXCSM: ["hepatotoxicity"],
            TOOL_PROTOX: ["hepatotoxicity"],
            TOOL_DEEPTOXLAB: ["hepatotoxicity"],
            "default": ["hepatotoxicity", "dili", "hepato", "hepatotoxic"],
        },
    ),
    "herg": _entry(
        "herg",
        "hERG (compatibility alias)",
        "compatibility_alias",
        [TOOL_ADMETLAB, TOOL_TOXCSM, TOOL_DEEPTOXLAB, TOOL_ADMETAI],
        count_toward_total=False,
        aliases={
            TOOL_ADMETLAB: ["herg"],
            TOOL_TOXCSM: ["herg"],
            TOOL_DEEPTOXLAB: ["herg"],
            "default": ["herg"],
        },
    ),
    "ames": _entry(
        "ames",
        "AMES (compatibility alias)",
        "compatibility_alias",
        [TOOL_ADMETLAB, TOOL_TOXCSM, TOOL_DEEPTOXLAB, TOOL_ADMETAI],
        count_toward_total=False,
        aliases={
            TOOL_ADMETLAB: ["ames"],
            TOOL_TOXCSM: ["ames"],
            TOOL_DEEPTOXLAB: ["ames"],
            "default": ["ames", "mutagenicity"],
        },
    ),
    "acute_oral_ld50_mg_per_kg": _entry(
        "acute_oral_ld50_mg_per_kg",
        "Acute oral LD50 (compatibility alias)",
        "compatibility_alias",
        [TOOL_PROTOX, TOOL_ADMETAI],
        score_normalizer="mg_per_kg_inverse",
        count_toward_total=False,
        aliases={
            TOOL_PROTOX: ["acute_oral_ld50_mg_per_kg", "oral_ld50_mg_per_kg", "ld50"],
            TOOL_ADMETAI: ["ld50", "ld50_zhu", "ld50 zhu", "acute oral ld50"],
            "default": ["acute_oral_ld50_mg_per_kg", "oral_ld50_mg_per_kg", "ld50"],
        },
    ),
    "acute_toxicity_class": _entry(
        "acute_toxicity_class",
        "Acute toxicity class (compatibility alias)",
        "compatibility_alias",
        [TOOL_PROTOX, TOOL_ADMETAI],
        score_normalizer="tox_class_inverse",
        count_toward_total=False,
        aliases={
            TOOL_PROTOX: ["acute_toxicity_class", "toxicity_class", "tox_class"],
            TOOL_ADMETAI: ["toxicity class", "toxicity_class", "tox class", "tox_class"],
            "default": ["acute_toxicity_class", "toxicity_class", "tox_class"],
        },
    ),
}


OFFICIAL_ENDPOINTS: dict[str, dict[str, Any]] = {
    "carcinogenicity": _entry("carcinogenicity", "Carcinogenicity", "basic_general_toxicity", [TOOL_DEEPTOXLAB, TOOL_ADMETLAB, TOOL_TOXCSM, TOOL_PROTOX, TOOL_ADMETAI]),
    "developmental_toxicity": _entry("developmental_toxicity", "Developmental toxicity", "basic_general_toxicity", [TOOL_DEEPTOXLAB]),
    "genotoxicity": _entry("genotoxicity", "Genotoxicity", "basic_general_toxicity", [TOOL_DEEPTOXLAB, TOOL_ADMETLAB]),
    "reproductive_toxicity": _entry("reproductive_toxicity", "Reproductive toxicity (ReproTox)", "basic_general_toxicity", [TOOL_DEEPTOXLAB]),
    "respiratory_toxicity": _entry("respiratory_toxicity", "Respiratory toxicity (RespiraTox)", "basic_general_toxicity", [TOOL_DEEPTOXLAB, TOOL_ADMETLAB, TOOL_TOXCSM, TOOL_PROTOX]),
    "neurotoxicity": _entry("neurotoxicity", "Neurotoxicity", "basic_general_toxicity", [TOOL_DEEPTOXLAB, TOOL_ADMETLAB, TOOL_PROTOX]),
    "hemolytic_toxicity": _entry("hemolytic_toxicity", "Hemolytic toxicity", "basic_general_toxicity", [TOOL_DEEPTOXLAB]),
    "mitochondrial_toxicity": _entry("mitochondrial_toxicity", "Mitochondrial toxicity", "basic_general_toxicity", [TOOL_DEEPTOXLAB]),
    "fdamdd": _entry("fdamdd", "FDAMDD", "basic_general_toxicity", [TOOL_DEEPTOXLAB, TOOL_ADMETLAB]),
    "ames_ta97": _entry("ames_ta97", "AMES TA97", "basic_general_toxicity", [TOOL_DEEPTOXLAB]),
    "ames_ta97_plus_s9": _entry("ames_ta97_plus_s9", "AMES TA97 (+S9)", "basic_general_toxicity", [TOOL_DEEPTOXLAB]),
    "ames_ta98": _entry("ames_ta98", "AMES TA98", "basic_general_toxicity", [TOOL_DEEPTOXLAB]),
    "ames_ta98_plus_s9": _entry("ames_ta98_plus_s9", "AMES TA98 (+S9)", "basic_general_toxicity", [TOOL_DEEPTOXLAB]),
    "ames_ta100": _entry("ames_ta100", "AMES TA100", "basic_general_toxicity", [TOOL_DEEPTOXLAB]),
    "ames_ta100_plus_s9": _entry("ames_ta100_plus_s9", "AMES TA100 (+S9)", "basic_general_toxicity", [TOOL_DEEPTOXLAB]),
    "ames_ta102": _entry("ames_ta102", "AMES TA102", "basic_general_toxicity", [TOOL_DEEPTOXLAB]),
    "ames_ta102_plus_s9": _entry("ames_ta102_plus_s9", "AMES TA102 (+S9)", "basic_general_toxicity", [TOOL_DEEPTOXLAB]),
    "ames_ta104": _entry("ames_ta104", "AMES TA104", "basic_general_toxicity", [TOOL_DEEPTOXLAB]),
    "ames_ta104_plus_s9": _entry("ames_ta104_plus_s9", "AMES TA104 (+S9)", "basic_general_toxicity", [TOOL_DEEPTOXLAB]),
    "ames_ta1535": _entry("ames_ta1535", "AMES TA1535", "basic_general_toxicity", [TOOL_DEEPTOXLAB]),
    "ames_ta1535_plus_s9": _entry("ames_ta1535_plus_s9", "AMES TA1535 (+S9)", "basic_general_toxicity", [TOOL_DEEPTOXLAB]),
    "ames_ta1537": _entry("ames_ta1537", "AMES TA1537", "basic_general_toxicity", [TOOL_DEEPTOXLAB]),
    "ames_ta1537_plus_s9": _entry("ames_ta1537_plus_s9", "AMES TA1537 (+S9)", "basic_general_toxicity", [TOOL_DEEPTOXLAB]),
    "ames_ta1538": _entry("ames_ta1538", "AMES TA1538", "basic_general_toxicity", [TOOL_DEEPTOXLAB]),
    "ames_ta1538_plus_s9": _entry("ames_ta1538_plus_s9", "AMES TA1538 (+S9)", "basic_general_toxicity", [TOOL_DEEPTOXLAB]),
    "rat_oral_acute_toxicity": _entry("rat_oral_acute_toxicity", "Rat Oral Acute Toxicity", "basic_general_toxicity", [TOOL_DEEPTOXLAB, TOOL_ADMETLAB, TOOL_PROTOX]),
    "rat_oral_acute_toxicity_ld50": _entry("rat_oral_acute_toxicity_ld50", "Rat Oral Acute Toxicity (LD50)", "basic_general_toxicity", [TOOL_DEEPTOXLAB, TOOL_TOXCSM, TOOL_PROTOX], score_normalizer="mg_per_kg_inverse"),
    "rat_oral_chronic_toxicity_loael": _entry("rat_oral_chronic_toxicity_loael", "Rat Oral Chronic Toxicity (LOAEL)", "basic_general_toxicity", [TOOL_DEEPTOXLAB, TOOL_TOXCSM]),
    "mrtd": _entry("mrtd", "MRTD", "basic_general_toxicity", [TOOL_DEEPTOXLAB, TOOL_TOXCSM]),
    "dili": _entry("dili", "DILI", "organ_toxicity", [TOOL_DEEPTOXLAB, TOOL_ADMETLAB, TOOL_ADMETAI]),
    "hepatotoxicity_i": _entry("hepatotoxicity_i", "Hepatotoxicity I", "organ_toxicity", [TOOL_DEEPTOXLAB, TOOL_TOXCSM, TOOL_PROTOX]),
    "hepatotoxicity_ii": _entry("hepatotoxicity_ii", "Hepatotoxicity II", "organ_toxicity", [TOOL_DEEPTOXLAB, TOOL_TOXCSM]),
    "nephrotoxicity": _entry("nephrotoxicity", "Nephrotoxicity", "organ_toxicity", [TOOL_DEEPTOXLAB, TOOL_ADMETLAB, TOOL_PROTOX]),
    "arrhythmia": _entry("arrhythmia", "Arrhythmia", "organ_toxicity", [TOOL_DEEPTOXLAB]),
    "cardiac_failure": _entry("cardiac_failure", "Cardiac failure", "organ_toxicity", [TOOL_DEEPTOXLAB]),
    "myocardial_infarction": _entry("myocardial_infarction", "Myocardial infarction", "organ_toxicity", [TOOL_DEEPTOXLAB]),
    "nav1_5": _entry("nav1_5", "NaV1.5", "organ_toxicity", [TOOL_DEEPTOXLAB]),
    "cav1_2": _entry("cav1_2", "CaV1.2", "organ_toxicity", [TOOL_DEEPTOXLAB]),
    "herg_i": _entry("herg_i", "hERG I", "organ_toxicity", [TOOL_DEEPTOXLAB, TOOL_TOXCSM]),
    "herg_ii": _entry("herg_ii", "hERG II", "organ_toxicity", [TOOL_DEEPTOXLAB, TOOL_TOXCSM]),
    "herg_iii": _entry("herg_iii", "hERG III", "organ_toxicity", [TOOL_DEEPTOXLAB]),
    "hypertension": _entry("hypertension", "Hypertension", "organ_toxicity", [TOOL_DEEPTOXLAB]),
    "hematotoxicity": _entry("hematotoxicity", "Hematotoxicity", "organ_toxicity", [TOOL_DEEPTOXLAB, TOOL_ADMETLAB]),
    "rhabdomyolysis": _entry("rhabdomyolysis", "Rhabdomyolysis", "organ_toxicity", [TOOL_DEEPTOXLAB]),
    "ototoxicity": _entry("ototoxicity", "Ototoxicity", "organ_toxicity", [TOOL_DEEPTOXLAB, TOOL_ADMETLAB]),
    "skin_sensitization": _entry("skin_sensitization", "Skin sensitization", "organ_toxicity", [TOOL_DEEPTOXLAB, TOOL_ADMETLAB, TOOL_TOXCSM, TOOL_ADMETAI]),
    "eye_corrosion": _entry("eye_corrosion", "Eye corrosion", "organ_toxicity", [TOOL_DEEPTOXLAB, TOOL_ADMETLAB, TOOL_TOXCSM]),
    "eye_irritation": _entry("eye_irritation", "Eye irritation", "organ_toxicity", [TOOL_DEEPTOXLAB, TOOL_ADMETLAB, TOOL_TOXCSM]),
    "clinical_trials_outcome": _entry("clinical_trials_outcome", "Clinical trials outcome", "clinical_toxicity", [TOOL_DEEPTOXLAB, TOOL_PROTOX, TOOL_ADMETAI]),
    "fda_approval": _entry("fda_approval", "FDA approval", "clinical_toxicity", [TOOL_DEEPTOXLAB]),
    "cardiac_disorders": _entry("cardiac_disorders", "Cardiac disorders", "clinical_toxicity", [TOOL_DEEPTOXLAB]),
    "hepatobiliary_disorders": _entry("hepatobiliary_disorders", "Hepatobiliary disorders", "clinical_toxicity", [TOOL_DEEPTOXLAB]),
    "renal_disorders": _entry("renal_disorders", "Renal disorders", "clinical_toxicity", [TOOL_DEEPTOXLAB]),
    "reproductive_disorders": _entry("reproductive_disorders", "Reproductive disorders", "clinical_toxicity", [TOOL_DEEPTOXLAB]),
    "respiratory_disorders": _entry("respiratory_disorders", "Respiratory disorders", "clinical_toxicity", [TOOL_DEEPTOXLAB]),
    "ear_disorders": _entry("ear_disorders", "Ear disorders", "clinical_toxicity", [TOOL_DEEPTOXLAB]),
    "skin_disorders": _entry("skin_disorders", "Skin disorders", "clinical_toxicity", [TOOL_DEEPTOXLAB]),
    "eye_disorders": _entry("eye_disorders", "Eye disorders", "clinical_toxicity", [TOOL_DEEPTOXLAB]),
    "gastrointestinal_disorders": _entry("gastrointestinal_disorders", "Gastrointestinal disorders", "clinical_toxicity", [TOOL_DEEPTOXLAB]),
    "vascular_disorders": _entry("vascular_disorders", "Vascular disorders", "clinical_toxicity", [TOOL_DEEPTOXLAB]),
    "blood_disorders": _entry("blood_disorders", "Blood disorders", "clinical_toxicity", [TOOL_DEEPTOXLAB]),
    "nervous_system_disorders": _entry("nervous_system_disorders", "Nervous system disorders", "clinical_toxicity", [TOOL_DEEPTOXLAB]),
    "psychiatric_disorders": _entry("psychiatric_disorders", "Psychiatric disorders", "clinical_toxicity", [TOOL_DEEPTOXLAB]),
    "endocrine_disorders": _entry("endocrine_disorders", "Endocrine disorders", "clinical_toxicity", [TOOL_DEEPTOXLAB]),
    "immune_disorders": _entry("immune_disorders", "Immune disorders", "clinical_toxicity", [TOOL_DEEPTOXLAB]),
    "genetic_disorders": _entry("genetic_disorders", "Genetic disorders", "clinical_toxicity", [TOOL_DEEPTOXLAB]),
    "tumors": _entry("tumors", "Tumors", "clinical_toxicity", [TOOL_DEEPTOXLAB]),
    "infections_and_infestations": _entry("infections_and_infestations", "Infections and infestations", "clinical_toxicity", [TOOL_DEEPTOXLAB]),
    "metabolism_disorders": _entry("metabolism_disorders", "Metabolism disorders", "clinical_toxicity", [TOOL_DEEPTOXLAB]),
    "musculoskeletal_disorders": _entry("musculoskeletal_disorders", "Musculoskeletal disorders", "clinical_toxicity", [TOOL_DEEPTOXLAB]),
    "pregnancy_conditions": _entry("pregnancy_conditions", "Pregnancy conditions", "clinical_toxicity", [TOOL_DEEPTOXLAB]),
    "injuries": _entry("injuries", "Injuries", "clinical_toxicity", [TOOL_DEEPTOXLAB]),
    "general_conditions": _entry("general_conditions", "General conditions", "clinical_toxicity", [TOOL_DEEPTOXLAB]),
    "social_conditions": _entry("social_conditions", "Social conditions", "clinical_toxicity", [TOOL_DEEPTOXLAB]),
    "investigations": _entry("investigations", "Investigations", "clinical_toxicity", [TOOL_DEEPTOXLAB]),
    "product_issues": _entry("product_issues", "Product issues", "clinical_toxicity", [TOOL_DEEPTOXLAB]),
    "medical_procedures": _entry("medical_procedures", "Medical procedures", "clinical_toxicity", [TOOL_DEEPTOXLAB]),
    "adora1": _entry("adora1", "ADORA1", "off_target_effects", [TOOL_DEEPTOXLAB]),
    "adora2a": _entry("adora2a", "ADORA2A", "off_target_effects", [TOOL_DEEPTOXLAB, TOOL_PROTOX]),
    "adora3": _entry("adora3", "ADORA3", "off_target_effects", [TOOL_DEEPTOXLAB]),
    "adra1a": _entry("adra1a", "ADRA1A", "off_target_effects", [TOOL_DEEPTOXLAB]),
    "adra2a": _entry("adra2a", "ADRA2A", "off_target_effects", [TOOL_DEEPTOXLAB]),
    "adra2b": _entry("adra2b", "ADRA2B", "off_target_effects", [TOOL_DEEPTOXLAB]),
    "adrb1": _entry("adrb1", "ADRB1", "off_target_effects", [TOOL_DEEPTOXLAB]),
    "adrb2": _entry("adrb2", "ADRB2", "off_target_effects", [TOOL_DEEPTOXLAB, TOOL_PROTOX]),
    "adrb3": _entry("adrb3", "ADRB3", "off_target_effects", [TOOL_DEEPTOXLAB]),
    "agtr1": _entry("agtr1", "AGTR1", "off_target_effects", [TOOL_DEEPTOXLAB]),
    "ar": _entry("ar", "AR", "off_target_effects", [TOOL_DEEPTOXLAB, TOOL_PROTOX]),
    "bdkrb2": _entry("bdkrb2", "BDKRB2", "off_target_effects", [TOOL_DEEPTOXLAB]),
    "cckar": _entry("cckar", "CCKAR", "off_target_effects", [TOOL_DEEPTOXLAB]),
    "chrm1": _entry("chrm1", "CHRM1", "off_target_effects", [TOOL_DEEPTOXLAB]),
    "chrm2": _entry("chrm2", "CHRM2", "off_target_effects", [TOOL_DEEPTOXLAB]),
    "chrm3": _entry("chrm3", "CHRM3", "off_target_effects", [TOOL_DEEPTOXLAB]),
    "drd1": _entry("drd1", "DRD1", "off_target_effects", [TOOL_DEEPTOXLAB]),
    "drd2": _entry("drd2", "DRD2", "off_target_effects", [TOOL_DEEPTOXLAB]),
    "ednra": _entry("ednra", "EDNRA", "off_target_effects", [TOOL_DEEPTOXLAB]),
    "ednrb": _entry("ednrb", "EDNRB", "off_target_effects", [TOOL_DEEPTOXLAB]),
    "gabra1": _entry("gabra1", "GABRA1", "off_target_effects", [TOOL_DEEPTOXLAB]),
    "hrh1": _entry("hrh1", "HRH1", "off_target_effects", [TOOL_DEEPTOXLAB, TOOL_PROTOX]),
    "hrh2": _entry("hrh2", "HRH2", "off_target_effects", [TOOL_DEEPTOXLAB]),
    "htr1a": _entry("htr1a", "HTR1A", "off_target_effects", [TOOL_DEEPTOXLAB]),
    "htr2a": _entry("htr2a", "HTR2A", "off_target_effects", [TOOL_DEEPTOXLAB]),
    "htr2b": _entry("htr2b", "HTR2B", "off_target_effects", [TOOL_DEEPTOXLAB]),
    "htr2c": _entry("htr2c", "HTR2C", "off_target_effects", [TOOL_DEEPTOXLAB]),
    "htr3a": _entry("htr3a", "HTR3A", "off_target_effects", [TOOL_DEEPTOXLAB]),
    "maoa": _entry("maoa", "MAOA", "off_target_effects", [TOOL_DEEPTOXLAB, TOOL_PROTOX]),
    "npy1r": _entry("npy1r", "NPY1R", "off_target_effects", [TOOL_DEEPTOXLAB]),
    "oprd1": _entry("oprd1", "OPRD1", "off_target_effects", [TOOL_DEEPTOXLAB]),
    "oprk1": _entry("oprk1", "OPRK1", "off_target_effects", [TOOL_DEEPTOXLAB, TOOL_PROTOX]),
    "oprm1": _entry("oprm1", "OPRM1", "off_target_effects", [TOOL_DEEPTOXLAB, TOOL_PROTOX]),
    "pde3": _entry("pde3", "PDE3", "off_target_effects", [TOOL_DEEPTOXLAB]),
    "a549": _entry("a549", "A549", "cell_line_toxicity", [TOOL_DEEPTOXLAB, TOOL_ADMETLAB]),
    "bjelr": _entry("bjelr", "BJeLR", "cell_line_toxicity", [TOOL_DEEPTOXLAB]),
    "ba_f3": _entry("ba_f3", "Ba/F3", "cell_line_toxicity", [TOOL_DEEPTOXLAB]),
    "h1299": _entry("h1299", "H1299", "cell_line_toxicity", [TOOL_DEEPTOXLAB]),
    "h69ar": _entry("h69ar", "H69AR", "cell_line_toxicity", [TOOL_DEEPTOXLAB]),
    "hek293": _entry("hek293", "HEK293", "cell_line_toxicity", [TOOL_DEEPTOXLAB, TOOL_ADMETLAB]),
    "hepg2": _entry("hepg2", "HEPG2", "cell_line_toxicity", [TOOL_DEEPTOXLAB]),
    "hmle_sh_ecad": _entry("hmle_sh_ecad", "HMLE_sh_Ecad", "cell_line_toxicity", [TOOL_DEEPTOXLAB]),
    "hpde_c7": _entry("hpde_c7", "HPDE-C7", "cell_line_toxicity", [TOOL_DEEPTOXLAB]),
    "ht1080": _entry("ht1080", "HT1080", "cell_line_toxicity", [TOOL_DEEPTOXLAB]),
    "huvec": _entry("huvec", "HUVEC", "cell_line_toxicity", [TOOL_DEEPTOXLAB]),
    "iec_6": _entry("iec_6", "IEC-6", "cell_line_toxicity", [TOOL_DEEPTOXLAB]),
    "jurkat": _entry("jurkat", "Jurkat", "cell_line_toxicity", [TOOL_DEEPTOXLAB]),
    "kkleb": _entry("kkleb", "KKLEB", "cell_line_toxicity", [TOOL_DEEPTOXLAB]),
    "ll47": _entry("ll47", "LL47", "cell_line_toxicity", [TOOL_DEEPTOXLAB]),
    "immune_cell_cytotoxicity": _entry("immune_cell_cytotoxicity", "Immune cell cytotoxicity", "cell_line_toxicity", [TOOL_DEEPTOXLAB]),
    "sk_br_3": _entry("sk_br_3", "SK-BR-3", "cell_line_toxicity", [TOOL_DEEPTOXLAB]),
    "nr_ar": _entry("nr_ar", "NR-AR", "pathway_toxicity", [TOOL_DEEPTOXLAB, TOOL_ADMETLAB, TOOL_TOXCSM, TOOL_PROTOX, TOOL_ADMETAI]),
    "nr_ar_lbd": _entry("nr_ar_lbd", "NR-AR-LBD", "pathway_toxicity", [TOOL_DEEPTOXLAB, TOOL_ADMETLAB, TOOL_TOXCSM, TOOL_PROTOX, TOOL_ADMETAI]),
    "nr_ahr": _entry("nr_ahr", "NR-AhR", "pathway_toxicity", [TOOL_DEEPTOXLAB, TOOL_ADMETLAB, TOOL_TOXCSM, TOOL_PROTOX, TOOL_ADMETAI]),
    "nr_aromatase": _entry("nr_aromatase", "NR-Aromatase", "pathway_toxicity", [TOOL_DEEPTOXLAB, TOOL_ADMETLAB, TOOL_TOXCSM, TOOL_PROTOX, TOOL_ADMETAI]),
    "nr_er": _entry("nr_er", "NR-ER", "pathway_toxicity", [TOOL_DEEPTOXLAB, TOOL_ADMETLAB, TOOL_TOXCSM, TOOL_PROTOX, TOOL_ADMETAI]),
    "nr_er_lbd": _entry("nr_er_lbd", "NR-ER-LBD", "pathway_toxicity", [TOOL_DEEPTOXLAB, TOOL_ADMETLAB, TOOL_TOXCSM, TOOL_PROTOX, TOOL_ADMETAI]),
    "nr_ppar_gamma": _entry("nr_ppar_gamma", "NR-PPAR-gamma", "pathway_toxicity", [TOOL_DEEPTOXLAB, TOOL_ADMETLAB, TOOL_TOXCSM, TOOL_PROTOX, TOOL_ADMETAI]),
    "sr_are": _entry("sr_are", "SR-ARE", "pathway_toxicity", [TOOL_DEEPTOXLAB, TOOL_ADMETLAB, TOOL_TOXCSM, TOOL_PROTOX, TOOL_ADMETAI]),
    "sr_atad5": _entry("sr_atad5", "SR-ATAD5", "pathway_toxicity", [TOOL_DEEPTOXLAB, TOOL_ADMETLAB, TOOL_TOXCSM, TOOL_PROTOX, TOOL_ADMETAI]),
    "sr_hse": _entry("sr_hse", "SR-HSE", "pathway_toxicity", [TOOL_DEEPTOXLAB, TOOL_ADMETLAB, TOOL_TOXCSM, TOOL_PROTOX, TOOL_ADMETAI]),
    "sr_mmp": _entry("sr_mmp", "SR-MMP", "pathway_toxicity", [TOOL_DEEPTOXLAB, TOOL_ADMETLAB, TOOL_TOXCSM, TOOL_PROTOX, TOOL_ADMETAI]),
    "sr_p53": _entry("sr_p53", "SR-p53", "pathway_toxicity", [TOOL_DEEPTOXLAB, TOOL_ADMETLAB, TOOL_TOXCSM, TOOL_PROTOX, TOOL_ADMETAI]),
    "biodegradability": _entry("biodegradability", "Biodegradability", "environmental_toxicity", [TOOL_DEEPTOXLAB, TOOL_TOXCSM]),
    "tetrahymena_pyriformis_igc50": _entry("tetrahymena_pyriformis_igc50", "Tetrahymena pyriformis (IGC50)", "environmental_toxicity", [TOOL_DEEPTOXLAB, TOOL_ADMETLAB, TOOL_TOXCSM]),
    "crustaceans_ec50": _entry("crustaceans_ec50", "Crustaceans (EC50)", "environmental_toxicity", [TOOL_DEEPTOXLAB]),
    "crustaceans_lc50": _entry("crustaceans_lc50", "Crustaceans (LC50)", "environmental_toxicity", [TOOL_DEEPTOXLAB]),
    "bcf": _entry("bcf", "BCF", "environmental_toxicity", [TOOL_DEEPTOXLAB, TOOL_ADMETLAB]),
    "vibrio_fischeri_ibc50": _entry("vibrio_fischeri_ibc50", "Vibrio fischeri (IBC50)", "environmental_toxicity", [TOOL_DEEPTOXLAB]),
    "daphnia_magna_lc50": _entry("daphnia_magna_lc50", "Daphnia magna (LC50)", "environmental_toxicity", [TOOL_DEEPTOXLAB, TOOL_ADMETLAB]),
    "fathead_minnow_lc50": _entry("fathead_minnow_lc50", "Fathead minnow (LC50)", "environmental_toxicity", [TOOL_DEEPTOXLAB, TOOL_ADMETLAB, TOOL_TOXCSM]),
    "algae_ec50": _entry("algae_ec50", "Algae (EC50)", "environmental_toxicity", [TOOL_DEEPTOXLAB]),
    "fish_lc50": _entry("fish_lc50", "Fish (LC50)", "environmental_toxicity", [TOOL_DEEPTOXLAB]),
    "ames_mutagenicity": _entry("ames_mutagenicity", "AMES Mutagenicity", "admetlab_unique", [TOOL_ADMETLAB, TOOL_TOXCSM]),
    "human_hepatotoxicity": _entry("human_hepatotoxicity", "Human Hepatotoxicity", "admetlab_unique", [TOOL_ADMETLAB]),
    "herg_inhibitor": _entry("herg_inhibitor", "hERG inhibitor", "admetlab_unique", [TOOL_ADMETLAB]),
    "herg_inhibitor_10_um": _entry("herg_inhibitor_10_um", "hERG inhibitor 10 um", "admetlab_unique", [TOOL_ADMETLAB]),
    "micronucleus": _entry("micronucleus", "Micronucleus", "toxcsm_unique", [TOOL_TOXCSM]),
    "nr_gr": _entry("nr_gr", "NR-GR", "toxcsm_unique", [TOOL_TOXCSM]),
    "nr_tr": _entry("nr_tr", "NR-TR", "toxcsm_unique", [TOOL_TOXCSM]),
    "avian_toxicity": _entry("avian_toxicity", "Avian toxicity", "toxcsm_unique", [TOOL_TOXCSM]),
    "crustacean_toxicity": _entry("crustacean_toxicity", "Crustacean toxicity", "toxcsm_unique", [TOOL_TOXCSM]),
    "fathead_minnow_toxicity": _entry("fathead_minnow_toxicity", "Fathead Minnow toxicity", "toxcsm_unique", [TOOL_TOXCSM]),
    "honey_bee_toxicity": _entry("honey_bee_toxicity", "Honey Bee toxicity", "toxcsm_unique", [TOOL_TOXCSM]),
    "tetrahymena_pyriformis_toxicity": _entry("tetrahymena_pyriformis_toxicity", "Tetrahymena pyriformis toxicity", "toxcsm_unique", [TOOL_TOXCSM]),
    "cardiotoxicity": _entry("cardiotoxicity", "Cardiotoxicity", "protox_unique", [TOOL_PROTOX]),
    "immunotoxicity": _entry("immunotoxicity", "Immunotoxicity", "protox_unique", [TOOL_PROTOX, TOOL_ADMETLAB]),
    "cytotoxicity": _entry("cytotoxicity", "Cytotoxicity", "protox_unique", [TOOL_PROTOX]),
    "bbb_barrier": _entry("bbb_barrier", "BBB-barrier", "protox_unique", [TOOL_PROTOX]),
    "ecotoxicity": _entry("ecotoxicity", "Ecotoxicity", "protox_unique", [TOOL_PROTOX]),
    "nutritional_toxicity": _entry("nutritional_toxicity", "Nutritional toxicity", "protox_unique", [TOOL_PROTOX]),
    "thr_alpha": _entry("thr_alpha", "THR alpha", "protox_unique", [TOOL_PROTOX]),
    "thr_beta": _entry("thr_beta", "THR beta", "protox_unique", [TOOL_PROTOX]),
    "ttr": _entry("ttr", "TTR", "protox_unique", [TOOL_PROTOX]),
    "ryr": _entry("ryr", "RYR", "protox_unique", [TOOL_PROTOX]),
    "gabar": _entry("gabar", "GABAR", "protox_unique", [TOOL_PROTOX]),
    "nmdar": _entry("nmdar", "NMDAR", "protox_unique", [TOOL_PROTOX]),
    "ampar": _entry("ampar", "AMPAR", "protox_unique", [TOOL_PROTOX]),
    "kar": _entry("kar", "KAR", "protox_unique", [TOOL_PROTOX]),
    "ache": _entry("ache", "AChE", "protox_unique", [TOOL_PROTOX]),
    "car": _entry("car", "CAR", "protox_unique", [TOOL_PROTOX]),
    "pxr": _entry("pxr", "PXR", "protox_unique", [TOOL_PROTOX]),
    "nadhox": _entry("nadhox", "NADHOX", "protox_unique", [TOOL_PROTOX]),
    "vgsc": _entry("vgsc", "VGSC", "protox_unique", [TOOL_PROTOX]),
    "nis": _entry("nis", "NIS", "protox_unique", [TOOL_PROTOX]),
    "cyp1a2": _entry("cyp1a2", "CYP1A2", "protox_unique", [TOOL_PROTOX]),
    "cyp2c19": _entry("cyp2c19", "CYP2C19", "protox_unique", [TOOL_PROTOX]),
    "cyp2c9": _entry("cyp2c9", "CYP2C9", "protox_unique", [TOOL_PROTOX]),
    "cyp2d6": _entry("cyp2d6", "CYP2D6", "protox_unique", [TOOL_PROTOX]),
    "cyp3a4": _entry("cyp3a4", "CYP3A4", "protox_unique", [TOOL_PROTOX]),
    "cyp2e1": _entry("cyp2e1", "CYP2E1", "protox_unique", [TOOL_PROTOX]),
    "crfr1": _entry("crfr1", "CRFR1", "protox_unique", [TOOL_PROTOX]),
    "drd3": _entry("drd3", "DRD3", "protox_unique", [TOOL_PROTOX]),
    "esr1": _entry("esr1", "ESR1", "protox_unique", [TOOL_PROTOX]),
    "esr2": _entry("esr2", "ESR2", "protox_unique", [TOOL_PROTOX]),
    "gcr": _entry("gcr", "GCR", "protox_unique", [TOOL_PROTOX]),
    "nr1i2": _entry("nr1i2", "NR1I2", "protox_unique", [TOOL_PROTOX]),
    "pde4d": _entry("pde4d", "PDE4D", "protox_unique", [TOOL_PROTOX]),
    "pgh1": _entry("pgh1", "PGH1", "protox_unique", [TOOL_PROTOX]),
    "prgr": _entry("prgr", "PRGR", "protox_unique", [TOOL_PROTOX]),
}


ALIAS_OVERRIDES: dict[str, dict[str, list[str]]] = {
    "hepatotoxicity": {TOOL_ADMETAI: ["dili", "drug induced liver injury", "hepatotoxicity"]},
    "herg": {TOOL_ADMETAI: ["herg", "herg blockers", "herg blocker", "herg inhibition"]},
    "ames": {TOOL_ADMETAI: ["ames", "ames toxicity", "ames mutagenicity", "ames_mutagenicity"]},
    "acute_toxicity_class": {TOOL_ADMETAI: ["toxicity class", "toxicity_class", "tox class", "tox_class"]},
    "carcinogenicity": {TOOL_ADMETAI: ["carcinogens_lagunin", "carcinogens lagunin"], TOOL_TOXCSM: ["carcinogenesis"]},
    "respiratory_toxicity": {TOOL_ADMETLAB: ["respiratory toxicity"], TOOL_TOXCSM: ["respiratory_disease", "respiratory disease"], TOOL_PROTOX: ["respiratory toxicity"]},
    "fdamdd": {TOOL_ADMETLAB: ["fda maximum recommended daily dose", "fda maximum recommended daily dose"]},
    "rat_oral_acute_toxicity": {TOOL_ADMETLAB: ["rat oral acute toxicity"], TOOL_PROTOX: ["oral toxicity"]},
    "rat_oral_acute_toxicity_ld50": {TOOL_TOXCSM: ["rat_acute_ld50", "rat (acute, ld50)"], TOOL_PROTOX: ["predicted ld50", "oral_ld50_mg_per_kg", "ld50"]},
    "rat_oral_chronic_toxicity_loael": {TOOL_TOXCSM: ["rat_chronic_oral_loael", "rat (chronic oral, loael)"]},
    "mrtd": {TOOL_TOXCSM: ["maximum_tolerated_dose", "maximum tolerated dose (log mg/kg/day)"]},
    "dili": {TOOL_ADMETAI: ["dili"], TOOL_ADMETLAB: ["drug induced liver injury", "drug-induced liver injury"], TOOL_DEEPTOXLAB: ["dili"]},
    "hepatotoxicity_i": {TOOL_TOXCSM: ["liver_injury_i", "liver injury i"], TOOL_PROTOX: ["hepatotoxicity"]},
    "hepatotoxicity_ii": {TOOL_TOXCSM: ["liver_injury_ii", "liver injury ii"]},
    "nephrotoxicity": {TOOL_ADMETLAB: ["drug induced nephrotoxicity", "drug-induced nephrotoxicity"], TOOL_PROTOX: ["nephrotoxicity"]},
    "herg_i": {TOOL_TOXCSM: ["herg_i", "herg_i inhibitor"], TOOL_DEEPTOXLAB: ["herg_i"]},
    "herg_ii": {TOOL_TOXCSM: ["herg_ii", "herg_ii inhibitor"], TOOL_DEEPTOXLAB: ["herg_ii"]},
    "herg_iii": {TOOL_DEEPTOXLAB: ["herg_iii"]},
    "hematotoxicity": {TOOL_ADMETLAB: ["hematotoxicity"]},
    "ototoxicity": {TOOL_ADMETLAB: ["ototoxicity"]},
    "skin_sensitization": {TOOL_ADMETAI: ["skin_reaction", "skin reaction"], TOOL_ADMETLAB: ["skin sensitization"], TOOL_TOXCSM: ["skin sensitisation"]},
    "eye_corrosion": {TOOL_ADMETLAB: ["eye corrosion"], TOOL_TOXCSM: ["eye corrosion"]},
    "eye_irritation": {TOOL_ADMETLAB: ["eye irritation"], TOOL_TOXCSM: ["eye irritation"]},
    "clinical_trials_outcome": {TOOL_ADMETAI: ["clintox", "clinical toxicity"], TOOL_PROTOX: ["clinical toxicity"]},
    "adora2a": {TOOL_PROTOX: ["aa2ar"]},
    "ar": {TOOL_PROTOX: ["andr"]},
    "adrb2": {TOOL_PROTOX: ["adrb2"]},
    "hrh1": {TOOL_PROTOX: ["hrh1"]},
    "maoa": {TOOL_PROTOX: ["aofa"]},
    "oprk1": {TOOL_PROTOX: ["oprk"]},
    "oprm1": {TOOL_PROTOX: ["oprm"]},
    "a549": {TOOL_ADMETLAB: ["a549 cytotoxicity"]},
    "hek293": {TOOL_ADMETLAB: ["hek293 cytotoxicity", "hek293 cytotoxicity"]},
    "nr_ar": {TOOL_ADMETAI: ["nr-ar", "nr_ar"], TOOL_PROTOX: ["androgen receptor ar"], TOOL_ADMETLAB: ["nr_ar"], TOOL_TOXCSM: ["nr_ar"]},
    "nr_ar_lbd": {TOOL_ADMETAI: ["nr-ar-lbd", "nr_ar_lbd"], TOOL_PROTOX: ["androgen receptor ligand binding domain ar lbd"], TOOL_ADMETLAB: ["nr_ar_lbd"], TOOL_TOXCSM: ["nr_ar_lbd"]},
    "nr_ahr": {TOOL_ADMETAI: ["nr-ahr", "nr_ahr"], TOOL_PROTOX: ["aryl hydrocarbon receptor ahr"], TOOL_ADMETLAB: ["nr_ahr"], TOOL_TOXCSM: ["nr_ahr"]},
    "nr_aromatase": {TOOL_ADMETAI: ["nr-aromatase", "nr_aromatase"], TOOL_PROTOX: ["aromatase"], TOOL_ADMETLAB: ["nr_aromatase"], TOOL_TOXCSM: ["nr_aromatase"]},
    "nr_er": {TOOL_ADMETAI: ["nr-er", "nr_er"], TOOL_PROTOX: ["estrogen receptor alpha er"], TOOL_ADMETLAB: ["nr_er"], TOOL_TOXCSM: ["nr_er"]},
    "nr_er_lbd": {TOOL_ADMETAI: ["nr-er-lbd", "nr_er_lbd"], TOOL_PROTOX: ["estrogen receptor ligand binding domain er lbd"], TOOL_ADMETLAB: ["nr_er_lbd"], TOOL_TOXCSM: ["nr_er_lbd"]},
    "nr_ppar_gamma": {TOOL_ADMETAI: ["nr-ppar-gamma", "nr_ppar_gamma"], TOOL_PROTOX: ["peroxisome proliferator activated receptor gamma ppar gamma"], TOOL_ADMETLAB: ["nr_ppar_gamma"], TOOL_TOXCSM: ["nr_ppar_gamma"]},
    "sr_are": {TOOL_ADMETAI: ["sr-are", "sr_are"], TOOL_PROTOX: ["nrf2_are"], TOOL_ADMETLAB: ["sr_are"], TOOL_TOXCSM: ["sr_are"]},
    "sr_atad5": {TOOL_ADMETAI: ["sr-atad5", "sr_atad5"], TOOL_PROTOX: ["atad5"], TOOL_ADMETLAB: ["sr_atad5"], TOOL_TOXCSM: ["sr_atad5"]},
    "sr_hse": {TOOL_ADMETAI: ["sr-hse", "sr_hse"], TOOL_PROTOX: ["hse"], TOOL_ADMETLAB: ["sr_hse"], TOOL_TOXCSM: ["sr_hse"]},
    "sr_mmp": {TOOL_ADMETAI: ["sr-mmp", "sr_mmp"], TOOL_PROTOX: ["mmp"], TOOL_ADMETLAB: ["sr_mmp"], TOOL_TOXCSM: ["sr_mmp"]},
    "sr_p53": {TOOL_ADMETAI: ["sr-p53", "sr_p53"], TOOL_PROTOX: ["p53"], TOOL_ADMETLAB: ["sr_p53"], TOOL_TOXCSM: ["sr_p53"]},
    "biodegradability": {TOOL_TOXCSM: ["biodegradation"]},
    "tetrahymena_pyriformis_igc50": {TOOL_ADMETLAB: ["igc50"], TOOL_TOXCSM: ["t_pyriformis_pigc50", "t. pyriformis (pigc50)"]},
    "bcf": {TOOL_ADMETLAB: ["bioconcentration factor"]},
    "daphnia_magna_lc50": {TOOL_ADMETLAB: ["lc50dm"]},
    "fathead_minnow_lc50": {TOOL_ADMETLAB: ["lc50fm"], TOOL_TOXCSM: ["fathead_minnow_plc50", "fathead minnow (plc50)"]},
    "ames_mutagenicity": {TOOL_ADMETLAB: ["ames toxicity"], TOOL_TOXCSM: ["ames_mutagenesis", "ames mutagenesis"]},
    "human_hepatotoxicity": {TOOL_ADMETLAB: ["human hepatotoxicity"]},
    "herg_inhibitor": {TOOL_ADMETLAB: ["herg blockers"]},
    "herg_inhibitor_10_um": {TOOL_ADMETLAB: ["herg_10um", "herg 10um", "herg blockers 10um", "herg blockers (10um)"]},
    "micronucleus": {TOOL_TOXCSM: ["micronucleos"]},
    "avian_toxicity": {TOOL_TOXCSM: ["avian"]},
    "crustacean_toxicity": {TOOL_TOXCSM: ["crustacean"]},
    "fathead_minnow_toxicity": {TOOL_TOXCSM: ["fathead_minnow", "fathead minnow"]},
    "honey_bee_toxicity": {TOOL_TOXCSM: ["honey bee"]},
    "tetrahymena_pyriformis_toxicity": {TOOL_TOXCSM: ["t_pyriformis", "t. pyriformis"]},
    "immunotoxicity": {TOOL_ADMETLAB: ["immunitoxicity rpmi 8226", "immunotoxicity"]},
    "thr_alpha": {TOOL_PROTOX: ["mie_thr_alpha", "thr_alpha"]},
    "thr_beta": {TOOL_PROTOX: ["mie_thr_beta", "thr_beta"]},
    "ttr": {TOOL_PROTOX: ["mie_ttr", "ttr"]},
    "ryr": {TOOL_PROTOX: ["mie_ryr", "ryr"]},
    "gabar": {TOOL_PROTOX: ["mie_gabar", "gabar"]},
    "nmdar": {TOOL_PROTOX: ["mie_nmdar", "nmdar"]},
    "ampar": {TOOL_PROTOX: ["mie_ampar", "ampar"]},
    "kar": {TOOL_PROTOX: ["mie_kar", "kar"]},
    "ache": {TOOL_PROTOX: ["mie_ache", "ache"]},
    "car": {TOOL_PROTOX: ["mie_car", "car"]},
    "pxr": {TOOL_PROTOX: ["mie_pxr", "pxr"]},
    "nadhox": {TOOL_PROTOX: ["mie_nadhox", "nadhox"]},
    "vgsc": {TOOL_PROTOX: ["mie_vgsc", "vgsc"]},
    "nis": {TOOL_PROTOX: ["mie_nis", "nis"]},
    "cyp1a2": {TOOL_PROTOX: ["cyp1a2"]},
    "cyp2c19": {TOOL_PROTOX: ["cyp2c19"]},
    "cyp2c9": {TOOL_PROTOX: ["cyp2c9"]},
    "cyp2d6": {TOOL_PROTOX: ["cyp2d6"]},
    "cyp3a4": {TOOL_PROTOX: ["cyp3a4"]},
    "cyp2e1": {TOOL_PROTOX: ["cyp2e1"]},
    "crfr1": {TOOL_PROTOX: ["crfr1"]},
    "drd3": {TOOL_PROTOX: ["drd3"]},
    "esr1": {TOOL_PROTOX: ["esr1"]},
    "esr2": {TOOL_PROTOX: ["esr2"]},
    "gcr": {TOOL_PROTOX: ["gcr"]},
    "nr1i2": {TOOL_PROTOX: ["nr1i2"]},
    "pde4d": {TOOL_PROTOX: ["pde4d"]},
    "pgh1": {TOOL_PROTOX: ["pgh1"]},
    "prgr": {TOOL_PROTOX: ["prgr"]},
}


def _merge_aliases(base_aliases: dict[str, list[str]], extra_aliases: dict[str, list[str]] | None) -> dict[str, list[str]]:
    merged: dict[str, list[str]] = {key: list(value) for key, value in (base_aliases or {}).items()}
    for tool_name, aliases in (extra_aliases or {}).items():
        current = list(merged.get(tool_name, []))
        current.extend(list(aliases or []))
        merged[tool_name] = list(dict.fromkeys(current))
    return merged


ENDPOINT_REGISTRY: dict[str, dict[str, Any]] = {}
for _name, _entry_value in COMPATIBILITY_ENDPOINTS.items():
    ENDPOINT_REGISTRY[_name] = dict(_entry_value)
for _name, _entry_value in OFFICIAL_ENDPOINTS.items():
    merged_entry = dict(_entry_value)
    merged_entry["aliases"] = _merge_aliases(
        merged_entry.get("aliases", {}),
        ALIAS_OVERRIDES.get(_name),
    )
    ENDPOINT_REGISTRY[_name] = merged_entry


def _build_alias_lookup() -> dict[str, dict[str, str]]:
    lookup: dict[str, dict[str, str]] = {}
    for canonical_name, entry in ENDPOINT_REGISTRY.items():
        aliases_by_tool = entry.get("aliases", {})
        if not isinstance(aliases_by_tool, dict):
            continue
        for tool_name, alias_values in aliases_by_tool.items():
            tool_lookup = lookup.setdefault(_normalize_name(tool_name), {})
            values = alias_values if isinstance(alias_values, (list, tuple, set)) else [alias_values]
            for alias in values:
                normalized_alias = _normalize_name(alias)
                if normalized_alias:
                    tool_lookup[normalized_alias] = canonical_name
    return lookup


_ALIAS_LOOKUP = _build_alias_lookup()


def resolve_endpoint(tool_name: str, endpoint_name: str) -> dict[str, Any]:
    normalized_tool = _normalize_name(tool_name)
    normalized_endpoint = _normalize_name(endpoint_name)

    canonical_name = (
        _ALIAS_LOOKUP.get(normalized_tool, {}).get(normalized_endpoint)
        or _ALIAS_LOOKUP.get("default", {}).get(normalized_endpoint)
    )
    if canonical_name is None and normalized_endpoint in ENDPOINT_REGISTRY:
        canonical_name = normalized_endpoint

    if canonical_name is None:
        return {
            "canonical_name": normalized_endpoint or str(endpoint_name or "").strip(),
            "kind": "tool_specific_prediction",
            "merge_enabled": False,
            "registry_entry": None,
        }

    registry_entry = dict(ENDPOINT_REGISTRY.get(canonical_name, {}))
    return {
        "canonical_name": canonical_name,
        "kind": registry_entry.get("kind", "toxicity_endpoint"),
        "merge_enabled": bool(registry_entry.get("merge_enabled", False)),
        "registry_entry": registry_entry,
    }


def endpoint_registry_snapshot(*, official_only: bool = False) -> dict[str, dict[str, Any]]:
    if not official_only:
        return {key: dict(value) for key, value in ENDPOINT_REGISTRY.items()}
    return {
        key: dict(value)
        for key, value in ENDPOINT_REGISTRY.items()
        if bool(value.get("count_toward_total", False))
    }


def count_registry_endpoints(*, official_only: bool = True) -> int:
    return len(endpoint_registry_snapshot(official_only=official_only))


def count_total_risk_dimensions(structural_alert_count: int = STRUCTURAL_ALERT_COUNT) -> int:
    return count_registry_endpoints(official_only=True) + int(structural_alert_count)
