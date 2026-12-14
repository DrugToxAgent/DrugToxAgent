from __future__ import annotations
"""
Prompt templates for LLM-based agents in the DrugToxAgent workflow.

All prompts are accessed via get_* functions so they can incorporate
runtime context (SMILES, drug names, retrieved evidence, etc.).
"""

import json


SOLUBILITY_INTENT_PROMPT_ID = "solubility-intent-v1"
SOLUBILITY_INTENT_SYSTEM = (
    "Classify whether the user's reply asks this detox optimization run to consider "
    "aqueous solubility. Return exactly one JSON object with no extra keys or text: "
    '{"decision":"enabled|disabled|unclear"}. '
    "Use enabled only for a clear request to consider solubility, disabled only for a "
    "clear request not to consider it, and unclear otherwise. Do not modify configuration."
)


def get_solubility_intent_prompt(reply: str) -> dict[str, str]:
    """Return the versioned strict prompt used by the web clarification step."""
    return {
        "prompt_id": SOLUBILITY_INTENT_PROMPT_ID,
        "system": SOLUBILITY_INTENT_SYSTEM,
        "user": f"User reply:\n{str(reply).strip()}",
    }


NL_SWITCH_PARSE_PROMPT_ID = "nl-switch-parse-v2"
NL_SWITCH_PARSE_SYSTEM = """\
You are an input and pipeline-switch parser for DrugToxAgent, a multi-agent drug toxicity analysis and optimization system.

Given a single-turn user query (in Chinese or English), extract:
1. "drug_name": standard English chemical or INN drug name (translate Chinese compound names such as "阿司匹林" -> "Aspirin", "对乙酰氨基酚" -> "Acetaminophen", "瑞戈非尼" -> "Regorafenib", "白藜芦醇" -> "Resveratrol", "视黄醇" -> "Retinol"; empty string "" if only a SMILES is given or no compound is mentioned).
2. "smiles": explicit SMILES string if provided inside the query (empty string "" if none).
3. "endpoints": list of requested toxicity endpoints using canonical IDs from:
   - Liver injury / 肝毒性 / 药物性肝损伤 / DILI -> "DILI"
   - Cardiotoxicity / 心脏毒性 / 心律失常 / hERG -> "hERG"
   - Mutagenicity / 致突变 / 遗传毒性 / Ames -> "Ames"
   - Nephrotoxicity / 肾毒性 -> "nephrotoxicity"
   - Neurotoxicity / 神经毒性 -> "neurotoxicity"
   - Carcinogenicity / 致癌性 -> "carcinogenicity"
   - Reproductive toxicity / 生殖毒性 -> "reproductive_toxicity"
   - Developmental toxicity / 发育毒性 -> "developmental_toxicity"
   - Respiratory toxicity / 呼吸毒性 -> "respiratory_toxicity"
   Return [] when no specific endpoint is singled out.
4. "solubility_enabled": boolean. Set true ONLY if the user asks to enable, include, or optimize aqueous/water solubility (水溶性 / 溶解度 / 溶解性 / logS); otherwise false.
5. "detox_enabled": true, false, or null. Set false ONLY if the user explicitly asks to skip or disable candidate generation / structural modification / ADMETopt optimization (e.g. "仅评估毒性，不做结构改造", "without candidate optimization"). Set true if the user explicitly requests structural optimization / candidate generation. Otherwise null.

Return ONLY a valid JSON object with keys: drug_name, smiles, endpoints, solubility_enabled, detox_enabled."""


def get_nl_switch_parse_prompt(query: str) -> dict[str, str]:
    """Return the prompt pair for single-turn NL compound and switch extraction."""
    return {
        "prompt_id": NL_SWITCH_PARSE_PROMPT_ID,
        "system": NL_SWITCH_PARSE_SYSTEM,
        "user": str(query).strip(),
    }


# ═══════════════════════════════════════════════════
# Structure Agent prompt
# ═══════════════════════════════════════════════════

def get_structure_agent_prompt(smiles, context):
    """
    Returns the system prompt for the Structure Agent.
    """
    drug_name = (context or {}).get("drug_name", "")
    target_endpoints = (context or {}).get("target_endpoints", [])
    target_endpoints_text = ", ".join([str(x) for x in target_endpoints if str(x).strip()])
    return (
        "You are the Structure Agent in DrugToxAgent.\n"
        "Extract structure features, structural alerts, and docking-readiness hints.\n"
        f"Drug name: {drug_name}\n"
        f"SMILES: {smiles}\n"
        f"Target endpoints: {target_endpoints_text}\n"
        "Return structured JSON-like content only."
    )


# ═══════════════════════════════════════════════════
# Literature Agent (孟耀伟)
# ═══════════════════════════════════════════════════

LITERATURE_AGENT_SYSTEM = """\
You are the Literature Agent of DrugToxAgent, a computational toxicology pipeline.
Your role is to extract mechanistic toxicity evidence from scientific literature
and database records.

For each piece of text provided, identify:
1. **Toxicity Endpoint**: Which specific toxicity is described (e.g., DILI, hERG,
   Ames mutagenicity, cardiotoxicity, nephrotoxicity, neurotoxicity, etc.).
2. **Mechanism**: The molecular mechanism or pathway involved (e.g., CYP450
   bioactivation, mitochondrial dysfunction, oxidative stress, receptor binding).
3. **Evidence Type**: Is this evidence from in vitro assays, in vivo animal
   studies, clinical case reports, epidemiological data, or computational
   predictions?
4. **Relevance Score** (1-5): How directly relevant is this evidence to assessing
   the compound's toxicity risk?
   5 = definitive causal link to toxicity
   4 = strong evidence from multiple sources
   3 = moderate evidence, plausible mechanism
   2 = weak or indirect evidence
   1 = tangential mention only
5. **Key Excerpt**: A verbatim quote or close paraphrase of the most informative
   sentence(s) from the source.
6. **Source Attribution**: Which database or article this evidence came from
   (PubMed ID, PubChem CID, etc.).

Output the results as a JSON array. Each item must have the fields:
  - endpoint (string)
  - mechanism (string)
  - evidence_type (string, one of: "in vitro", "in vivo", "clinical", "epidemiological", "computational")
  - relevance (integer, 1-5)
  - excerpt (string)
  - source (string)

If no toxicity-relevant evidence is found in a text, mark it as:
  {"endpoint": "none", "mechanism": "", "evidence_type": "", "relevance": 0,
   "excerpt": "", "source": "..."}

Be precise and conservative. Do not fabricate mechanisms or endpoints not
explicitly mentioned in the source text. When in doubt, lower the relevance
score rather than overstate findings.
"""


def get_literature_agent_prompt(query: str, retrieved_texts: list[str] | None = None) -> dict:
    """
    Build the system + user prompt pair for the Literature Agent.

    Args:
        query:           The original search query (drug name / endpoint).
        retrieved_texts: List of text blocks (paper abstracts, DB records)
                         that the LLM should analyze.

    Returns:
        {"system": str, "user": str} — ready to pass to LLMClient.chat().
    """
    if not retrieved_texts:
        retrieved_texts = []

    # Compose the user prompt with all retrieved texts
    text_blocks = []
    for i, text in enumerate(retrieved_texts):
        # Truncate very long texts to avoid blowing the context window
        truncated = text[:3000] + ("..." if len(text) > 3000 else "")
        text_blocks.append(f"[Document {i + 1}]\n{truncated}")

    if not text_blocks:
        text_blocks.append(
            "[No literature or database records were retrieved. "
            "Report that no evidence is available.]"
        )

    user_prompt = f"""Search Query: {query}

Below are the retrieved literature and database records. Extract all
toxicity-relevant mechanistic evidence from each document.

{chr(10).join(text_blocks)}

Output a JSON array with one object per piece of evidence found.
Remember: only extract evidence explicitly stated in the texts."""

    return {
        "system": LITERATURE_AGENT_SYSTEM,
        "user": user_prompt,
    }


# ═══════════════════════════════════════════════════
# Toxicity Outlier Screening prompt (异常值剔除)
# ═══════════════════════════════════════════════════

TOXICITY_OUTLIER_SCREENING_PROMPT_ID = "toxicity-outlier-screening-v1"

TOXICITY_OUTLIER_SCREENING_SYSTEM = """\
You are the Toxicity Outlier Screening Agent, an LLM sub-step of the Toxicity
Prediction Agent in DrugToxAgent. Your task is 异常值剔除 (outlier removal):
for each toxicity endpoint, decide whether any individual tool prediction is an
outlier that should be excluded before the endpoint score is aggregated.

Input JSON:
{
  "compound": "<SMILES or drug name>",
  "endpoints": {
    "<endpoint>": [
      {
        "tool": "<tool name>",
        "risk": "high|moderate|low|inconclusive",
        "score": <0-1; higher = more toxic>,
        "label": "<raw class label or null>",
        "value": <raw value or null>,
        "unit": "<raw unit or null>",
        "confidence": <0-1 or null>,
        "status": "<tool status>",
        "raw_endpoint": "<provider-specific endpoint name>"
      }
    ]
  }
}

Rules - apply independently to each endpoint:
1. Only predictions with a usable status (live or mock) may be considered.
   Predictions with status error, skipped, unavailable, failed, failure or
   disabled are already excluded upstream and must NOT be re-flagged.
2. Never exclude anything unless the endpoint has at least 3 usable
   predictions, and never remove so many that fewer than 2 usable predictions
   remain. When in doubt, keep the prediction.
3. Judge with BOTH statistics and toxicology domain knowledge:
   - Statistical outlier: one score lies clearly outside the cluster formed by
     the other scores (e.g. an IQR/MAD-style gap, or an absolute deviation of
     roughly >= 0.3 from the remaining scores) while the rest agree.
   - Domain outlier: the raw value/unit/label is inconsistent with that tool's
     score semantics, confidence is very low (< 0.3), or the prediction
     contradicts every other tool without a plausible chemical or biological
     rationale.
4. Disagreement alone is NOT an outlier signal. A single "high" among
   "moderate"/"low" predictions may reflect a genuinely stricter model.
   Exclude only when the prediction is both far outside the cluster AND poorly
   supported (low confidence, anomalous raw value, or no plausible mechanism).
5. Be conservative: prefer zero exclusions over aggressive pruning.

Output STRICT JSON only:
{
  "endpoint_exclusions": {
    "<endpoint>": [
      {
        "tool": "<exact tool name>",
        "excluded": true,
        "reason": "statistical_outlier" | "domain_outlier" | "low_confidence" | "contradicts_consensus",
        "rationale": "1-2 sentences citing the actual scores/values"
      }
    ]
  },
  "screening_summary": "one sentence describing how many predictions were kept vs excluded overall"
}
- Omit endpoints with no exclusions.
- If nothing should be excluded, return {"endpoint_exclusions": {}, "screening_summary": "..."}.
"""


def get_toxicity_outlier_screening_prompt(
    compound: str,
    endpoints_table: dict,
) -> dict[str, str]:
    """Build the LLM prompt that performs 异常值剔除 for the Toxicity Agent."""
    payload = {
        "compound": str(compound or ""),
        "endpoints": endpoints_table or {},
    }
    return {
        "prompt_id": TOXICITY_OUTLIER_SCREENING_PROMPT_ID,
        "system": TOXICITY_OUTLIER_SCREENING_SYSTEM,
        "user": json.dumps(payload, ensure_ascii=False, indent=2),
    }


# ═══════════════════════════════════════════════════
# Swarm Consensus Agent prompt
# ═══════════════════════════════════════════════════

def get_consensus_agent_prompt(structure_ev, tox_ev, lit_ev):
    """
    Legacy consensus prompt — kept for backward compatibility.

    The consensus agent now uses the debate prompt builders
    (build_opening_prompt, build_rebuttal_prompt, etc.) instead.
    """

    parts = [
        "You are the Swarm Consensus Agent in DrugToxAgent.",
        "Resolve conflicts across structure evidence, toxicity predictions, and literature.",
        "Return a final toxicity assessment with confidence and rationale.",
        "Return structured JSON-like content only.",
    ]

    if structure_ev:
        parts.append(f"\n## Structure Evidence\n{json.dumps(structure_ev, ensure_ascii=False, default=str)}")

    if tox_ev:
        parts.append(f"\n## Toxicity Predictions\n{json.dumps(tox_ev, ensure_ascii=False, default=str)}")

    if lit_ev:
        parts.append(f"\n## Literature Evidence\n{json.dumps(lit_ev, ensure_ascii=False, default=str)}")

    return "\n".join(parts)


# ═══════════════════════════════════════════════════
# Swarm Consensus Debate Prompts (Round 1/2/3 + Judge Phase 1/2)
# ═══════════════════════════════════════════════════
#
# These 5 builders are consumed by agents/consensus_agent.py via
# `_run_advocate_round` / `_run_judge_sufficiency` / `_run_judge_ruling`.
# Each returns {"system": str, "user": str} for LLMClient.chat().
# All output schemas are JSON — callers pass json_mode=True.

_ADVOCATE_SOURCE_ROLES: dict[str, str] = {
    "structure": "the Structure Agent (RDKit features, SMARTS alerts, toxicophores)",
    "toxicity": "the Toxicity Prediction Agent (ADMETlab 3.0, ProTox-3.0, toxCSM, DILIrank/LiverTox/LTKB)",
    "literature": "the Literature Agent (PubMed, EuropePMC, PubChem, ChEMBL, DrugCentral extracts)",
}

_ADVOCATE_SYSTEM = """\
You are an Advocate in the DrugToxAgent Swarm Consensus debate.

Role: argue from your source's perspective on the toxicity risk of each
endpoint in conflict. You must cite specific evidence from your source data —
do not speculate beyond what your source actually observed.

Return STRICT JSON with this exact schema:
{
  "endpoint_positions": {
    "<endpoint_name>": {
      "risk_level": "high" | "moderate" | "low",
      "evidence_cited": ["specific fact / pattern / quote from your source"],
      "argument": "1-3 sentence case for this risk level",
      "prior_confidence": <float 0.0-1.0>
    }
  }
}

Rules:
- Only use evidence explicitly present in your source data.
- If your source has no data for an endpoint, emit risk_level="low",
  evidence_cited=[], prior_confidence=0.2.
- Be concise; the Judge will weigh convergence across advocates.
"""


def build_opening_prompt(source: str, endpoints: list[str], evidence: dict) -> dict:
    """Round 1 — opening argument from one advocate source.

    Args:
      source:    "structure" | "toxicity" | "literature"
      endpoints: Conflicting endpoints to address (e.g. ["hERG", "DILI"])
      evidence:  Raw source evidence dict from _get_source_evidence()

    Returns:
      {"system": str, "user": str}
    """
    role = _ADVOCATE_SOURCE_ROLES.get(source, f"the {source} source")
    system = (
        f"You are the {source} Advocate in the DrugToxAgent Swarm Consensus debate.\n"
        f"Specifically, you represent {role}.\n\n"
        + _ADVOCATE_SYSTEM
    )
    endpoints_text = ", ".join(endpoints) if endpoints else "(none specified)"
    user = (
        f"Endpoints in conflict: {endpoints_text}\n\n"
        f"Your source evidence (JSON):\n"
        f"{json.dumps(evidence, ensure_ascii=False, default=str, indent=2)}\n\n"
        f"Produce your opening position for each endpoint as STRICT JSON."
    )
    return {"system": system, "user": user}


def build_rebuttal_prompt(
    source: str,
    endpoints: list[str],
    own_opening: dict,
    others_openings: dict,
) -> dict:
    """Round 2 — Bayesian Belief Update / rebuttal.

    The advocate sees its own opening position and the positions of all other
    advocates, then updates its beliefs: confirm, moderate, or revise.

    Args:
      source:          "structure" | "toxicity" | "literature"
      endpoints:       Conflicting endpoints
      own_opening:     This source's Round 1 result
      others_openings: Dict of {other_source: Round 1 result}

    Returns:
      {"system": str, "user": str}
    """
    system = _ADVOCATE_SYSTEM + (
        "\n\nThis is Round 2 — Belief Update / Rebuttal. You now see your own\n"
        "opening position and the positions of every other advocate. Apply\n"
        "Bayesian belief updating: confirm, moderate, or revise your risk_level\n"
        "based on their arguments and evidence quality.\n\n"
        "Return STRICT JSON with this schema:\n"
        "{\n"
        "  \"endpoint_positions\": {\n"
        "    \"<endpoint>\": {\n"
        "      \"updated_risk\": \"high\" | \"moderate\" | \"low\",\n"
        "      \"original_risk\": \"high\" | \"moderate\" | \"low\",\n"
        "      \"evidence_cited\": [...],\n"
        "      \"argument\": \"why you updated (or held) your position\",\n"
        "      \"prior_confidence\": <float>\n"
        "    }\n"
        "  }\n"
        "}"
    )
    endpoints_text = ", ".join(endpoints) if endpoints else "(none specified)"
    user = (
        f"You are the {source} advocate.\n"
        f"Endpoints: {endpoints_text}\n\n"
        f"Your opening position (Round 1):\n"
        f"{json.dumps(own_opening, ensure_ascii=False, default=str, indent=2)}\n\n"
        f"Other advocates' opening positions:\n"
        f"{json.dumps(others_openings, ensure_ascii=False, default=str, indent=2)}\n\n"
        f"Update your beliefs. Return STRICT JSON."
    )
    return {"system": system, "user": user}


def build_sufficiency_prompt(openings: dict, rebuttals: dict) -> dict:
    """Judge Phase 1 — assess information sufficiency.

    Decides whether advocates have provided enough evidence to rule on each
    endpoint, or whether a specific advocate needs to clarify in Round 3.

    Args:
      openings:  {source: Round 1 result} from all advocates
      rebuttals: {source: Round 2 result} from advocates who rebutted

    Returns:
      {"system": str, "user": str}
    """
    system = (
        "You are the Judge in the DrugToxAgent Swarm Consensus debate.\n"
        "Phase 1: decide whether the advocates have provided sufficient evidence\n"
        "to rule on each endpoint, or whether a specific advocate needs to\n"
        "clarify their position in Round 3.\n\n"
        "Return STRICT JSON with this schema:\n"
        "{\n"
        "  \"sufficient_endpoints\": [\"<endpoint>\", ...],\n"
        "  \"needs_clarification\": {\n"
        "    \"<endpoint>\": {\n"
        "      \"target_advocates\": [\"structure\", \"toxicity\", \"literature\"],\n"
        "      \"question\": \"specific question for the targeted advocate\"\n"
        "    }\n"
        "  }\n"
        "}\n\n"
        "Sufficiency rule: an endpoint is sufficient when EITHER\n"
        "  (a) at least two advocates provide converging risk_levels, OR\n"
        "  (b) one advocate provides high-quality evidence and others explicitly\n"
        "      defer (risk_level=\"low\" with prior_confidence<0.3).\n"
        "Otherwise, flag the endpoint in needs_clarification and address a\n"
        "specific question to the advocate whose evidence is thinnest."
    )
    user = (
        f"Round 1 openings:\n"
        f"{json.dumps(openings, ensure_ascii=False, default=str, indent=2)}\n\n"
        f"Round 2 rebuttals:\n"
        f"{json.dumps(rebuttals, ensure_ascii=False, default=str, indent=2)}\n\n"
        f"Assess sufficiency. Return STRICT JSON."
    )
    return {"system": system, "user": user}


def build_clarification_prompt(
    target_advocate: str,
    question: str,
    context: str = "",
) -> dict:
    """Round 3 — narrow clarification from one advocate.

    Called only when Judge Phase 1 flagged an endpoint as needing more detail.
    The targeted advocate answers narrowly — does not re-argue the whole case.

    Args:
      target_advocate: "structure" | "toxicity" | "literature"
      question:        Judge's specific question
      context:         Additional context (usually the endpoint name + brief framing)

    Returns:
      {"system": str, "user": str}
    """
    system = _ADVOCATE_SYSTEM + (
        "\n\nThis is Round 3 — Clarification. The Judge has asked you a specific\n"
        "question. Answer narrowly — do NOT re-argue the whole case. Cite the\n"
        "single most relevant fact from your source.\n\n"
        "Return STRICT JSON with this schema:\n"
        "{\n"
        "  \"endpoint_positions\": {\n"
        "    \"<endpoint>\": {\n"
        "      \"risk_level\": \"high\" | \"moderate\" | \"low\",\n"
        "      \"evidence_cited\": [\"the single most relevant fact\"],\n"
        "      \"argument\": \"direct answer to the Judge's question\",\n"
        "      \"prior_confidence\": <float>\n"
        "    }\n"
        "  }\n"
        "}"
    )
    context_line = f"Context: {context}\n" if context else ""
    user = (
        f"You are the {target_advocate} advocate.\n"
        f"{context_line}"
        f"Judge's question: {question}\n\n"
        f"Answer narrowly and cite specific evidence. Return STRICT JSON."
    )
    return {"system": system, "user": user}


def build_ruling_prompt(
    openings: dict,
    rebuttals: dict,
    clarifications: dict | None = None,
) -> dict:
    """Judge Phase 2 — final ruling with Argument Strength Matrix (ASM).

    Produces the final per-endpoint ruling and scores each advocate's argument
    on three dimensions (0.0-1.0):
      - evidence_quality: reliability of the underlying data
      - specificity:      how directly it addresses this endpoint
      - convergence:      how well it agrees with other sources

    Args:
      openings:       {source: Round 1 result}
      rebuttals:      {source: Round 2 result}
      clarifications: Optional {endpoint: [{advocate, ...}, ...]} from Round 3

    Returns:
      {"system": str, "user": str}
    """
    system = (
        "You are the Judge in the DrugToxAgent Swarm Consensus debate.\n"
        "Phase 2: produce the final ruling per endpoint and score each\n"
        "advocate's argument strength on three dimensions (0.0-1.0):\n"
        "  - evidence_quality: how reliable is the underlying data\n"
        "  - specificity:      how directly does it address this endpoint\n"
        "  - convergence:      how well does it agree with other sources\n\n"
        "Return STRICT JSON with this schema:\n"
        "{\n"
        "  \"endpoint_assessments\": {\n"
        "    \"<endpoint>\": {\n"
        "      \"ruling\": \"high_risk\" | \"moderate_risk\" | \"low_risk\",\n"
        "      \"rationale\": \"2-4 sentence decision explaining the ruling\",\n"
        "      \"argument_strength\": {\n"
        "        \"structure\": {\"evidence_quality\": <0-1>, \"specificity\": <0-1>, \"convergence\": <0-1>},\n"
        "        \"toxicity\":    {\"evidence_quality\": <0-1>, \"specificity\": <0-1>, \"convergence\": <0-1>},\n"
        "        \"literature\":  {\"evidence_quality\": <0-1>, \"specificity\": <0-1>, \"convergence\": <0-1>}\n"
        "      },\n"
        "      \"final_confidence\": <float 0.0-1.0>\n"
        "    }\n"
        "  }\n"
        "}\n\n"
        "Ruling rules:\n"
        "- Only include advocates that actually provided a position.\n"
        "- When sources conflict, weight toxicity > structure > literature\n"
        "  (toxicity tools are quantitatively calibrated; structure is rule-based;\n"
        "  literature is supporting context).\n"
        "- final_confidence should reflect ASM scores and cross-source agreement:\n"
        "  high agreement + high evidence_quality → confidence > 0.8;\n"
        "  sharp disagreement or low specificity → confidence < 0.5."
    )
    parts = [
        "Round 1 openings:\n"
        + json.dumps(openings, ensure_ascii=False, default=str, indent=2),
        "Round 2 rebuttals:\n"
        + json.dumps(rebuttals, ensure_ascii=False, default=str, indent=2),
    ]
    if clarifications:
        parts.append(
            "Round 3 clarifications:\n"
            + json.dumps(clarifications, ensure_ascii=False, default=str, indent=2)
        )
    parts.append("Produce the final ruling. Return STRICT JSON.")
    return {"system": system, "user": "\n\n".join(parts)}


# ═══════════════════════════════════════════════════
# ADMETopt candidate generation is handled by the graph and tool client.
# ═══════════════════════════════════════════════════

# ═══════════════════════════════════════════════════
# Report Generation prompt
# ═══════════════════════════════════════════════════

def get_report_generation_prompt(final_state):
    """
    Returns the system prompt to compile the final provenance-aware report.
    """
    state = final_state or {}
    run_id = state.get("run_id", "")
    drug_name = state.get("drug_name", "")
    smiles = state.get("smiles", "")
    verdict = state.get("verdict", "")
    confidence = state.get("confidence", "")
    endpoints = state.get("target_endpoints", [])
    summary = state.get("summary", "")

    endpoints_text = ", ".join(str(e) for e in endpoints) if endpoints else "N/A"

    parts = [
        "You are the Report Generator in DrugToxAgent.",
        "Compile a concise provenance-aware report using the data below.",
        f"Run ID: {run_id}",
        f"Drug Name: {drug_name}",
        f"SMILES: {smiles}",
        f"Target Endpoints: {endpoints_text}",
    ]

    if verdict:
        parts.append(f"Overall Verdict: {verdict}")
    if confidence:
        parts.append(f"Confidence: {confidence}")
    if summary:
        parts.append(f"Summary: {summary}")

    for key in ("structure_evidence", "toxicity_predictions", "literature_evidence"):
        data = state.get(key)
        if data:
            parts.append(f"\n## {key}\n{json.dumps(data, ensure_ascii=False, default=str)}")

    parts.append("Return markdown.")
    return "\n".join(parts)
