"""
Tests for utils/prompts.py.

Coverage includes consensus evidence and debate prompt builders.
"""

import pathlib
import sys
import unittest

PROJECT_ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from utils.prompts import (
    get_consensus_agent_prompt,
    build_opening_prompt,
    build_rebuttal_prompt,
    build_sufficiency_prompt,
    build_clarification_prompt,
    build_ruling_prompt,
    get_solubility_intent_prompt,
    get_toxicity_outlier_screening_prompt,
)


# ═══════════════════════════════════════════════════════════════════════
# From test_state_and_prompts_bugfixes.py: M8, M9
# ═══════════════════════════════════════════════════════════════════════

class TestM8ConsensusPromptEvidence(unittest.TestCase):
    """Verify get_consensus_agent_prompt includes evidence in prompt text."""

    def test_prompt_contains_structure_evidence(self):
        """Prompt should include structure evidence data."""
        structure_ev = {"toxicophores": [{"name": "nitro", "severity": "high"}]}
        prompt = get_consensus_agent_prompt(structure_ev, None, None)
        self.assertIn("Structure Evidence", prompt)
        self.assertIn("nitro", prompt)

    def test_prompt_contains_toxicity_evidence(self):
        """Prompt should include toxicity prediction data."""
        tox_ev = [{"endpoint": "DILI", "risk": "high", "score": 0.9}]
        prompt = get_consensus_agent_prompt(None, tox_ev, None)
        self.assertIn("Toxicity Predictions", prompt)
        self.assertIn("DILI", prompt)

    def test_prompt_contains_literature_evidence(self):
        """Prompt should include literature evidence data."""
        lit_ev = [{"title": "Hepatotoxicity study", "source": "PubMed"}]
        prompt = get_consensus_agent_prompt(None, None, lit_ev)
        self.assertIn("Literature Evidence", prompt)
        self.assertIn("Hepatotoxicity study", prompt)

    def test_prompt_contains_all_evidence(self):
        """Prompt should include all three evidence types when provided."""
        prompt = get_consensus_agent_prompt(
            {"descriptors": {"mw": 300}},
            [{"endpoint": "hERG"}],
            [{"title": "Cardiotoxicity review"}],
        )
        self.assertIn("Structure Evidence", prompt)
        self.assertIn("Toxicity Predictions", prompt)
        self.assertIn("Literature Evidence", prompt)
        self.assertIn("hERG", prompt)
        self.assertIn("Cardiotoxicity review", prompt)

    def test_prompt_without_evidence_is_valid(self):
        """Prompt without any evidence should still be a valid string."""
        prompt = get_consensus_agent_prompt(None, None, None)
        self.assertIn("Swarm Consensus Agent", prompt)
        self.assertNotIn("Structure Evidence", prompt)
        self.assertNotIn("Toxicity Predictions", prompt)
        self.assertNotIn("Literature Evidence", prompt)

    def test_prompt_with_empty_evidence_omits_section(self):
        """Empty evidence lists should not produce evidence sections."""
        prompt = get_consensus_agent_prompt([], [], [])
        self.assertNotIn("Structure Evidence", prompt)
        self.assertNotIn("Toxicity Predictions", prompt)
        self.assertNotIn("Literature Evidence", prompt)


class TestDebatePrompts(unittest.TestCase):
    """Verify the 5 new consensus debate prompt builders."""

    def test_opening_prompt_contains_role_and_evidence(self):
        prompt = build_opening_prompt(
            source="toxicity",
            endpoints=["hERG", "DILI"],
            evidence={"hERG": {"mean_score": 0.6}, "DILI": {"mean_score": 0.2}},
        )
        self.assertIn("toxicity", prompt["system"])
        self.assertIn("hERG", prompt["user"])
        self.assertIn("0.6", prompt["user"])

    def test_opening_prompt_requests_json(self):
        prompt = build_opening_prompt("structure", ["Ames"], {"Ames": {"severity": "high"}})
        self.assertIn("JSON", prompt["user"] + prompt["system"])

    def test_rebuttal_prompt_contains_others_arguments(self):
        prompt = build_rebuttal_prompt(
            source="structure",
            endpoints=["hERG"],
            own_opening={"hERG": {"risk_level": "high"}},
            others_openings={
                "toxicity": {"hERG": {"risk_level": "low"}},
                "literature": {"hERG": {"risk_level": "moderate"}},
            },
        )
        self.assertIn("Belief Update", prompt["user"] + prompt["system"])
        self.assertIn("low", prompt["user"])

    def test_sufficiency_prompt_contains_all_arguments(self):
        prompt = build_sufficiency_prompt(
            openings={"structure": {}, "toxicity": {}, "literature": {}},
            rebuttals={"structure": {}, "toxicity": {}, "literature": {}},
        )
        self.assertIn("sufficient", prompt["system"].lower() + prompt["user"].lower())

    def test_clarification_prompt_contains_question(self):
        prompt = build_clarification_prompt(
            target_advocate="toxicity",
            question="Does your tool cover substructure X?",
            context="Structure Advocate mentioned toxicophore X",
        )
        self.assertIn("substructure X", prompt["user"])

    def test_ruling_prompt_contains_asm_instructions(self):
        prompt = build_ruling_prompt(
            openings={"structure": {}, "toxicity": {}, "literature": {}},
            rebuttals={"structure": {}, "toxicity": {}, "literature": {}},
            clarifications=None,
        )
        self.assertIn("argument_strength", prompt["system"] + prompt["user"])
        self.assertIn("evidence_quality", prompt["system"] + prompt["user"])


class TestSolubilityIntentPrompt(unittest.TestCase):
    def test_prompt_freezes_three_decisions_and_exact_json_contract(self):
        prompt = get_solubility_intent_prompt("Maybe, if it matters")

        self.assertEqual(prompt["prompt_id"], "solubility-intent-v1")
        self.assertIn("enabled", prompt["system"])
        self.assertIn("disabled", prompt["system"])
        self.assertIn("unclear", prompt["system"])
        self.assertIn('{"decision":"enabled|disabled|unclear"}', prompt["system"])
        self.assertIn("Maybe, if it matters", prompt["user"])
        self.assertNotIn("confidence", prompt["system"].lower())


class TestToxicityOutlierScreeningPrompt(unittest.TestCase):
    """Verify the LLM prompt that performs 异常值剔除 for the Toxicity Agent."""

    def test_prompt_contract_and_rules(self):
        prompt = get_toxicity_outlier_screening_prompt(
            "CCO",
            {
                "hepatotoxicity": [
                    {"tool": "ADMETlab 3.0", "score": 0.2},
                    {"tool": "ProTox-3.0", "score": 0.85},
                ]
            },
        )
        self.assertEqual(prompt["prompt_id"], "toxicity-outlier-screening-v1")
        self.assertIn("异常值剔除", prompt["system"])
        self.assertIn("at least 3 usable", prompt["system"])
        self.assertIn("fewer than 2 usable", prompt["system"])
        self.assertIn("endpoint_exclusions", prompt["system"])
        self.assertIn("CCO", prompt["user"])
        self.assertIn("ADMETlab 3.0", prompt["user"])
        self.assertIn("0.85", prompt["user"])

    def test_prompt_allows_empty_exclusions_and_empty_table(self):
        prompt = get_toxicity_outlier_screening_prompt("", {})
        self.assertIn('"endpoint_exclusions": {}', prompt["system"])
        self.assertIn('"compound": ""', prompt["user"])
        self.assertIn('"endpoints": {}', prompt["user"])


if __name__ == "__main__":
    unittest.main()
