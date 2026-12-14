"""Test consensus_agent publishes debate rounds to TOPIC_DEBATES."""

from unittest.mock import patch

from agents.consensus_agent import arbitrate_evidence
from utils.blackboard import TOPIC_DEBATES


def test_arbitrate_publishes_debates():
    published = []

    def fake_publish(run_id, topic, payload, agent):
        published.append({
            "run_id": run_id,
            "topic": topic,
            "payload": payload,
            "agent": agent,
        })

    advocate_results = [
        {"endpoint_positions": {"DILI": {"risk_level": "high", "argument": "alert"}}},
        {"endpoint_positions": {"DILI": {"risk_level": "low", "argument": "model"}}},
        None,
        {"endpoint_positions": {"DILI": {"updated_risk": "high", "argument": "still alert"}}},
        {"endpoint_positions": {"DILI": {"updated_risk": "moderate", "argument": "adjusted"}}},
        None,
    ]

    with patch("agents.consensus_agent._run_advocate_round", side_effect=advocate_results), \
        patch(
            "agents.consensus_agent._run_judge_sufficiency",
            return_value={"sufficient_endpoints": ["DILI"], "needs_clarification": {}},
        ), \
        patch(
            "agents.consensus_agent._run_judge_ruling",
            return_value={
                "endpoint_assessments": {
                    "DILI": {
                        "ruling": "moderate_risk",
                        "rationale": "Debate resolved",
                        "final_confidence": 0.65,
                    }
                },
                "overall_confidence": 0.65,
            },
        ), \
        patch("agents.consensus_agent.publish", side_effect=fake_publish):
        state = {
            "run_id": "test-consensus-debates",
            "smiles": "CCO",
            "target_endpoints": ["DILI"],
            "structure_features": {
                "toxicophores": [
                    {"name": "alert", "severity": "high", "toxicity_type": "DILI"},
                ],
            },
            "aggregated_predictions": {"DILI": {"mean_score": 0.1, "predictions": []}},
            "literature_evidence": [],
        }
        conflicts = [{"endpoint": "DILI", "sources": ["structure", "toxicity"], "summary": "test"}]

        result = arbitrate_evidence(state, conflicts)

    debates_pubs = [p for p in published if p["topic"] == TOPIC_DEBATES]
    assert len(debates_pubs) == 1
    assert debates_pubs[0]["run_id"] == "test-consensus-debates"
    assert debates_pubs[0]["agent"] == "consensus_agent"

    debates = debates_pubs[0]["payload"]["debates"]
    assert [round_data["phase"] for round_data in debates] == [
        "opening",
        "rebuttal",
        "sufficiency",
        "ruling",
    ]
    assert debates[0]["advocates"][0]["agent"] == "structure"
    assert debates[-1]["endpoint_assessments"]["DILI"]["ruling"] == "moderate_risk"
    assert result["endpoint_assessments"]["DILI"]["ruling"] == "moderate_risk"
