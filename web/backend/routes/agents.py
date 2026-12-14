"""Agent metadata endpoint."""
from __future__ import annotations

from fastapi import APIRouter

router = APIRouter()


AGENTS_METADATA = [
    {
        "name": "structure",
        "role": "Structure Agent",
        "capabilities": ["toxicophore detection", "molecular descriptors", "3D conformer prep"],
        "color": "#2f6f73",
    },
    {
        "name": "toxicity",
        "role": "Toxicity Prediction Agent",
        "capabilities": ["ADMET prediction", "endpoint aggregation", "risk scoring"],
        "color": "#8f4f2f",
    },
    {
        "name": "literature",
        "role": "Literature Agent",
        "capabilities": ["PubMed search", "evidence extraction", "citation tracking"],
        "color": "#5f6f89",
    },
    {
        "name": "consensus",
        "role": "Swarm Consensus Agent",
        "capabilities": ["conflict detection", "debate arbitration", "final ruling"],
        "color": "#6f5a8f",
    },
    {
        "name": "admetopt",
        "role": "Bioisostere Agent",
        "capabilities": ["ADMETopt candidate discovery", "toxicity re-evaluation", "Hybrid Pareto Top-K ranking"],
        "color": "#8a6f2e",
    },
]


@router.get("/agents")
async def get_agents():
    """Return metadata for the five specialized agents."""
    return AGENTS_METADATA
