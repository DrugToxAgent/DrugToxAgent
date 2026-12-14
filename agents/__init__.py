"""Lazy package exports for the agents package.

Avoid eager graph imports here so utility modules can import `agents.state`
without triggering a circular dependency through `agents.graph`.
"""

from __future__ import annotations

from importlib import import_module

__all__ = [
    "DrugToxState",
    "create_drugtox_graph",
    "route_agents",
    "canonicalize_smiles",
    "is_valid_smiles",
    "structure_agent",
    "structure_agent_node",
    "extract_toxicophores",
    "toxicity_agent_node",
    "literature_agent_node",
    "search_pubmed",
    "search_databases",
    "extract_mechanistic_evidence",
    "consensus_agent_node",
    "detect_conflicts",
    "arbitrate_evidence",
    "assign_confidence_score",
]


def __getattr__(name: str):
    if name == "DrugToxState":
        return getattr(import_module("agents.state"), name)
    if name in {"create_drugtox_graph", "route_agents"}:
        return getattr(import_module("agents.graph"), name)
    if name in {"canonicalize_smiles", "is_valid_smiles"}:
        return getattr(import_module("utils.chemistry_utils"), name)
    if name == "structure_agent":
        return import_module("agents.structure_agent")
    if name in {"structure_agent_node", "extract_toxicophores"}:
        return getattr(import_module("agents.structure_agent"), name)
    if name == "toxicity_agent_node":
        return getattr(import_module("agents.toxicity_agent"), name)
    if name in {"literature_agent_node", "search_pubmed", "search_databases", "extract_mechanistic_evidence"}:
        return getattr(import_module("agents.literature_agent"), name)
    if name in {"consensus_agent_node", "detect_conflicts", "arbitrate_evidence", "assign_confidence_score"}:
        return getattr(import_module("agents.consensus_agent"), name)
    raise AttributeError(name)
