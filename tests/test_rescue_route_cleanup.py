from __future__ import annotations

from pathlib import Path

import yaml

from agents import graph


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def test_active_config_has_no_legacy_rescue_blocks():
    config_path = PROJECT_ROOT / "configs" / "system_config.yaml"
    config_text = config_path.read_text(encoding="utf-8")
    config = yaml.safe_load(config_text)

    assert "rescue_loop" not in config
    assert "rescue_sources" not in config
    assert "crem" not in config_text.lower()


def test_detox_config_is_the_only_active_optimization_block():
    config_path = PROJECT_ROOT / "configs" / "system_config.yaml"
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))

    assert "detox_optimization" in config
    assert config["detox_optimization"]["enabled"] is True
    assert "admet_ai" not in config
    assert "ranker" not in config
    assert "scoring" not in config


def test_compiled_graph_has_no_legacy_rescue_nodes_or_edges():
    compiled = graph.create_drugtox_graph()
    active_graph = compiled.get_graph()
    legacy_nodes = {
        "bioisostere_agent",
        "increment_rescue",
        "select_best_candidate",
    }

    assert legacy_nodes.isdisjoint(active_graph.nodes)
    assert all(
        edge.source not in legacy_nodes and edge.target not in legacy_nodes
        for edge in active_graph.edges
    )


def test_consensus_routes_only_to_admetopt_or_audit_finalizer():
    stale_legacy_state = {
        "agent_status": {"rescue": {"retry_count": 3}},
        "bioisostere_suggestions": [{"replacement_smiles": "CCN"}],
    }

    assert graph._consensus_next_node(
        stale_legacy_state,
        {"verdict": "toxic"},
    ) == graph.PREPARE_ADMETOPT
    assert graph._consensus_next_node(
        stale_legacy_state,
        {"verdict": "requires_modification"},
    ) == graph.PREPARE_ADMETOPT
    assert graph._consensus_next_node(
        stale_legacy_state,
        {"verdict": "non-toxic"},
    ) == graph.FINALIZE_RUN_AUDIT
    assert graph._consensus_next_node(
        stale_legacy_state,
        {"verdict": "inconclusive"},
    ) == graph.FINALIZE_RUN_AUDIT


def test_main_path_files_do_not_prompt_for_removed_export_workflows():
    checked_paths = [
        PROJECT_ROOT / "agents" / "graph.py",
        PROJECT_ROOT / "main.py",
        PROJECT_ROOT / "web" / "backend" / "derive.py",
    ]

    combined = "\n".join(path.read_text(encoding="utf-8") for path in checked_paths)
    assert "SwissBioisostere" not in combined
    assert "swissbioisostere" not in combined.lower()
    assert "DeepBioisostere" not in combined
    assert "DeepBio" not in combined


def test_graph_main_path_does_not_reference_legacy_rescue_sources():
    checked_paths = [
        PROJECT_ROOT / "agents" / "graph.py",
        PROJECT_ROOT / "main.py",
    ]

    combined = "\n".join(path.read_text(encoding="utf-8") for path in checked_paths)
    assert "MolScoreRanker" not in combined
    assert "generate_crem_suggestions" not in combined
    assert "generate_bioisosteric_replacements" not in combined
    assert "ADMETAIPredictor" not in combined
    assert "bioisostere rescue pipeline" not in combined.lower()


def test_legacy_rescue_implementation_is_retired():
    retired_paths = [
        PROJECT_ROOT / "tools" / "admet_ai_adapter.py",
        PROJECT_ROOT / "tools" / "rescue_sources" / "crem_adapter.py",
        PROJECT_ROOT / "tools" / "rescue_sources" / "__init__.py",
        PROJECT_ROOT / "agents" / "bioisostere_agent.py",
        PROJECT_ROOT / "scripts" / "realtools" / "admet_ai_predict_json.py",
        PROJECT_ROOT / "scripts" / "realtools" / "admet_ai_predict_json.cmd",
        PROJECT_ROOT / "scripts" / "realtools" / "crem_generate_json.py",
        PROJECT_ROOT / "scripts" / "realtools" / "crem_generate_json.cmd",
        PROJECT_ROOT / "scripts" / "realtools" / "build_crem_source_from_drugbank.py",
        PROJECT_ROOT / "utils" / "molscore_style_ranker.py",
    ]
    assert all(not path.exists() for path in retired_paths)


def test_package_exports_do_not_expose_retired_rescue_components():
    agents_init = (PROJECT_ROOT / "agents" / "__init__.py").read_text(encoding="utf-8")
    tools_init = (PROJECT_ROOT / "tools" / "__init__.py").read_text(encoding="utf-8")

    assert "bioisostere_agent" not in agents_init
    assert "bioisostere_tools" not in tools_init


def test_current_user_facing_flow_describes_admetopt_optimization():
    checked_paths = [
        PROJECT_ROOT / "README.md",
        PROJECT_ROOT / "web" / "frontend" / "src" / "pages" / "MethodsPage.tsx",
        PROJECT_ROOT / "web" / "frontend" / "src" / "pages" / "CasePage.tsx",
        PROJECT_ROOT / "web" / "frontend" / "src" / "components" / "blocks" / "AgentTraceBlock.tsx",
        PROJECT_ROOT / "web" / "frontend" / "src" / "components" / "blocks" / "DetoxificationBlock.tsx",
        PROJECT_ROOT / "web" / "frontend" / "src" / "components" / "report-sections" / "BioisostereResultSection.tsx",
        PROJECT_ROOT / "web" / "frontend" / "src" / "pages" / "HomePage.tsx",
        PROJECT_ROOT / "web" / "backend" / "routes" / "agents.py",
        PROJECT_ROOT / "web" / "backend" / "routes" / "report.py",
        PROJECT_ROOT / "agents" / "state.py",
        PROJECT_ROOT / "scripts" / "bake_cases.py",
    ]
    combined = "\n".join(path.read_text(encoding="utf-8") for path in checked_paths)

    assert "ADMETopt" in combined
    assert "rescue loop" not in combined.lower()
    assert "Bioisostere rescue" not in combined


def test_historical_bioisostere_payload_remains_renderable():
    from web.backend.derive import derive_case

    state = {
        "smiles": "CCO",
        "bioisostere_suggestions": [
            {"original_smiles": "CCO", "replacement_smiles": "CCN"}
        ],
    }
    derived = derive_case({"case_id": "historical-replay"}, state)
    assert len(derived["bioisostere_svgs"]) == 1


def test_historical_rescue_fields_remain_in_state_schema():
    from agents.state import DrugToxState

    annotations = DrugToxState.__annotations__
    assert "bioisostere_suggestions" in annotations
    assert "rescue_round_evaluations" in annotations
