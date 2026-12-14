"""Deterministic official-source adapter and evidence isolation tests."""
import json
from unittest.mock import Mock, patch

import pytest
import requests

from tools import hepatotoxicity_evidence as ref
from tools.toxicity_tools import (
    format_prediction_results, lookup_dilirank, lookup_livertox, lookup_ltkb,
)


FDA_HTML = """<table><tr><th>LTKBID</th><th>CompoundName</th><th>SeverityClass</th>
<th>LabelSection</th><th>vDILI-Concern</th><th>Comment</th></tr>
<tr><td>LT00004</td><td>Acetaminophen</td><td>5</td><td>Warnings &amp; precautions</td>
<td><sup>v</sup>Most-DILI-concern</td><td>Unchanged</td></tr>
<tr><td>LT2</td><td>Example ambiguous</td><td>0</td><td>No match</td>
<td>Ambiguous-DILI-concern</td><td>Unchanged</td></tr></table>"""
DILIST_HTML = """<table><tr><th>DILIST_ID</th><th>Compound Name</th>
<th>DILIst Classification</th><th>Routes of Administration</th></tr>
<tr><td>2</td><td>acetaminophen</td><td>1</td><td>Oral</td></tr>
<tr><td>3</td><td>Example negative</td><td>0</td><td>Oral</td></tr></table>"""


def response(text="", payload=None):
    item = Mock()
    item.text = text
    item.content = text.encode()
    item.json.return_value = payload
    return item


@pytest.fixture
def config(tmp_path):
    return {"reference_evidence": {"cache_dir": str(tmp_path), "timeout_s": 1}}


@pytest.mark.parametrize("fn,html,label,dataset", [
    (lookup_dilirank, FDA_HTML, "vMost-DILI-concern", "DILIrank 2.0"),
    (lookup_ltkb, DILIST_HTML, "1", "LTKB / DILIst (2020)"),
])
def test_complete_table_lookup_and_provenance(config, fn, html, label, dataset):
    with patch.object(ref.requests, "get", return_value=response(html)) as get:
        result = fn(" Acetaminophen ", config)
    assert result["status"] == "live"
    assert result["raw"]["lookup_status"] == "found"
    assert result["raw"]["dataset_record_count"] == 2
    assert result["raw"]["dataset"] == dataset
    assert result["raw"]["retrieved_at"]
    assert len(result["raw"]["response_sha256"]) == 64
    prediction = result["endpoint_predictions"]["hepatotoxicity"]
    assert prediction["label"] == label
    assert prediction["value"] is None
    assert prediction["confidence"] is None
    assert prediction["unit"] == "reference_category"
    assert get.call_args.kwargs["timeout"] == 1


def test_absence_is_not_safety_and_no_fuzzy_match(config):
    with patch.object(ref.requests, "get", return_value=response(FDA_HTML)):
        result = lookup_dilirank("acetaminophen hydrochloride", config)
    assert result["status"] == "live"
    assert result["raw"]["lookup_status"] == "not_found"
    assert result["endpoint_predictions"] == {}


def test_name_alias_does_not_contain_a_toxicity_mapping(config):
    with patch.object(ref.requests, "get", return_value=response(FDA_HTML)):
        result = lookup_dilirank("PARACETAMOL", config)
    assert result["raw"]["query_name"] == "acetaminophen"
    assert result["raw"]["matched_records"][0]["CompoundName"] == "Acetaminophen"


def test_ambiguous_category_is_preserved_without_probability(config):
    with patch.object(ref.requests, "get", return_value=response(FDA_HTML)):
        result = lookup_dilirank("Example ambiguous", config)
    assert result["endpoint_predictions"]["hepatotoxicity"]["label"] == "Ambiguous-DILI-concern"
    assert result["endpoint_predictions"]["hepatotoxicity"]["value"] is None


@pytest.mark.parametrize("fn", [lookup_dilirank, lookup_ltkb, lookup_livertox])
def test_missing_disabled_and_failure_never_produce_mock(fn, config):
    with patch.object(ref.requests, "get", side_effect=requests.Timeout("timeout")) as get:
        assert fn("", config)["status"] == "skipped"
        get.assert_not_called()
        failed = fn("some drug", config)
    assert failed["status"] == "error"
    assert failed["endpoint_predictions"] == {}
    config["reference_evidence"]["allow_network"] = False
    with patch.object(ref.requests, "get") as get:
        disabled = fn("some drug", config)
    get.assert_not_called()
    assert disabled["status"] == "skipped"
    assert disabled["raw"]["lookup_status"] == "disabled"


def test_fresh_cache_offline_and_expired_cache(config, tmp_path):
    with patch.object(ref.requests, "get", return_value=response(FDA_HTML)) as get:
        lookup_dilirank("acetaminophen", config)
        second = lookup_dilirank("example ambiguous", config)
    assert get.call_count == 1  # Cache the complete table, not one drug.
    assert second["raw"]["retrieval_mode"] == "cache"
    config["reference_evidence"]["allow_network"] = False
    assert lookup_dilirank("acetaminophen", config)["status"] == "live"
    path = next(tmp_path.glob("*.json"))
    cached = json.loads(path.read_text())
    cached["cached_at"] = 0
    path.write_text(json.dumps(cached))
    assert lookup_dilirank("acetaminophen", config)["status"] == "skipped"


def test_challenge_and_changed_table_are_errors(config):
    with patch.object(ref.requests, "get", return_value=response("<p>Checking your browser</p>")):
        result = lookup_dilirank("acetaminophen", config)
    assert result["status"] == "error"
    assert result["raw"]["lookup_status"] == "retrieval_error"
    assert result["endpoint_predictions"] == {}


def test_corrupt_cache_is_refetched(config, tmp_path):
    with patch.object(ref.requests, "get", return_value=response(FDA_HTML)):
        lookup_dilirank("acetaminophen", config)
    path = next(tmp_path.glob("*.json"))
    cached = json.loads(path.read_text())
    cached["records"] = None
    path.write_text(json.dumps(cached))
    with patch.object(ref.requests, "get", return_value=response(FDA_HTML)) as get:
        result = lookup_dilirank("acetaminophen", config)
    get.assert_called_once()
    assert result["raw"]["lookup_status"] == "found"


def ncbi_responses(chapter, *, title="Acetaminophen", book="NBK547852"):
    chapter = f'''<OAI-PMH xmlns="http://www.openarchives.org/OAI/2.0/">
      <GetRecord><record><header>
        <identifier>oai:books.ncbi.nlm.nih.gov:548162</identifier>
      </header><metadata><book-part-wrapper>
        <book-meta><book-id book-id-type="pmcid">livertox</book-id></book-meta>
        <book-part><book-part-meta>
          <book-part-id book-part-id-type="art-access-id">NBK548162</book-part-id>
          <title-group><title>{title}</title></title-group>
        </book-part-meta><body>{chapter}</body></book-part>
      </book-part-wrapper></metadata></record></GetRecord></OAI-PMH>'''
    return [response(payload={"esearchresult": {"idlist": ["4854130"]}}),
            response(payload={"result": {"uids": ["4854130"], "4854130": {
                "title": title, "bookaccessionid": book, "chapteraccessionid": "NBK548162"}}}),
            response(chapter)]


@pytest.mark.parametrize("label", ["A", "B", "C", "D", "E", "E*", "X", "A[HD]"])
def test_livertox_resolves_chapter_and_retains_verbatim_category(config, label):
    replies = ncbi_responses(f"<p>Likelihood score: <b>{label}</b> (reported category).</p>")
    with patch.object(ref.requests, "get", side_effect=replies):
        result = lookup_livertox("acetaminophen", config)
    assert result["status"] == "live"
    assert result["endpoint_predictions"]["hepatotoxicity"]["label"] == label
    assert result["raw"]["source_url"].endswith("/NBK548162/")
    assert result["raw"]["likelihood_excerpts"]


@pytest.mark.parametrize("title,book", [("Acetaminophen combinations", "NBK547852"), ("Acetaminophen", "NBK123")])
def test_livertox_rejects_wrong_drug_or_parent_book(config, title, book):
    with patch.object(ref.requests, "get", side_effect=ncbi_responses("", title=title, book=book)) as get:
        result = lookup_livertox("acetaminophen", config)
    assert get.call_count == 2
    assert result["raw"]["lookup_status"] == "not_found"
    assert result["endpoint_predictions"] == {}


@pytest.mark.parametrize("chapter", ["<p>Checking your browser</p>", "<p>Likelihood score: A.</p><p>Likelihood score: E.</p>"])
def test_identified_chapter_without_unique_score_remains_unscored(config, tmp_path, chapter):
    with patch.object(ref.requests, "get", side_effect=ncbi_responses(chapter)):
        result = lookup_livertox("acetaminophen", config)
    assert result["raw"]["lookup_status"] == "found_unscored"
    assert result["raw"]["matched_records"][0]["accession"] == "NBK548162"
    assert result["endpoint_predictions"] == {}
    assert result["warnings"]
    assert not list(tmp_path.glob("*.json"))


def test_ncbi_api_error_is_not_not_found(config):
    with patch.object(ref.requests, "get", return_value=response(payload={"error": "API rate limit exceeded"})):
        result = lookup_livertox("acetaminophen", config)
    assert result["status"] == "error"
    assert result["raw"]["lookup_status"] == "retrieval_error"


def test_reference_outputs_survive_aggregation_even_without_hits(config):
    with patch.object(ref.requests, "get", return_value=response(FDA_HTML)):
        found = lookup_dilirank("acetaminophen", config)
        absent = lookup_ltkb("unknown", {"reference_evidence": {"allow_network": False, "cache_dir": config["reference_evidence"]["cache_dir"]}})
    predictor = {"tool": "ADMETlab 3.0", "status": "live", "endpoint_predictions": {
        "hepatotoxicity": {"value": 0.4, "unit": "probability", "label": "moderate"}}}
    formatted = format_prediction_results([predictor, found, absent])
    assert formatted["reference_outputs"]["LTKB"]["raw"] == absent["raw"]
    assert formatted["reference_outputs"]["LTKB"]["status"] == "skipped"
    assert formatted["reference_outputs"]["DILIrank"]["raw"] == found["raw"]
    assert formatted["reference_evidence"][0]["label"] == "vMost-DILI-concern"
    assert all(p["tool"] == "ADMETlab 3.0" for p in formatted["toxicity_predictions"])
    assert formatted["aggregated_predictions"]["hepatotoxicity"]["tool_count"] == 1


def test_agent_passes_config_and_graph_retains_reference_outputs(config):
    from contextlib import ExitStack
    from langgraph.graph import StateGraph, START, END
    from agents.state import DrugToxState
    from agents.toxicity_agent import toxicity_agent_node

    config["reference_evidence"]["allow_network"] = False
    graph = StateGraph(DrugToxState)
    graph.add_node("toxicity", toxicity_agent_node)
    graph.add_edge(START, "toxicity")
    graph.add_edge("toxicity", END)
    with ExitStack() as stack:
        stack.enter_context(patch("agents.toxicity_agent._safe_tool_call", return_value={
            "tool": "ADMETlab 3.0", "status": "error", "endpoint_predictions": {}}))
        stack.enter_context(patch("agents.toxicity_agent.publish"))
        stack.enter_context(patch("agents.toxicity_agent.log_agent_execution"))
        stack.enter_context(patch("agents.toxicity_agent.record_provenance"))
        get = stack.enter_context(patch.object(ref.requests, "get"))
        result = graph.compile().invoke({"run_id": "ref-test", "smiles": "CCO",
            "drug_name": "uncatalogued drug", "target_endpoints": [], "config": config})
    get.assert_not_called()
    assert set(result["reference_outputs"]) == {"DILIrank", "LTKB", "LiverTox"}
    assert all(v["status"] == "skipped" for v in result["reference_outputs"].values())
    assert result["reference_evidence"] == []
