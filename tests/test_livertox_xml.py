"""Official full-text XML retrieval and drug-identity regression checks."""
from unittest.mock import Mock, patch

import pytest
import requests

from tools import hepatotoxicity_evidence as ref
from tools.toxicity_tools import lookup_livertox


def chapter_xml(body, *, accession="NBK548162", title="Acetaminophen",
                book="livertox", identifier="548162", deleted=False):
    status = ' status="deleted"' if deleted else ''
    return f'''<OAI-PMH xmlns="http://www.openarchives.org/OAI/2.0/">
      <GetRecord><record><header{status}>
        <identifier>oai:books.ncbi.nlm.nih.gov:{identifier}</identifier>
      </header><metadata><book-part-wrapper xmlns="https://jats.nlm.nih.gov/ns/extensions/bits/2.0/">
        <book-meta><book-id book-id-type="pmcid">{book}</book-id></book-meta>
        <book-part><book-part-meta>
          <book-part-id book-part-id-type="art-access-id">{accession}</book-part-id>
          <title-group><title>{title}</title></title-group>
        </book-part-meta><body>{body}</body></book-part>
      </book-part-wrapper></metadata></record></GetRecord></OAI-PMH>'''


def response(text="", payload=None):
    item = Mock()
    item.text, item.content = text, text.encode()
    item.json.return_value = payload
    return item


def replies(xml):
    return [response(payload={"esearchresult": {"idlist": ["4854130"]}}),
            response(payload={"result": {"uids": ["4854130"], "4854130": {
                "title": "Acetaminophen", "bookaccessionid": "NBK547852",
                "chapteraccessionid": "NBK548162"}}}), response(xml)]


@pytest.fixture
def config(tmp_path):
    return {"reference_evidence": {"cache_dir": str(tmp_path), "timeout_s": 1}}


def test_official_xml_preserves_dose_qualifier_and_provenance(config):
    xml = chapter_xml('<p>Likelihood score: <bold>A</bold><sup>[HD]</sup> (high doses).</p>')
    with patch.object(ref.requests, "get", side_effect=replies(xml)) as get:
        result = lookup_livertox("acetaminophen", config)
    assert result["raw"]["lookup_status"] == "found"
    prediction = result["endpoint_predictions"]["hepatotoxicity"]
    assert prediction["label"] == "A[HD]"
    assert prediction["value"] is None
    assert prediction["confidence"] is None
    fulltext_call = get.call_args_list[2]
    assert fulltext_call.args[0] == "https://api.ncbi.nlm.nih.gov/lit/oai/books/"
    assert fulltext_call.kwargs["params"] == {
        "verb": "GetRecord", "identifier": "oai:books.ncbi.nlm.nih.gov:548162",
        "metadataPrefix": "nbk_ftext"}
    assert result["raw"]["fulltext_format"] == "oai_xml"
    assert "GetRecord" in result["raw"]["fulltext_url"]
    assert result["raw"]["source_url"].endswith("/NBK548162/")
    assert len(result["raw"]["response_sha256"]) == 64
    config["reference_evidence"]["allow_network"] = False
    with patch.object(ref.requests, "get") as offline:
        cached = lookup_livertox("acetaminophen", config)
    offline.assert_not_called()
    assert cached["raw"]["retrieval_mode"] == "cache"
    assert cached["endpoint_predictions"] == result["endpoint_predictions"]


@pytest.mark.parametrize("xml", [
    chapter_xml('<p>Likelihood score: A.</p>', identifier="548608"),
    chapter_xml('<p>Likelihood score: A.</p>', accession="NBK548608"),
    chapter_xml('<p>Likelihood score: A.</p>', title="Regorafenib"),
    chapter_xml('<p>Likelihood score: A.</p>', book="unrelated"),
    chapter_xml('<p>Likelihood score: A.</p>', deleted=True),
    '<OAI-PMH xmlns="http://www.openarchives.org/OAI/2.0/"><error code="cannotDisseminateFormat">No full text</error></OAI-PMH>',
    '<html><p>Checking your browser</p></html>',
    '<unclosed>',
    chapter_xml('<p>No likelihood classification supplied.</p>'),
    chapter_xml('<p>Likelihood score: A.</p><p>Likelihood score: E.</p>'),
])
def test_unverified_or_unscored_xml_never_becomes_evidence(config, tmp_path, xml):
    with patch.object(ref.requests, "get", side_effect=replies(xml)):
        result = lookup_livertox("acetaminophen", config)
    assert result["raw"]["lookup_status"] == "found_unscored"
    assert result["endpoint_predictions"] == {}
    assert result["warnings"]
    assert not list(tmp_path.glob("*.json"))


def test_xml_timeout_retains_identified_chapter_without_caching(config, tmp_path):
    with patch.object(ref.requests, "get", side_effect=replies("")[:2] + [requests.Timeout("timeout")]):
        result = lookup_livertox("acetaminophen", config)
    assert result["raw"]["lookup_status"] == "found_unscored"
    assert result["raw"]["matched_records"][0]["accession"] == "NBK548162"
    assert result["endpoint_predictions"] == {}
    assert not list(tmp_path.glob("*.json"))
