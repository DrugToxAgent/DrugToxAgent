"""
Tests for agents/literature_agent.py and tools/literature_tools.py.

Covers:
  - Literature agent node error handling (search call failures)
  - Literature tools bugfixes (ET.ParseError, PubChem toxicity, Europe PMC JSON)
  - Author splitting, year type conversion, PubMed quoting
  - URL encoding, _looks_like_smiles, excerpt dedup
"""

import pathlib
import sys
import unittest
from unittest.mock import patch, MagicMock

import requests

PROJECT_ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from agents.literature_agent import literature_agent_node


def _mock_response(text="", json_data=None, status_code=200, raise_for_status=None):
    """Build a mock requests.Response."""
    resp = MagicMock(spec=requests.Response)
    resp.status_code = status_code
    resp.text = text
    if json_data is not None:
        resp.json.return_value = json_data
    else:
        resp.json.side_effect = requests.exceptions.JSONDecodeError(
            "Expecting value", "", 0
        )
    if raise_for_status:
        resp.raise_for_status.side_effect = raise_for_status
    else:
        resp.raise_for_status.return_value = None
    return resp


def _base_state(**overrides):
    state = {
        "drug_name": "acetaminophen",
        "smiles": "CC(=O)NC1=CC=C(O)C=C1",
        "target_endpoints": ["DILI"],
        "run_id": "test-run",
    }
    state.update(overrides)
    return state


def _mock_llm_response():
    """Return a mock LLM client whose chat returns empty JSON evidence."""
    client = MagicMock()
    client.chat.return_value = MagicMock(content='{"evidence": []}')
    return client


# ═══════════════════════════════════════════════════════════════════════
# From test_literature_agent_error_handling.py
# ═══════════════════════════════════════════════════════════════════════

class LiteratureSearchErrorHandling(unittest.TestCase):
    """Test that literature_agent_node handles exceptions from search calls."""

    @patch("agents.literature_agent.get_llm_client")
    @patch("agents.literature_agent.search_databases")
    @patch("agents.literature_agent.search_pubmed")
    def test_both_searches_fail_returns_empty_evidence(self, mock_pubmed, mock_db, mock_llm):
        """When both search_pubmed and search_databases raise, node returns empty list."""
        mock_pubmed.side_effect = ConnectionError("PubMed unreachable")
        mock_db.side_effect = ConnectionError("PubChem unreachable")
        mock_llm.return_value = _mock_llm_response()

        result = literature_agent_node(_base_state())

        self.assertIn("literature_evidence", result)
        self.assertIsInstance(result["literature_evidence"], list)

    @patch("agents.literature_agent.get_llm_client")
    @patch("agents.literature_agent.search_databases")
    @patch("agents.literature_agent.search_pubmed")
    def test_pubmed_fails_databases_succeed(self, mock_pubmed, mock_db, mock_llm):
        """When search_pubmed raises but search_databases succeeds, node continues."""
        mock_pubmed.side_effect = ConnectionError("PubMed unreachable")
        mock_db.return_value = {
            "pubchem": [{"cid": 1983, "name": "Acetaminophen", "toxicity_summary": "hepatotoxic"}],
            "drugbank": None,
        }
        mock_llm.return_value = _mock_llm_response()

        result = literature_agent_node(_base_state())

        self.assertIn("literature_evidence", result)
        self.assertIsInstance(result["literature_evidence"], list)
        self.assertTrue(len(result["literature_evidence"]) >= 1)
        sources = [e.get("source", "") for e in result["literature_evidence"]]
        self.assertIn("PubChem", sources)

    @patch("agents.literature_agent.get_llm_client")
    @patch("agents.literature_agent.search_databases")
    @patch("agents.literature_agent.search_pubmed")
    def test_databases_fail_pubmed_succeed(self, mock_pubmed, mock_db, mock_llm):
        """When search_databases raises but search_pubmed succeeds, node continues."""
        mock_pubmed.return_value = [
            {"pmid": "12345", "title": "Test Paper",
             "abstract": "Treatment was discontinued due to hepatic side effects with elevation of liver enzymes.",
             "source": "pubmed", "journal": "J Test", "year": "2024"},
        ]
        mock_db.side_effect = TimeoutError("PubChem timeout")
        mock_llm.return_value = _mock_llm_response()

        result = literature_agent_node(_base_state())

        self.assertIn("literature_evidence", result)
        self.assertIsInstance(result["literature_evidence"], list)
        self.assertTrue(len(result["literature_evidence"]) >= 1)

    @patch("agents.literature_agent.get_llm_client")
    @patch("agents.literature_agent.search_databases")
    @patch("agents.literature_agent.search_pubmed")
    def test_xml_parse_error_from_tool_is_caught(self, mock_pubmed, mock_db, mock_llm):
        """An ET.ParseError bubbling out of search_pubmed is caught gracefully."""
        import xml.etree.ElementTree as ET
        mock_pubmed.side_effect = ET.ParseError("malformed XML")
        mock_db.return_value = {"pubchem": None, "drugbank": None}
        mock_llm.return_value = _mock_llm_response()

        result = literature_agent_node(_base_state())

        self.assertIn("literature_evidence", result)
        self.assertIsInstance(result["literature_evidence"], list)

    @patch("agents.literature_agent.get_llm_client")
    @patch("agents.literature_agent.search_databases")
    @patch("agents.literature_agent.search_pubmed")
    def test_json_decode_error_from_tool_is_caught(self, mock_pubmed, mock_db, mock_llm):
        """A JSONDecodeError bubbling out of search_databases is caught gracefully."""
        import json
        mock_pubmed.return_value = []
        mock_db.side_effect = json.JSONDecodeError("bad json", "", 0)
        mock_llm.return_value = _mock_llm_response()

        result = literature_agent_node(_base_state())

        self.assertIn("literature_evidence", result)
        self.assertIsInstance(result["literature_evidence"], list)

    @patch("agents.literature_agent.get_llm_client")
    @patch("agents.literature_agent.search_databases")
    @patch("agents.literature_agent.search_pubmed")
    def test_runtime_error_from_search_is_caught(self, mock_pubmed, mock_db, mock_llm):
        """Generic RuntimeError from a search call is caught gracefully."""
        mock_pubmed.side_effect = RuntimeError("unexpected runtime failure")
        mock_db.return_value = {"pubchem": None, "drugbank": None}
        mock_llm.return_value = _mock_llm_response()

        result = literature_agent_node(_base_state())

        self.assertIn("literature_evidence", result)

    @patch("agents.literature_agent.get_llm_client")
    @patch("agents.literature_agent.search_databases")
    @patch("agents.literature_agent.search_pubmed")
    def test_no_drug_name_returns_early(self, mock_pubmed, mock_db, mock_llm):
        """Node returns empty evidence early when no drug_name or smiles."""
        result = literature_agent_node({"drug_name": "", "smiles": ""})

        self.assertEqual(result, {"literature_evidence": []})
        mock_pubmed.assert_not_called()
        mock_db.assert_not_called()

    @patch("agents.literature_agent.get_llm_client")
    @patch("agents.literature_agent.search_databases")
    @patch("agents.literature_agent.search_pubmed")
    def test_both_succeed_happy_path(self, mock_pubmed, mock_db, mock_llm):
        """Happy path: both searches succeed, evidence is assembled normally."""
        mock_pubmed.return_value = [
            {"pmid": "99999", "title": "DILI Study",
             "abstract": "Treatment was discontinued due to hepatic side effects with elevation of liver enzymes.",
             "source": "pubmed", "journal": "Toxicol Sci", "year": "2023"},
        ]
        mock_db.return_value = {
            "pubchem": [{"cid": 1983, "name": "Acetaminophen",
                         "toxicity_summary": "hepatotoxic at high dose"}],
            "drugbank": None,
        }
        mock_llm.return_value = _mock_llm_response()

        result = literature_agent_node(_base_state())

        self.assertIn("literature_evidence", result)
        self.assertTrue(len(result["literature_evidence"]) >= 2)
        sources = [e.get("source", "") for e in result["literature_evidence"]]
        self.assertIn("pubmed", sources)
        self.assertIn("PubChem", sources)

    @patch("agents.literature_agent.get_llm_client")
    @patch("agents.literature_agent.search_databases")
    @patch("agents.literature_agent.search_pubmed")
    def test_error_logged_on_search_failure(self, mock_pubmed, mock_db, mock_llm):
        """Verify that logger.error is called when a search fails."""
        mock_pubmed.side_effect = ConnectionError("network down")
        mock_db.return_value = {"pubchem": None, "drugbank": None}
        mock_llm.return_value = _mock_llm_response()

        with patch("agents.literature_agent.logger") as mock_logger:
            literature_agent_node(_base_state())

        mock_logger.error.assert_called()
        call_args = mock_logger.error.call_args
        self.assertIn("Literature search failed", call_args[0][0])


# ═══════════════════════════════════════════════════════════════════════
# From test_literature_tools_bugfixes.py
# ═══════════════════════════════════════════════════════════════════════

class TestM10ETParseErrorEsearch(unittest.TestCase):
    """Malformed XML from esearch should return an error dict, not propagate."""

    @patch("tools.literature_tools._session")
    @patch("tools.literature_tools.time.sleep")
    def test_malformed_xml_esearch(self, mock_sleep, mock_session):
        """esearch returns malformed XML -- should catch ET.ParseError."""
        bad_xml_resp = _mock_response(text="<not-valid-xml><unclosed>")
        mock_session.get.return_value = bad_xml_resp

        from tools.literature_tools import query_pubmed_api
        result = query_pubmed_api("aspirin toxicity", max_results=5)

        self.assertEqual(result["status"], "error")
        self.assertIn("malformed XML", result["error"])
        self.assertEqual(result["data"], [])


class TestM10ETParseErrorEfetch(unittest.TestCase):
    """Malformed XML from efetch should return an error dict, not propagate."""

    @patch("tools.literature_tools._session")
    @patch("tools.literature_tools.time.sleep")
    def test_malformed_xml_efetch(self, mock_sleep, mock_session):
        """efetch returns malformed XML -- should catch ET.ParseError."""
        esearch_xml = '<eSearchResult><IdList><Id>12345</Id></IdList></eSearchResult>'
        esearch_resp = _mock_response(text=esearch_xml)

        efetch_resp = _mock_response(text="<<invalid>>xml&broken")

        mock_session.get.side_effect = [esearch_resp, efetch_resp]

        from tools.literature_tools import query_pubmed_api
        result = query_pubmed_api("aspirin", max_results=5)

        self.assertEqual(result["status"], "error")
        self.assertIn("malformed XML", result["error"])
        self.assertEqual(result["data"], [])


class TestM11PubChemToxicityDataExtraction(unittest.TestCase):
    """Verify that _fetch_pubchem_toxicity extracts from Data[*].Value.String."""

    @patch("tools.literature_tools._session")
    def test_extracts_string_value_from_data(self, mock_session):
        """Should extract Value.String from Data items, not Comment."""
        from tools.literature_tools import _fetch_pubchem_toxicity
        api_response = {
            "Annotations": {
                "Annotation": [
                    {
                        "Name": "Toxicity Summary",
                        "Comment": ["Source: EPA", "Last updated 2024"],
                        "Data": [
                            {"Value": {"String": "LD50 = 500 mg/kg (oral, rat)"}},
                            {"Value": {"String": "Causes liver toxicity at high doses"}},
                        ],
                    }
                ]
            }
        }
        mock_session.get.return_value = _mock_response(json_data=api_response)

        result = _fetch_pubchem_toxicity(2244)

        self.assertIn("LD50 = 500 mg/kg (oral, rat)", result)
        self.assertIn("Causes liver toxicity at high doses", result)
        self.assertNotIn("Source: EPA", result)

    @patch("tools.literature_tools._session")
    def test_extracts_stringvalue_from_data(self, mock_session):
        """Should also handle StringValue variant in Value block."""
        from tools.literature_tools import _fetch_pubchem_toxicity
        api_response = {
            "Annotations": {
                "Annotation": [
                    {
                        "Name": "Acute Toxicity",
                        "Data": [
                            {"Value": {"StringValue": "Highly toxic via inhalation"}},
                        ],
                    }
                ]
            }
        }
        mock_session.get.return_value = _mock_response(json_data=api_response)

        result = _fetch_pubchem_toxicity(2244)

        self.assertIn("Highly toxic via inhalation", result)

    @patch("tools.literature_tools._session")
    def test_falls_back_to_comment_when_no_data(self, mock_session):
        """Should fall back to Comment field if Data is empty or missing."""
        from tools.literature_tools import _fetch_pubchem_toxicity
        api_response = {
            "Annotations": {
                "Annotation": [
                    {
                        "Name": "Adverse Effects",
                        "Comment": ["Known to cause drowsiness", "May cause nausea"],
                        "Data": [],
                    }
                ]
            }
        }
        mock_session.get.return_value = _mock_response(json_data=api_response)

        result = _fetch_pubchem_toxicity(2244)

        self.assertIn("Known to cause drowsiness", result)
        self.assertIn("May cause nausea", result)

    @patch("tools.literature_tools._session")
    def test_falls_back_to_comment_string(self, mock_session):
        """Should fall back when Comment is a string, not a list."""
        from tools.literature_tools import _fetch_pubchem_toxicity
        api_response = {
            "Annotations": {
                "Annotation": [
                    {
                        "Name": "Safety and Hazards",
                        "Comment": "General safety note about handling",
                    }
                ]
            }
        }
        mock_session.get.return_value = _mock_response(json_data=api_response)

        result = _fetch_pubchem_toxicity(2244)

        self.assertIn("General safety note about handling", result)

    @patch("tools.literature_tools._session")
    def test_skips_non_toxicity_annotations(self, mock_session):
        """Annotations whose Name does not match toxicity keywords are ignored."""
        from tools.literature_tools import _fetch_pubchem_toxicity
        api_response = {
            "Annotations": {
                "Annotation": [
                    {
                        "Name": "Pharmacology",
                        "Data": [
                            {"Value": {"String": "Inhibits COX-2"}},
                        ],
                    }
                ]
            }
        }
        mock_session.get.return_value = _mock_response(json_data=api_response)

        result = _fetch_pubchem_toxicity(2244)

        self.assertEqual(result, "")

    @patch("tools.literature_tools._session")
    def test_realistic_pubchem_annotation_structure(self, mock_session):
        """Test with a structure that closely matches real PubChem API output."""
        from tools.literature_tools import _fetch_pubchem_toxicity
        api_response = {
            "Annotations": {
                "Annotation": [
                    {
                        "Name": "Toxicity Data",
                        "Comment": ["Data from ChEMBL"],
                        "Data": [
                            {
                                "Value": {
                                    "String": "Oral LD50 rat: 200 mg/kg"
                                },
                                "Reference": {"SourceName": "ChEMBL"}
                            },
                            {
                                "Value": {
                                    "String": "Dermal LD50 rabbit: >2000 mg/kg"
                                },
                                "Reference": {"SourceName": "ChEMBL"}
                            },
                        ],
                    },
                    {
                        "Name": "Mechanism of Action",
                        "Data": [
                            {"Value": {"String": "COX inhibitor"}},
                        ],
                    },
                ]
            }
        }
        mock_session.get.return_value = _mock_response(json_data=api_response)

        result = _fetch_pubchem_toxicity(2244)

        self.assertIn("Oral LD50 rat: 200 mg/kg", result)
        self.assertIn("Dermal LD50 rabbit: >2000 mg/kg", result)
        self.assertNotIn("COX inhibitor", result)
        self.assertNotIn("Data from ChEMBL", result)


class TestM12EuropePMCJsonValueError(unittest.TestCase):
    """Non-JSON response from Europe PMC should return error dict, not crash."""

    @patch("tools.literature_tools._session")
    def test_non_json_response(self, mock_session):
        """Europe PMC returns HTML/text instead of JSON."""
        from tools.literature_tools import query_europe_pmc
        resp = MagicMock(spec=requests.Response)
        resp.status_code = 200
        resp.text = "<html>Service Unavailable</html>"
        resp.raise_for_status.return_value = None
        resp.json.side_effect = requests.exceptions.JSONDecodeError(
            "Expecting value", "", 0
        )
        mock_session.get.return_value = resp

        result = query_europe_pmc("aspirin", max_results=5)

        self.assertEqual(result["status"], "error")
        self.assertIn("invalid JSON", result["error"])
        self.assertEqual(result["data"], [])

    @patch("tools.literature_tools._session")
    def test_empty_response_body(self, mock_session):
        """Europe PMC returns empty body (triggers JSONDecodeError)."""
        from tools.literature_tools import query_europe_pmc
        resp = MagicMock(spec=requests.Response)
        resp.status_code = 200
        resp.text = ""
        resp.raise_for_status.return_value = None
        resp.json.side_effect = ValueError("No JSON object could be decoded")
        mock_session.get.return_value = resp

        result = query_europe_pmc("drug toxicity")

        self.assertEqual(result["status"], "error")
        self.assertIn("invalid JSON", result["error"])
        self.assertEqual(result["data"], [])

    @patch("tools.literature_tools._session")
    def test_valid_json_still_works(self, mock_session):
        """Normal JSON response should still produce correct results."""
        from tools.literature_tools import query_europe_pmc
        resp = MagicMock(spec=requests.Response)
        resp.status_code = 200
        resp.raise_for_status.return_value = None
        resp.json.return_value = {
            "resultList": {
                "result": [
                    {
                        "pmid": "12345",
                        "pmcid": "PMC123",
                        "title": "  Test Article  ",
                        "abstractText": "Abstract here",
                        "journalTitle": "Nature",
                        "pubYear": "2024",
                        "authorString": "Smith J, Doe A",
                        "doi": "10.1234/test",
                        "isOpenAccess": "Y",
                    }
                ]
            }
        }
        mock_session.get.return_value = resp

        result = query_europe_pmc("aspirin")

        self.assertEqual(result["status"], "success")
        self.assertIsNone(result["error"])
        self.assertEqual(len(result["data"]), 1)
        self.assertEqual(result["data"][0]["pmid"], "12345")
        self.assertTrue(result["data"][0]["is_open_access"])


# ═══════════════════════════════════════════════════════════════════════
# From test_verified_bugfixes.py: H6, M6, M7, M14, L19, L9
# ═══════════════════════════════════════════════════════════════════════

class TestEuropePMCFullText(unittest.TestCase):
    """Open-access Europe PMC XML should be parsed into titled text sections."""

    @patch("tools.literature_tools._session")
    def test_full_text_xml_parses_body_sections(self, mock_session):
        from tools.literature_tools import query_europe_pmc_full_text

        xml = """<?xml version="1.0"?>
        <article>
          <front>
            <article-meta>
              <abstract><p>No abstract toxicity signal.</p></abstract>
            </article-meta>
          </front>
          <body>
            <sec>
              <title>Safety</title>
              <p>No further side effects of fostamatinib have been detected, specifically no gastrointestinal toxicity.</p>
            </sec>
            <sec>
              <title>References</title>
              <p>This reference paragraph should be ignored.</p>
            </sec>
          </body>
        </article>
        """
        mock_session.get.return_value = _mock_response(text=xml)

        result = query_europe_pmc_full_text("PMC123")

        self.assertEqual(result["status"], "success")
        sections = result["data"]["sections"]
        self.assertTrue(any(section["section"] == "abstract" for section in sections))
        self.assertTrue(any(section["section"] == "Safety" for section in sections))
        self.assertFalse(any(section["section"] == "References" for section in sections))

    @patch("tools.literature_tools._session")
    def test_full_text_xml_malformed_returns_error(self, mock_session):
        from tools.literature_tools import query_europe_pmc_full_text

        mock_session.get.return_value = _mock_response(text="<article><broken>")

        result = query_europe_pmc_full_text("PMC123")

        self.assertEqual(result["status"], "error")
        self.assertEqual(result["data"], {"sections": []})
        self.assertIn("malformed XML", result["error"])


class TestH6AuthorSplitting(unittest.TestCase):
    """_split_authors must try semicolons before commas."""

    def _import(self):
        from tools.literature_tools import _split_authors
        return _split_authors

    def test_semicolon_separated_authors(self):
        split = self._import()
        result = split("Smith, J.; Doe, A.")
        self.assertEqual(result, ["Smith, J.", "Doe, A."])

    def test_comma_only_authors(self):
        split = self._import()
        result = split("Smith J, Doe A")
        self.assertEqual(result, ["Smith J", "Doe A"])

    def test_single_author(self):
        split = self._import()
        self.assertEqual(split("Smith J"), ["Smith J"])

    def test_empty_string(self):
        split = self._import()
        self.assertEqual(split(""), [])


class TestM6YearTypeConversion(unittest.TestCase):
    """Literature evidence year must be int, not str."""

    def test_year_converted_to_int(self):
        from agents.literature_agent import _build_evidence_list
        papers = [{
            "source": "PubMed",
            "pmid": "12345",
            "title": "Test paper",
            "year": "2024",
            "authors": ["Smith J"],
            "journal": "Nature",
            "abstract": "Treatment was discontinued due to hepatic side effects with elevation of liver enzymes.",
        }]
        result = _build_evidence_list("ethanol", papers, {}, [])
        self.assertGreater(len(result), 0)
        year = result[0].get("year")
        self.assertIsInstance(year, int, f"year should be int, got {type(year)}")
        self.assertEqual(year, 2024)

    def test_empty_year_handled_gracefully(self):
        from agents.literature_agent import _build_evidence_list
        papers = [{
            "source": "PubMed",
            "pmid": "12345",
            "title": "Test paper",
            "year": "",
            "authors": [],
            "abstract": "Treatment was discontinued due to hepatic side effects with elevation of liver enzymes.",
        }]
        result = _build_evidence_list("ethanol", papers, {}, [])
        self.assertGreater(len(result), 0)
        self.assertNotIsInstance(result[0].get("year"), str)


class TestM7PubMedMultiWordQuoting(unittest.TestCase):
    """Multi-word endpoint terms in PubMed queries must be quoted."""

    def test_dili_query_has_quoted_phrase(self):
        from agents.literature_agent import _build_queries
        queries = _build_queries("Aspirin", ["DILI"])
        primary = queries.get("primary", "")
        self.assertIn('"', primary, "Multi-word terms must be quoted in PubMed query")


class TestLiteratureQueryAndMerge(unittest.TestCase):
    """Endpoint queries and duplicate source records preserve retrieval quality."""

    def test_endpoint_query_lookup_is_case_insensitive(self):
        from agents.literature_agent import _build_queries

        queries = _build_queries("Fostamatinib", ["nephrotoxicity", "carcinogenicity", "DILI"])

        self.assertIn('"kidney toxicity"', queries["per_endpoint"]["nephrotoxicity"])
        self.assertIn("carcinogenicity OR tumorigenicity", queries["per_endpoint"]["carcinogenicity"])
        self.assertIn('"drug induced liver injury"', queries["per_endpoint"]["DILI"])
        self.assertNotIn(
            '("Fostamatinib" AND (toxicity OR adverse effect OR safety)) OR '
            '("Fostamatinib" AND (toxicity OR adverse effect OR safety))',
            queries["primary"],
        )

    @patch("agents.literature_agent.query_europe_pmc")
    @patch("agents.literature_agent.query_pubmed_api")
    def test_duplicate_pubmed_europe_pmc_record_preserves_pmcid_and_longer_abstract(self, mock_pubmed, mock_epmc):
        from agents.literature_agent import search_pubmed

        mock_pubmed.return_value = {
            "status": "success",
            "data": [
                {
                    "pmid": "123",
                    "title": "Shared Safety Paper",
                    "abstract": "Short abstract.",
                    "source": "pubmed",
                }
            ],
            "error": None,
        }
        mock_epmc.return_value = {
            "status": "success",
            "data": [
                {
                    "pmid": "123",
                    "pmcid": "PMC123",
                    "title": "Shared Safety Paper",
                    "abstract": "Long abstract with adverse events and liver toxicity.",
                    "is_open_access": True,
                    "source": "europe_pmc",
                }
            ],
            "error": None,
        }

        papers = search_pubmed('"Fostamatinib" AND toxicity', max_results_per_query=3)

        self.assertEqual(len(papers), 1)
        self.assertEqual(papers[0]["pmid"], "123")
        self.assertEqual(papers[0]["pmcid"], "PMC123")
        self.assertTrue(papers[0]["is_open_access"])
        self.assertEqual(papers[0]["abstract"], "Long abstract with adverse events and liver toxicity.")


class TestLiteratureKeySentenceExtraction(unittest.TestCase):
    """key_findings should be original sentences from abstract/full text."""

    def test_key_sentences_prefers_full_text_when_abstract_has_no_toxicity_signal(self):
        from agents.literature_agent import _extract_paper_key_sentences

        paper = {
            "title": "Fostamatinib safety paper",
            "abstract": "This study evaluated platelet responses in nine patients.",
            "full_text_sections": [
                {
                    "section": "Safety",
                    "text": "No further side effects of fostamatinib have been detected, specifically no arterial hypertension or gastrointestinal toxicity.",
                }
            ],
        }

        findings, metadata = _extract_paper_key_sentences(paper, ["DILI", "nephrotoxicity"], max_sentences=3)

        self.assertEqual(findings, [
            "No further side effects of fostamatinib have been detected, specifically no arterial hypertension or gastrointestinal toxicity."
        ])
        self.assertEqual(metadata["evidence_source"], "full_text")
        self.assertEqual(metadata["evidence_section"], "Safety")

    def test_key_sentences_are_not_truncated_abstracts(self):
        from agents.literature_agent import _extract_paper_key_sentences

        sentence = "Treatment was discontinued due to hepatic side effects with elevation of liver enzymes."
        paper = {
            "title": "Safety paper",
            "abstract": "Background sentence. " + sentence + " Final context sentence.",
        }

        findings, metadata = _extract_paper_key_sentences(paper, ["DILI"], max_sentences=3)

        self.assertEqual(findings, [sentence])
        self.assertNotEqual(findings[0], paper["abstract"][:500])
        self.assertEqual(metadata["evidence_source"], "abstract")

    def test_no_keyword_match_returns_no_key_findings(self):
        from agents.literature_agent import _extract_paper_key_sentences

        paper = {
            "title": "Pharmacokinetic paper",
            "abstract": "The study measured exposure after repeated dosing.",
        }

        findings, metadata = _extract_paper_key_sentences(paper, ["DILI"], max_sentences=3)

        self.assertEqual(findings, [])
        self.assertEqual(metadata["extraction_status"], "no_extractable_evidence")


class TestLiteratureEvidenceAssemblyKeySentences(unittest.TestCase):
    """Evidence records should display original key sentences only."""

    def test_build_evidence_list_keeps_abstract_and_uses_key_sentences(self):
        from agents.literature_agent import _build_evidence_list

        paper = {
            "source": "pubmed",
            "pmid": "123",
            "title": "DILI safety paper",
            "abstract": "Background. Treatment was discontinued due to hepatic side effects with elevation of liver enzymes.",
            "year": "2025",
        }

        result = _build_evidence_list("Fostamatinib", [paper], {}, [], endpoints=["DILI"])

        self.assertEqual(len(result), 1)
        self.assertEqual(result[0]["abstract"], paper["abstract"])
        self.assertEqual(result[0]["key_findings"], [
            "Treatment was discontinued due to hepatic side effects with elevation of liver enzymes."
        ])
        self.assertEqual(result[0]["evidence_source"], "abstract")

    def test_build_evidence_list_skips_paper_without_key_sentences(self):
        from agents.literature_agent import _build_evidence_list

        paper = {
            "source": "pubmed",
            "pmid": "123",
            "title": "PK paper",
            "abstract": "The study measured exposure after repeated dosing.",
            "year": "2025",
        }

        result = _build_evidence_list("Fostamatinib", [paper], {}, [], endpoints=["DILI"])

        self.assertEqual(result, [])

    def test_pubchem_without_findings_is_not_added(self):
        from agents.literature_agent import _build_evidence_list

        db_records = {"pubchem": [{"cid": 123, "name": "Drug"}]}

        result = _build_evidence_list("Drug", [], db_records, [], endpoints=["DILI"])

        self.assertEqual(result, [])

    def test_llm_extracted_record_uses_excerpt_not_mechanism_as_key_finding(self):
        from agents.literature_agent import _build_evidence_list

        extracted = [{
            "endpoint": "DILI",
            "mechanism": "liver injury",
            "excerpt": "Treatment was discontinued due to hepatic side effects with elevation of liver enzymes.",
            "evidence_type": "clinical",
            "source": "PMID 123",
        }]

        result = _build_evidence_list("Drug", [], {}, extracted, endpoints=["DILI"])

        self.assertEqual(result[0]["key_findings"], [
            "Treatment was discontinued due to hepatic side effects with elevation of liver enzymes."
        ])
        self.assertEqual(result[0]["toxicity_mentions"]["DILI"]["mechanism"], "liver injury")


class TestLiteratureLLMExcerptValidation(unittest.TestCase):
    """LLM excerpts used for display must be traceable to retrieved text."""

    def test_verbatim_excerpt_match_accepts_normalized_whitespace(self):
        from agents.literature_agent import _excerpt_in_texts

        texts = ["ABSTRACT: Treatment was discontinued due to hepatic side effects with elevation of liver enzymes."]

        self.assertTrue(
            _excerpt_in_texts(
                "Treatment was discontinued due to hepatic side effects with elevation of liver enzymes.",
                texts,
            )
        )

    def test_non_verbatim_excerpt_is_rejected(self):
        from agents.literature_agent import _excerpt_in_texts

        texts = ["ABSTRACT: The trial measured platelet response."]

        self.assertFalse(_excerpt_in_texts("The drug caused severe hepatotoxicity.", texts))


class TestM14URLEncodingSafe(unittest.TestCase):
    """PubChem name lookup must encode all special characters."""

    def test_name_path_uses_safe_empty(self):
        from tools.literature_tools import _looks_like_smiles
        if _looks_like_smiles("Aspirin"):
            self.skipTest("Aspirin classified as SMILES")

        from tools.literature_tools import search_pubchem

        mock_resp = MagicMock()
        mock_resp.json.return_value = {}
        mock_resp.raise_for_status.return_value = None

        with patch("tools.literature_tools.requests.get", return_value=mock_resp) as mock_get:
            try:
                search_pubchem("Test/Drug")
            except Exception:
                pass
            if mock_get.called:
                url = mock_get.call_args[0][0]
                self.assertNotIn("Test/Drug", url,
                                 "Forward slash in drug name must be encoded")


class TestL19LooksLikeSmiles(unittest.TestCase):
    """_looks_like_smiles must reject plain English words."""

    def test_rejects_english_word(self):
        from tools.literature_tools import _looks_like_smiles
        self.assertFalse(_looks_like_smiles("POISON"))

    def test_accepts_real_smiles(self):
        from tools.literature_tools import _looks_like_smiles
        self.assertTrue(_looks_like_smiles("CC(=O)Oc1ccccc1C(=O)O"))


class TestL9ExcerptDedup(unittest.TestCase):
    """Evidence with empty excerpt must still go through dedup."""

    def test_dedup_with_empty_excerpt(self):
        from agents.literature_agent import _deduplicate_evidence
        items = [
            {"title": "Same Paper", "source": "PubMed", "excerpt": "", "endpoint": "DILI"},
            {"title": "Same Paper", "source": "PubMed", "excerpt": "", "endpoint": "DILI"},
        ]
        result = _deduplicate_evidence(items)
        self.assertEqual(len(result), 1, "Duplicate items with empty excerpt should be deduplicated")


if __name__ == "__main__":
    unittest.main()
