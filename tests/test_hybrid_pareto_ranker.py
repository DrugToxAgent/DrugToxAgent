from __future__ import annotations

import pathlib
import math
import sys
import unittest

PROJECT_ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from utils.hybrid_pareto_ranker import (  # noqa: E402
    HybridParetoConfig,
    build_pairwise_similarity_map,
    complete_pareto_layers,
    rank_candidates,
    weighted_geometric_utility,
)


class HybridParetoRankerTests(unittest.TestCase):
    def _candidate(
        self,
        candidate_id: str,
        *,
        canonical_smiles: str,
        scaffold_retention: float = 0.9,
        parent_similarity: float = 0.7,
        qed: float = 0.8,
        sa_score: float = 3.0,
    ) -> dict[str, object]:
        return {
            "optimization_run_id": "run-1",
            "evaluation_contract_hash": "eval-hash-1",
            "candidate_id": candidate_id,
            "canonical_smiles": canonical_smiles,
            "candidate_smiles": canonical_smiles,
            "scaffold_retention": scaffold_retention,
            "parent_similarity": parent_similarity,
            "qed": qed,
            "sa_score": sa_score,
        }

    def _comparison(
        self,
        candidate_id: str,
        *,
        dili_robust: float,
        dili_delta: float | None = None,
        ames_robust: float = 0.3,
        ames_delta: float | None = None,
        coverage: float = 1.0,
        disagreement: float = 0.1,
    ) -> dict[str, object]:
        return {
            "optimization_run_id": "run-1",
            "candidate_id": candidate_id,
            "evaluation_contract_hash": "eval-hash-1",
            "status": "completed",
            "comparison_failures": [],
            "mandatory_coverage": coverage,
            "aggregate_disagreement": disagreement,
            "endpoint_comparisons": {
                "DILI": {
                    "delta": dili_delta if dili_delta is not None else dili_robust,
                    "robust_delta": dili_robust,
                    "aggregate_disagreement": disagreement,
                },
                "Ames": {
                    "delta": ames_delta if ames_delta is not None else ames_robust,
                    "robust_delta": ames_robust,
                    "aggregate_disagreement": disagreement,
                },
            },
        }

    def test_complete_pareto_layers_assigns_multiple_fronts(self):
        rows = [
            {"candidate_id": "a", "desirabilities": {"toxicity::DILI": 1.0, "efficacy_proxy": 0.2}},
            {"candidate_id": "b", "desirabilities": {"toxicity::DILI": 0.2, "efficacy_proxy": 1.0}},
            {"candidate_id": "c", "desirabilities": {"toxicity::DILI": 0.1, "efficacy_proxy": 0.1}},
        ]

        fronts = complete_pareto_layers(rows, ["toxicity::DILI", "efficacy_proxy"])

        self.assertEqual([item["candidate_id"] for item in fronts[0]], ["a", "b"])
        self.assertEqual([item["candidate_id"] for item in fronts[1]], ["c"])

    def test_weighted_geometric_utility_has_no_hidden_smoothing(self):
        utility = weighted_geometric_utility(
            {"toxicity::DILI": 0.0, "efficacy_proxy": 0.9},
            {"toxicity::DILI": 0.5, "efficacy_proxy": 0.5},
        )
        self.assertEqual(utility, 0.0)

    def test_rank_candidates_marks_constraint_failures_unranked(self):
        ranked = rank_candidates(
            [
                self._candidate("eligible", canonical_smiles="CCN"),
                self._candidate("bad-sa", canonical_smiles="CCC", sa_score=7.5),
            ],
            [
                self._comparison("eligible", dili_robust=0.4),
                self._comparison("bad-sa", dili_robust=0.4),
            ],
            target_endpoints=["DILI", "Ames"],
        )

        by_id = {item["candidate_id"]: item for item in ranked}
        self.assertEqual(by_id["eligible"]["decision_status"], "eligible")
        self.assertEqual(by_id["eligible"]["final_rank"], 1)
        self.assertEqual(by_id["bad-sa"]["decision_status"], "ineligible")
        self.assertIsNone(by_id["bad-sa"]["final_rank"])
        self.assertIn("sa_above_maximum", by_id["bad-sa"]["constraint_violations"])

    def test_rank_candidates_uses_robust_delta_for_target_gate(self):
        ranked = rank_candidates(
            [self._candidate("robust-blocked", canonical_smiles="CCN")],
            [
                self._comparison(
                    "robust-blocked",
                    dili_robust=-0.05,
                    dili_delta=0.30,
                    ames_robust=0.25,
                    ames_delta=0.25,
                )
            ],
            target_endpoints=["DILI", "Ames"],
        )

        row = ranked[0]
        self.assertEqual(row["decision_status"], "ineligible")
        self.assertIn("target_endpoint_not_improved::DILI", row["constraint_violations"])
        self.assertIsNone(row["final_rank"])

    def test_target_worsening_tolerance_cannot_relax_positive_improvement_gate(self):
        with self.assertRaises(TypeError):
            HybridParetoConfig(
                target_worsening_tolerances={"DILI": 0.1},
            )

    def test_non_target_critical_endpoint_cannot_worsen(self):
        comparison = self._comparison("critical-worse", dili_robust=0.4)
        comparison["endpoint_comparisons"]["hERG"] = {
            "delta": -0.1,
            "robust_delta": -0.1,
            "aggregate_disagreement": 0.0,
        }
        ranked = rank_candidates(
            [self._candidate("critical-worse", canonical_smiles="CCN")],
            [comparison],
            target_endpoints=["DILI", "Ames"],
            config=HybridParetoConfig(
                critical_endpoints=frozenset({"hERG"}),
                critical_worsening_tolerances={"hERG": 0.0},
            ),
        )

        self.assertEqual(ranked[0]["decision_status"], "ineligible")
        self.assertIn(
            "critical_endpoint_worsened::hERG",
            ranked[0]["constraint_violations"],
        )

    def test_rank_candidates_orders_within_front_deterministically(self):
        config = HybridParetoConfig(utility_tie_tolerance=0.05)
        ranked = rank_candidates(
            [
                self._candidate("cand-b", canonical_smiles="CCN", scaffold_retention=0.8, parent_similarity=0.8, qed=0.9, sa_score=3.0),
                self._candidate("cand-a", canonical_smiles="CCCl", scaffold_retention=0.8, parent_similarity=0.8, qed=0.9, sa_score=3.0),
            ],
            [
                self._comparison("cand-b", dili_robust=0.4, ames_robust=0.4, coverage=1.0, disagreement=0.2),
                self._comparison("cand-a", dili_robust=0.4, ames_robust=0.4, coverage=1.0, disagreement=0.2),
            ],
            target_endpoints=["DILI", "Ames"],
            config=config,
        )

        ordered = sorted(
            [item for item in ranked if item["final_rank"] is not None],
            key=lambda item: item["final_rank"],
        )
        self.assertEqual([item["candidate_id"] for item in ordered], ["cand-a", "cand-b"])

    def test_portfolio_selection_does_not_rewrite_full_rank(self):
        config = HybridParetoConfig(
            recommendation_k=2,
            portfolio_similarity_ceiling=0.5,
        )
        ranked = rank_candidates(
            [
                self._candidate("rank-1", canonical_smiles="CCN"),
                self._candidate("rank-2", canonical_smiles="CCN"),
                self._candidate("rank-3", canonical_smiles="CCCl"),
            ],
            [
                self._comparison("rank-1", dili_robust=0.60, ames_robust=0.60, disagreement=0.05),
                self._comparison("rank-2", dili_robust=0.55, ames_robust=0.55, disagreement=0.05),
                self._comparison("rank-3", dili_robust=0.50, ames_robust=0.50, disagreement=0.05),
            ],
            target_endpoints=["DILI", "Ames"],
            config=config,
        )

        by_id = {item["candidate_id"]: item for item in ranked}
        self.assertEqual(by_id["rank-1"]["final_rank"], 1)
        self.assertEqual(by_id["rank-2"]["final_rank"], 2)
        self.assertEqual(by_id["rank-3"]["final_rank"], 3)
        self.assertEqual(by_id["rank-1"]["portfolio_position"], 1)
        self.assertIsNone(by_id["rank-2"]["portfolio_position"])
        self.assertEqual(by_id["rank-3"]["portfolio_position"], 2)

    def test_pairwise_similarity_uses_ecfp4_for_nonidentical_molecules(self):
        similarity = build_pairwise_similarity_map(
            [
                {"candidate_id": "a", "canonical_smiles": "CCN"},
                {"candidate_id": "b", "canonical_smiles": "CCCN"},
            ]
        )[("a", "b")]

        self.assertAlmostEqual(similarity, 5.0 / 9.0, places=6)
        self.assertGreater(similarity, 0.0)
        self.assertLess(similarity, 1.0)

    def test_portfolio_similarity_ceiling_and_score_are_deterministic(self):
        config = HybridParetoConfig(
            recommendation_k=2,
            portfolio_quality_weight=0.5,
            portfolio_similarity_ceiling=0.5,
        )
        ranked = rank_candidates(
            [
                self._candidate("rank-1", canonical_smiles="CCN"),
                self._candidate("near-duplicate", canonical_smiles="CCCN"),
                self._candidate("diverse", canonical_smiles="c1ccccc1"),
            ],
            [
                self._comparison("rank-1", dili_robust=0.60, ames_robust=0.60),
                self._comparison("near-duplicate", dili_robust=0.55, ames_robust=0.55),
                self._comparison("diverse", dili_robust=0.50, ames_robust=0.50),
            ],
            target_endpoints=["DILI", "Ames"],
            config=config,
        )

        by_id = {item["candidate_id"]: item for item in ranked}
        self.assertEqual(by_id["rank-1"]["portfolio_position"], 1)
        self.assertIsNone(by_id["near-duplicate"]["portfolio_position"])
        self.assertEqual(by_id["diverse"]["portfolio_position"], 2)
        self.assertIsNotNone(by_id["diverse"]["portfolio_score"])
        self.assertEqual(
            [item["candidate_id"] for item in sorted(ranked, key=lambda item: item["final_rank"] or 99)],
            ["rank-1", "near-duplicate", "diverse"],
        )

    def test_preselection_diagnostics_propagate_as_hard_constraints(self):
        candidate = self._candidate("diagnostic", canonical_smiles="CCN")
        candidate["preselection_errors"] = [
            "protected_replaceable_overlap",
            "chemistry_features_unavailable",
        ]
        ranked = rank_candidates(
            [candidate],
            [self._comparison("diagnostic", dili_robust=0.4)],
            target_endpoints=["DILI", "Ames"],
        )

        row = ranked[0]
        self.assertEqual(row["decision_status"], "ineligible")
        self.assertIn("protected_replaceable_overlap", row["constraint_violations"])
        self.assertIn("chemistry_features_unavailable", row["constraint_violations"])

    def test_ranking_row_preserves_hashes_objectives_and_uncertainty(self):
        candidate = self._candidate("audited", canonical_smiles="CCN")
        candidate.update({"policy_hash": "policy-1", "config_hash": "config-1"})
        ranked = rank_candidates(
            [candidate],
            [self._comparison("audited", dili_robust=0.4, dili_delta=0.5, disagreement=0.2)],
            target_endpoints=["DILI", "Ames"],
        )

        row = ranked[0]
        self.assertEqual(row["policy_hash"], "policy-1")
        self.assertEqual(row["config_hash"], "config-1")
        self.assertEqual(row["evaluation_contract_hash"], "eval-hash-1")
        self.assertEqual(row["raw_objectives"]["toxicity::DILI"], 0.5)
        self.assertEqual(row["robust_objectives"]["toxicity::DILI"], 0.4)
        self.assertEqual(row["objective_uncertainty"]["toxicity::DILI"], 0.2)

    def test_incomplete_or_wrong_contract_comparison_is_never_ranked(self):
        candidate = self._candidate("bad-comparison", canonical_smiles="CCN")
        comparison = self._comparison("bad-comparison", dili_robust=0.4)
        comparison.update(
            {
                "status": "incomplete",
                "evaluation_contract_hash": "wrong-contract",
                "comparison_failures": ["evaluation_contract_mismatch::candidate"],
            }
        )

        row = rank_candidates(
            [candidate],
            [comparison],
            target_endpoints=["DILI", "Ames"],
        )[0]

        self.assertEqual(row["decision_status"], "ineligible")
        self.assertIsNone(row["final_rank"])
        self.assertIn("comparison_incomplete", row["constraint_violations"])
        self.assertIn("evaluation_contract_mismatch", row["constraint_violations"])
        self.assertIn("comparison_failures_present", row["constraint_violations"])

    def test_empty_target_schema_fails_closed(self):
        row = rank_candidates(
            [self._candidate("no-target", canonical_smiles="CCN")],
            [self._comparison("no-target", dili_robust=0.4)],
            target_endpoints=[],
        )[0]

        self.assertEqual(row["decision_status"], "ineligible")
        self.assertIn("no_optimization_target", row["constraint_violations"])
        self.assertFalse(any(key.startswith("toxicity::") for key in row["raw_objectives"]))

    def test_disabled_solubility_is_identical_to_legacy_ranking(self):
        candidates = [
            self._candidate("a", canonical_smiles="CCN"),
            self._candidate("b", canonical_smiles="CCC"),
        ]
        comparisons = [
            self._comparison("a", dili_robust=0.4),
            self._comparison("b", dili_robust=0.3),
        ]

        legacy = rank_candidates(candidates, comparisons, target_endpoints=["DILI", "Ames"])
        explicit_disabled = rank_candidates(
            candidates,
            comparisons,
            target_endpoints=["DILI", "Ames"],
            config=HybridParetoConfig(solubility_enabled=False),
        )

        self.assertEqual(legacy, explicit_disabled)

    def test_solubility_never_changes_primary_pareto_layers(self):
        dominant = self._candidate(
            "dominant",
            canonical_smiles="CCN",
            scaffold_retention=0.9,
            parent_similarity=0.9,
            qed=0.9,
            sa_score=2.5,
        )
        dominated = self._candidate(
            "dominated",
            canonical_smiles="CCC",
            scaffold_retention=0.8,
            parent_similarity=0.8,
            qed=0.7,
            sa_score=3.5,
        )
        dominant["solubility"] = {
            "parent_logS": -2.0,
            "candidate_logS": -8.0,
            "delta_logS": -6.0,
            "provider": "admetsar2",
        }
        dominated["solubility"] = {
            "parent_logS": -2.0,
            "candidate_logS": 1.0,
            "delta_logS": 3.0,
            "provider": "admetsar2",
        }
        comparisons = [
            self._comparison("dominant", dili_robust=0.6, ames_robust=0.6),
            self._comparison("dominated", dili_robust=0.3, ames_robust=0.3),
        ]

        disabled = rank_candidates(
            [dominant, dominated], comparisons, target_endpoints=["DILI", "Ames"]
        )
        enabled = rank_candidates(
            [dominant, dominated],
            comparisons,
            target_endpoints=["DILI", "Ames"],
            config=HybridParetoConfig(
                solubility_enabled=True,
                group_weights={
                    "toxicity_improvement": 0.5,
                    "efficacy_proxy": 0.3,
                    "developability": 0.15,
                    "solubility": 0.05,
                },
            ),
        )

        disabled_fronts = {row["candidate_id"]: row["pareto_front"] for row in disabled}
        enabled_fronts = {row["candidate_id"]: row["pareto_front"] for row in enabled}
        self.assertEqual(disabled_fronts, enabled_fronts)
        self.assertEqual(enabled_fronts, {"dominant": 1, "dominated": 2})
        self.assertNotIn("solubility::absolute_logS", enabled[0]["pareto_objective_names"])
        self.assertIn("solubility::absolute_logS", enabled[0]["utility_objective_names"])

    def test_enabled_solubility_uses_frozen_weights_and_additive_log_audit(self):
        candidate = self._candidate("audited-sol", canonical_smiles="CCN")
        candidate["solubility"] = {
            "parent_logS": -3.0,
            "candidate_logS": -2.0,
            "delta_logS": 1.0,
            "provider": "rdkit_esol",
            "candidate_provider_record": {"formula_version": "esol_rdkit_refit_v1"},
        }

        row = rank_candidates(
            [candidate],
            [self._comparison("audited-sol", dili_robust=0.4)],
            target_endpoints=["DILI", "Ames"],
            config=HybridParetoConfig(
                solubility_enabled=True,
                group_weights={
                    "toxicity_improvement": 0.5,
                    "efficacy_proxy": 0.3,
                    "developability": 0.15,
                    "solubility": 0.05,
                },
            ),
        )[0]

        self.assertAlmostEqual(row["utility_weights"]["solubility::absolute_logS"], 0.04)
        self.assertAlmostEqual(row["utility_weights"]["solubility::delta_logS"], 0.01)
        self.assertAlmostEqual(sum(row["utility_weights"].values()), 1.0)
        for name, contribution in row["log_utility_contributions"].items():
            expected = row["utility_weights"][name] * math.log(row["desirabilities"][name])
            self.assertAlmostEqual(contribution, expected)
        self.assertAlmostEqual(
            row["weighted_geometric_utility"],
            math.exp(sum(row["log_utility_contributions"].values())),
        )
        self.assertEqual(row["solubility"]["provider"], "rdkit_esol")
        self.assertAlmostEqual(row["solubility"]["q_absolute"], 10.0 / 11.0)
        self.assertAlmostEqual(row["solubility"]["q_delta"], 10.0 / 11.0)

    def test_enabled_solubility_missing_result_blocks_final_rank(self):
        row = rank_candidates(
            [self._candidate("missing-sol", canonical_smiles="CCN")],
            [self._comparison("missing-sol", dili_robust=0.4)],
            target_endpoints=["DILI", "Ames"],
            config=HybridParetoConfig(
                solubility_enabled=True,
                group_weights={
                    "toxicity_improvement": 0.5,
                    "efficacy_proxy": 0.3,
                    "developability": 0.15,
                    "solubility": 0.05,
                },
            ),
        )[0]

        self.assertEqual(row["decision_status"], "ineligible")
        self.assertIn("solubility_result_missing", row["constraint_violations"])

    def test_ineligible_candidate_keeps_complete_ranking_audit(self):
        candidate = self._candidate(
            "audit-ineligible",
            canonical_smiles="CCN",
            scaffold_retention=0.7,
        )
        candidate["solubility"] = {
            "provider": "rdkit_esol",
            "parent_logS": -1.0,
            "candidate_logS": -0.8,
            "delta_logS": 0.2,
        }

        row = rank_candidates(
            [candidate],
            [self._comparison("audit-ineligible", dili_robust=0.4)],
            target_endpoints=["DILI", "Ames"],
            config=HybridParetoConfig(
                solubility_enabled=True,
                group_weights={
                    "toxicity_improvement": 0.50,
                    "efficacy_proxy": 0.30,
                    "developability": 0.15,
                    "solubility": 0.05,
                },
            ),
        )[0]

        self.assertEqual(row["decision_status"], "ineligible")
        self.assertEqual(
            row["chemistry_audit"],
            {
                "scaffold_retention": 0.7,
                "parent_similarity": 0.7,
                "qed": 0.8,
                "sa_score": 3.0,
            },
        )
        self.assertNotIn("solubility::absolute_logS", row["pareto_objective_names"])
        self.assertIn("solubility::absolute_logS", row["utility_objective_names"])
        self.assertAlmostEqual(row["utility_weights"]["solubility::absolute_logS"], 0.04)
        self.assertIn("solubility::delta_logS", row["log_utility_contributions"])
        self.assertIsNone(row["final_rank"])

    def test_morgan_fingerprint_generation_emits_no_deprecation_warning(self):
        import contextlib
        import io

        stderr = io.StringIO()
        with contextlib.redirect_stderr(stderr):
            build_pairwise_similarity_map(
                [
                    {"candidate_id": "a", "canonical_smiles": "CCN"},
                    {"candidate_id": "b", "canonical_smiles": "CCCN"},
                ]
            )

        self.assertNotIn("DEPRECATION WARNING", stderr.getvalue())


if __name__ == "__main__":
    unittest.main()
