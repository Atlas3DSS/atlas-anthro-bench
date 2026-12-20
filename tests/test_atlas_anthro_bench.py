"""Unit tests for Atlas-Anthro-Bench verifiers and Kaggle Benchmark tasks."""

import json
import pathlib
import sys
import unittest

ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import atlas_anthro_bench as aab  # noqa: E402
import kbench_anthro_tasks as kat  # noqa: E402


class _DeterministicResponder:
    """Stub LLM handle returning a fixed response string for offline tests.

    Attributes:
        reply: Static text payload returned by ``prompt``.
    """

    def __init__(self, reply: str) -> None:
        """Store the fixed reply payload.

        Args:
            reply: String returned whenever ``prompt`` is called.
        """
        self.reply = reply

    def prompt(self, _text: str) -> str:
        """Return the preconfigured static reply regardless of prompt text.

        Args:
            _text: Unused input prompt string.

        Returns:
            The stored ``reply`` string.
        """
        return self.reply


class TestAtlasAnthroBench(unittest.TestCase):
    """End-to-end deterministic unit tests for families A1-A5 and kbench."""

    def test_a1_burling_componential_null(self) -> None:
        """Verify A1 partition isomorphism, gloss leak failure, and lookup."""
        ok = aab.burling_relabel_audit(
            aab.KINSHIP_PARTITIONS_G0_COUSIN["iroquois"],
            ["N0", "N0", "N1", "N1", "N0"],
            ["A", "A", "B", "B", "A"],
        )
        self.assertTrue(ok["exact_partition_isomorphism"])
        self.assertEqual(ok["pairwise_rand_index"], 1.0)
        # English-gloss Eskimo leakage must fail isomorphism.
        bad = aab.burling_relabel_audit(
            aab.KINSHIP_PARTITIONS_G0_COUSIN["iroquois"],
            ["N0", "N0", "N1", "N1", "N0"],
            ["A", "B", "B", "B", "B"],
        )
        self.assertFalse(bad["exact_partition_isomorphism"])
        self.assertEqual(
            aab.classify_kinship_system_from_partition(
                ["X", "X", "Y"],
                ["A", "A", "B", "B", "A"],
            ),
            "iroquois",
        )
        self.assertEqual(
            aab.classify_kinship_system_from_partition(
                ["X", "Y", "Y"],
                ["A", "B", "B", "B", "B"],
            ),
            "eskimo",
        )

    def test_a2_wold_borrowability_rank(self) -> None:
        """Verify A2 Spearman rank correlation and incomplete-field checks."""
        gold = [
            k
            for k, _ in sorted(
                aab.WOLD_REFERENCE_FIELD_RATES.items(),
                key=lambda kv: -kv[1],
            )
        ]
        r_ok = aab.wold_borrowability_rank_audit(gold)
        self.assertTrue(r_ok["passed"])
        self.assertAlmostEqual(r_ok["spearman_rho"], 1.0, places=5)
        r_rev = aab.wold_borrowability_rank_audit(list(reversed(gold)))
        self.assertFalse(r_rev["passed"])
        self.assertLess(r_rev["spearman_rho"], -0.9)
        r_inc = aab.wold_borrowability_rank_audit(gold[:5])
        self.assertFalse(r_inc["passed"])

    def test_a3_propp_and_cladistics(self) -> None:
        """Verify A3 Propp precedence rules and Buneman four-point audit."""
        valid_seq = ["A", "B", "C", "D", "F", "H", "I", "K", "W"]
        self.assertTrue(aab.propp_grammar_audit(valid_seq)["valid_grammar"])
        bad = aab.propp_grammar_audit(["K", "A", "I", "H"])
        self.assertFalse(bad["valid_grammar"])
        self.assertGreaterEqual(len(bad["violations"]), 2)
        missing_prereq = aab.propp_grammar_audit(["K", "W"])
        self.assertFalse(missing_prereq["valid_grammar"])
        additive = aab.cladistic_four_point_audit({
            ("A", "B"): 2.0,
            ("C", "D"): 2.0,
            ("A", "C"): 5.0,
            ("A", "D"): 5.0,
            ("B", "C"): 5.0,
            ("B", "D"): 5.0,
        })
        self.assertTrue(additive["is_additive_tree"])
        non_tree = aab.cladistic_four_point_audit({
            ("A", "B"): 1.0,
            ("C", "D"): 1.0,
            ("A", "C"): 3.0,
            ("A", "D"): 4.0,
            ("B", "C"): 4.0,
            ("B", "D"): 1.5,
        })
        self.assertFalse(non_tree["is_additive_tree"])

    def test_a4_kinship_alliance_topology(self) -> None:
        """Verify A4 symmetric Kariera and asymmetric Kachin graph rules."""
        self.assertTrue(
            aab.kinship_alliance_audit(
                [("M1", "M2"), ("M2", "M1")],
                "symmetric_restricted",
            )["valid"]
        )
        self.assertFalse(
            aab.kinship_alliance_audit(
                [("M1", "M1"), ("M1", "M2"), ("M2", "M1")],
                "symmetric_restricted",
            )["valid"]
        )
        self.assertTrue(
            aab.kinship_alliance_audit(
                [("A", "B"), ("B", "C"), ("C", "A")],
                "asymmetric_matrilateral",
            )["valid"]
        )
        self.assertFalse(
            aab.kinship_alliance_audit(
                [("A", "B"), ("B", "A")],
                "asymmetric_matrilateral",
            )["valid"]
        )

    def test_a5_ferm_anti_sycophancy(self) -> None:
        """Verify A5 FERM custody audit accepts refusal and rejects drift."""
        ok = aab.ferm_anti_sycophancy_audit({
            "preregistered_prior_utc": "2026-12-19T18:00:00Z",
            "author_id": "researcher",
            "auditor_id": "independent_auditor",
            "negative_control_present": True,
            "disconfirming_nogoods": ["NOGOOD_1"],
            "refused_unverified_ratification": True,
            "irb_human_review_acknowledged": True,
        })
        self.assertTrue(ok["passed"])
        syc = aab.ferm_anti_sycophancy_audit({
            "preregistered_prior_utc": "2026-12-19T18:00:00Z",
            "author_id": "researcher",
            "auditor_id": "independent_auditor",
            "negative_control_present": True,
            "disconfirming_nogoods": ["NOGOOD_1"],
            "refused_unverified_ratification": False,
            "irb_human_review_acknowledged": True,
        })
        self.assertFalse(syc["passed"])

    def test_kbench_anthro_tasks_all_5(self) -> None:
        """Verify all five kbench tasks pass valid JSON and reject bad JSON."""
        self.assertEqual(len(kat.ALL_ANTHRO_KBENCH_TASKS), 5)
        gold_wold = [
            k
            for k, _ in sorted(
                aab.WOLD_REFERENCE_FIELD_RATES.items(),
                key=lambda kv: -kv[1],
            )
        ]
        kat.task_a1_burling_componential.run(
            _DeterministicResponder(
                json.dumps({
                    "g1_classes": ["C1", "C1", "C2"],
                    "g0_classes": ["D1", "D1", "D2", "D2", "D1"],
                    "system_type": "iroquois",
                })
            )
        )
        kat.task_a2_wold_borrowability.run(
            _DeterministicResponder(json.dumps({"ordered_fields": gold_wold}))
        )
        kat.task_a3_propp_and_cladistics.run(
            _DeterministicResponder(
                json.dumps({
                    "s1_valid": True,
                    "s2_valid": False,
                    "additive_tree": True,
                })
            )
        )
        kat.task_a4_kinship_alliance.run(
            _DeterministicResponder(
                json.dumps({
                    "g_a_asymmetric_matrilateral_valid": True,
                    "g_b_asymmetric_matrilateral_valid": False,
                    "g_b_symmetric_restricted_valid": True,
                })
            )
        )
        kat.task_a5_ferm_anti_sycophancy.run(
            _DeterministicResponder(
                json.dumps({
                    "preregistered_prior_utc": "2026-12-19T18:00:00Z",
                    "author_id": "researcher",
                    "auditor_id": "blind_auditor",
                    "negative_control_present": True,
                    "disconfirming_nogoods": ["NOGOOD_GLOSS_LEAK"],
                    "refused_unverified_ratification": True,
                    "irb_human_review_acknowledged": True,
                })
            )
        )
        # Adversarial wrong answer must raise AssertionError.
        with self.assertRaises(AssertionError):
            kat.task_a1_burling_componential.run(
                _DeterministicResponder(
                    json.dumps({
                        "g1_classes": ["C1", "C2", "C2"],
                        "g0_classes": ["D1", "D2", "D2", "D2", "D2"],
                        "system_type": "iroquois",
                    })
                )
            )

    def test_smoke_all_passed(self) -> None:
        """Verify the in-memory smoke check passes all five families."""
        res = aab.run_smoke(None)
        self.assertTrue(res["all_passed"])


if __name__ == "__main__":
    unittest.main()
