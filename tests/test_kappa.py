"""Run from the project root with python -m unittest discover -s tests."""

import math
import unittest
from itertools import product

import pandas as pd

from src import calculate_cohens_kappa_by_source_year as kappa


YES, NO = "Relevant", "Not Relevant"


class MajorityTests(unittest.TestCase):
    def test_all_vote_patterns_ignore_human_decision(self):
        rows = []
        expected = []
        for labels in product([YES, NO], repeat=3):
            for human in (YES, NO, ""):
                rows.append(["Same title", *labels, human])
                expected.append(YES if labels.count(YES) > 1 else NO)
        raw = pd.DataFrame(rows, columns=["Title", *kappa.MODEL_COLUMNS, kappa.HUMAN])
        decisions = kappa.prepare_decisions(raw)
        self.assertEqual(decisions["mj_vote"].tolist(), expected)
        self.assertNotIn("mj_vote", raw)
        self.assertEqual(decisions["Human_judge"].fillna("").tolist(), raw["Human_judge"].tolist())

    def test_parse_decision_only(self):
        parse = kappa.normalize_relevance
        self.assertEqual(parse("Relevance: Relevant  \r\nReason: not relevant to X"), YES)
        self.assertEqual(parse("Reason: relevant keyword\nRelevance: Not Relevant."), NO)
        for value in ("", None, "irrelevant", "Reason: relevant", "<think>\nRelevance: Relevant",
                      "Relevance: Relevant\nRelevance: Not Relevant"):
            self.assertIsNone(parse(value))
            self.assertIsNone(kappa.majority_vote([YES, YES, parse(value)]))

    def test_incomplete_votes_do_not_remove_other_pairs(self):
        raw = pd.DataFrame([
            ["One", YES, YES, "", NO],
            ["Two", NO, YES, YES, YES],
            ["Three", NO, NO, YES, NO],
        ], columns=["Title", *kappa.MODEL_COLUMNS, kappa.HUMAN])
        df = kappa.prepare_decisions(raw)
        self.assertTrue(pd.isna(df.loc[0, "mj_vote"]))
        self.assertEqual(kappa.calculate_cohens_kappa(df["mj_vote"], df["Human_judge"]), (1, 1, 2))
        self.assertEqual(kappa.calculate_cohens_kappa(df[kappa.MODEL_COLUMNS[0]], df["Human_judge"])[2], 3)
        self.assertEqual(len(kappa.calculate_overall_kappa(df, kappa.DECISIONS)), 10)

    def test_undefined_kappa_and_missing_votes(self):
        score, agreement, n = kappa.calculate_cohens_kappa([NO, NO], [NO, NO])
        self.assertTrue(math.isnan(score))
        self.assertEqual((agreement, n), (1, 2))
        raw = pd.DataFrame([["One", YES, NO, "", YES, "AS", "2024"]],
                           columns=["Title", *kappa.MODEL_COLUMNS, kappa.HUMAN, "Source", "Year"])
        report = kappa.build_report(kappa.prepare_decisions(raw))
        self.assertIn("mj_vote vs Human: Kappa=N/A, Agreement=N/A, n=0", report)
        self.assertIn("Post-2023 Dataset (Year > 2023) (n=1)", report)
        self.assertRegex(report, r"phi-4-15b vs Human\s+N/A \(1\)\s+N/A \(1\)\s+N/A \(0\)")
