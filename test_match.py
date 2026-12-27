"""End-to-end checks on synthetic records only. No API calls."""

import unittest
from dataclasses import replace
from itertools import combinations
from unittest.mock import patch

import numpy as np

import match as m


class Study(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.coef, cls.score, cls.policy = m.pipeline()
        cls.test = m.synthetic("test")
        cls.rows = m.rank(cls.test, cls.coef)

    def test_family_separation_and_gold(self):
        seen = []
        for name, n in m.COUNTS.items():
            data = m.synthetic(name)
            seen.append({c.family for c in data.cases})
            self.assertEqual(len(seen[-1]), n)
            self.assertEqual(len(data.master), 4 * n)
            self.assertEqual(len(data.cases), 5 * n)
            for c in data.cases:
                if c.gold is not None:
                    self.assertIn(c.family, data.master[c.gold].name)
            self.assertEqual(sorted(c.gold for c in data.cases if c.gold is not None),
                             list(range(4 * n)))
        for a, b in combinations(seen, 2):
            self.assertTrue(a.isdisjoint(b))

    def test_training_never_loads_holdouts(self):
        make = m.synthetic
        splits = []

        def guarded(split):
            self.assertIn(split, ("train", "validation"))
            splits.append(split)
            return make(split)

        with patch.object(m, "synthetic", guarded):
            coef, _, policy = m.pipeline.__wrapped__()
        self.assertEqual(splits, ["train", "validation"])
        np.testing.assert_allclose(coef, self.coef)
        self.assertEqual(policy, self.policy)

    def test_ranking_cannot_read_gold_or_family(self):
        blinded = m.Data(self.test.master, tuple(replace(c, gold=None, family="x")
                                               for c in self.test.cases))
        self.assertEqual(m.rank(blinded, self.coef), self.rows)

    def test_japanese_orthography(self):
        q = m.Record("㈱ 虹丘舎 北口支店", "架空川港市仮町３丁目８番２号", "０００－１２３４－５６７８")
        v = m.Record("株式会社虹丘舎北口営業所", "架空川港市仮町3-8-2", "000-1234-5678")
        self.assertEqual(m.normalize(q), m.normalize(v))
        self.assertEqual(m.normalize(m.normalize(q)), m.normalize(v))

    def test_missing_fields_are_not_agreements(self):
        empty = m.Record("", "", "")
        self.assertEqual(m.blocks(empty), set())
        self.assertEqual(sum(m.features(empty, empty)[1:]), 0.)
        data = m.Data(self.test.master, (m.Case(empty, None, "unknown"),))
        first = m.rank(data, self.coef)[0]
        self.assertEqual(m.decide(first, self.policy), "reject")
        self.assertIsNone(m.measure(data, [first], self.policy)["precision"])

    def test_ties_and_cutoffs(self):
        policy = m.Policy(.90, .40, .05)
        for score, margin, expected in [(.95, 0., "review"), (.9, .4, "link"),
                                        (.9, .39, "review"), (.05, .02, "review"),
                                        (.04, .03, "reject")]:
            self.assertEqual(m.decide(m.Ranking((0, 1), score, margin), policy), expected)

    def test_all_known_retrieval_denominator(self):
        for row in self.rows:
            self.assertLessEqual(len(row.ids), m.LIMIT)
            self.assertEqual(len(set(row.ids)), len(row.ids))
            self.assertTrue(0 <= row.margin <= row.score <= 1)
        stress = m.benchmark("stress")["score_and_margin"]
        self.assertEqual((stress["candidate_hits"], stress["known"]), (626, 640))

    def test_failure_is_visible_at_shift(self):
        for split, expected in [("test", (303, 0, 403, 12, 463)),
                                ("stress", (117, 7, 576, 56, 1031))]:
            r = m.benchmark(split)["score_and_margin"]
            self.assertEqual(tuple(r[k] for k in ("auto", "wrong", "review", "missed", "cost")),
                             expected)
            self.assertEqual(r["auto"] + r["review"] + r["rejected"], r["queries"])
            self.assertEqual(r["wrong"] * 25 + r["missed"] * 5 + r["review"], r["cost"])

    def test_review_sample_stable_and_labels_separate(self):
        sample = m.review_pairs(limit=5)
        self.assertEqual(sample, m.review_pairs(limit=10)[:5])
        for item in sample:
            i = int(item["pair_id"].split("-")[1])
            self.assertEqual(m.decide(self.rows[i], self.policy), "review")
            self.assertEqual(item["truth"], self.rows[i].ids[0] == self.test.cases[i].gold)
            for key in ("query", "candidate"):
                self.assertEqual(set(item[key]), {"name", "address", "phone"})
        with self.assertRaises(ValueError):
            m.review_pairs("train")
        with self.assertRaises(ValueError):
            m.review_pairs(limit=-1)


if __name__ == "__main__":
    unittest.main()
