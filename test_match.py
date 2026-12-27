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


    def test_full_address_recovers_building_beyond_the_common_key_cap(self):
        for n, expected in [(12, 12), (40, 12), (41, 0), (60, 0)]:
            self.assertEqual(m.street_test(n), [n, expected, n])
        # One address listing by itself is a retrieval event, not a decision.
        site = m.Record("", "架空山野市仮町１丁目４番３号", "")
        q = m.Record("", "架空山野市仮町1-4-3", "")
        index = m.Index([site] * 41)
        self.assertFalse(index.shortlist(m.normalize(q)))
        self.assertEqual(m.blocks(m.normalize(site)), m.blocks(q))

    def test_batch_gate_uses_strict_cutoff_and_no_labels(self):
        empty = m.Record("", "　", "")
        named = m.Record("会社", "架空山野市仮町1-4-3", "")
        def batch(n):
            queries = [empty] * n + [named] * (5 - n)
            return m.Data((named,), tuple(m.Case(q, None, "x") for q in queries))
        self.assertFalse(m.use_conservative(batch(2)))
        self.assertTrue(m.use_conservative(batch(3)))
        with self.assertRaises(ValueError):
            m.use_conservative(m.Data((), ()))
        data = batch(3)
        rows = [m.Ranking((0,), .99, .8)] * 4 + [m.Ranking((), 0., 0.)]
        acts = list(m.route(data, rows, self.policy, conservative=True))
        self.assertEqual(acts, ["review"] * 3 + ["link", "review"])
        self.assertEqual(list(m.route_batch(data, rows, self.policy)), acts)
        self.assertEqual(list(m.route_batch(batch(2), rows, self.policy)), ["link"] * 4 + ["reject"])
        changed = m.Data(data.master, tuple(replace(c, gold=0) for c in data.cases))
        self.assertEqual(acts, list(m.route(changed, rows, self.policy, conservative=True)))

    def test_guard_on_both_public_batches(self):
        for split, expected in [("test", (False, 522, 463)), ("stress", (True, 710, 710))]:
            data = m.synthetic(split)
            metrics = m.policy_results(data, m.rank(data, self.coef), self.policy)
            auto = metrics["switched"]
            self.assertEqual((metrics["guard_active"], metrics["guard"]["cost"], auto["cost"]),
                             expected)
            self.assertEqual(metrics["guard"]["rejected"], 0)
            self.assertEqual(auto["auto"] + auto["review"] + auto["rejected"], 800)

    def test_repeat_families_disjoint_and_seeds_reproducible(self):
        old = set().union(*m.families().values())
        for group in ("test", "stress"):
            first = m.synthetic(group, repeat_seed=2000)
            self.assertEqual(first, m.synthetic(group, repeat_seed=2000))
            self.assertNotEqual(first, m.synthetic(group, repeat_seed=3100))
            new = {x.family for x in first.cases}
            self.assertEqual(len(new), 140)
            self.assertTrue(old.isdisjoint(new))
            old |= new
        with self.assertRaises(ValueError):
            m.synthetic("train", repeat_seed=20)

    def test_audit_without_replacement_before_joining_labels(self):
        data = m.synthetic("stress")
        rows = m.rank(data, self.coef)
        blind = m.Data(data.master, tuple(replace(c, gold=None) for c in data.cases))
        for strategy in ("score", "address", "uniform"):
            groups = m.audit_groups(data, rows, self.policy, strategy)
            self.assertEqual(groups, m.audit_groups(blind, rows, self.policy, strategy))
            self.assertEqual(sum(map(len, groups)), 117)
            sample = m.audit_pairs("stress", 20, strategy)
            self.assertEqual(len({p["pair_id"] for p in sample}), 20)
            self.assertEqual(sample[:5], m.audit_pairs("stress", 5, strategy))
            self.assertTrue(all(m.decide(rows[int(x["pair_id"].split("-")[1])],
                                         self.policy) == "link" for x in sample))
            if strategy == "address":
                self.assertTrue(all(not x["query"]["address"] for x in sample))
            if strategy == "score":
                self.assertEqual([x["score"] for x in sample], sorted(x["score"] for x in sample))
        with self.assertRaises(ValueError):
            m.audit_groups(data, rows, self.policy, "truth")

    def test_exposure_is_a_tie_aware_expectation(self):
        data = m.synthetic("stress")
        rows = m.rank(data, self.coef)
        stats = m.audit_exposure(data, rows, self.policy)
        self.assertEqual((stats["approved"], stats["wrong"], stats["missing"],
                          stats["in_missing"]), (117, 7, 27, 7))
        self.assertAlmostEqual(stats["uniform"], 20 * 7 / 117)
        self.assertAlmostEqual(stats["address"], 20 * 7 / 27)
        self.assertAlmostEqual(stats["score"], 4.4074074)
        with self.assertRaises(ValueError):
            m.audit_exposure(data, rows, self.policy, budget=118)

if __name__ == "__main__":
    unittest.main()
