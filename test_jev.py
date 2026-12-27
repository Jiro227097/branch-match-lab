"""Offline contract and failure tests. No network, real keys or Jev scores required."""
import io
import json
import os
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import jev


def response(p):
    return json.dumps({"model": "test-only", "answers": {"same_branch": {"type": "noul", "noul": p}},
                       "usage": {"input_tokens": 42, "output_tokens": 1}})


class AdapterTests(unittest.TestCase):
    def test_only_whitelisted_fields_reach_provider(self):
        pair = jev.review_pairs(limit=1)[0]
        pair["query"]["hidden"] = "exclude me"
        body = jev.request_body(pair, "test-only")
        self.assertEqual(set(body), {"model", "state", "questions"})
        self.assertEqual(set(body["state"]), {"query", "candidate"})
        for fields in body["state"].values():
            self.assertEqual(set(fields), {"name", "address", "phone"})
        self.assertNotIn(pair["pair_id"], json.dumps(body))

    def test_response_contract(self):
        self.assertEqual(jev.decode(response(.85))[:2], ("test-only", .85))
        for bad in (True, None, "0.85", float("nan"), float("inf"), -1, 1.01):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                jev.decode(response(bad))
        for bad in [response(.7).replace('"noul": 0.7', '"noul": 0.2, "noul": 0.7'),
                    response(.7).replace("same_branch", "other"),
                    response(.7).replace("input_tokens", "other")]:
            with self.assertRaises(ValueError):
                jev.decode(bad)

    def test_default_never_sends(self):
        text = io.StringIO()
        with patch("sys.argv", ["jev.py"]), patch.object(jev, "send") as send, redirect_stdout(text):
            jev.main()
            send.assert_not_called()
        self.assertIn("0 sent", text.getvalue())

    def test_missing_key_or_limit_stops_before_network(self):
        with patch.dict(os.environ, {"TYPESAFE_API_KEY": ""}), patch.object(jev, "send") as send:
            for args in ([], ["--limit", "1"], ["--limit", "51"]):
                with patch("sys.argv", ["jev.py", "--live", *args]), redirect_stderr(io.StringIO()):
                    with self.assertRaises(SystemExit):
                        jev.main()
            send.assert_not_called()

    def test_model_change_keeps_partial_log_but_no_summary(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "fake.jsonl"
            argv = ["jev.py", "--live", "--limit", "2", "--out", str(path)]
            with patch("sys.argv", argv), patch.dict(os.environ, {"TYPESAFE_API_KEY": "fixture-only"}), \
                    patch.object(jev, "send", side_effect=[("a", .1, {}), ("b", .9, {})]):
                with self.assertRaisesRegex(ValueError, "Model changed"):
                    jev.main()
                with self.assertRaises(FileExistsError):
                    jev.main()
            raw = path.read_text()
            self.assertNotIn("fixture-only", raw)
            self.assertEqual([json.loads(line)["type"] for line in raw.splitlines()],
                             ["start", "pair", "pair"])

    def test_fixed_boundary_and_denominator(self):
        rows = [{"p": p, "truth": y} for p, y in [(.95, False), (.05, True), (.5, True)]]
        m = jev.score(rows, "p")
        self.assertEqual((m["pairs"], m["false_positive_at_095"], m["false_negative_at_005"],
                          m["uncertain"]), (3, 1, 1, 1))
        self.assertAlmostEqual(m["brier"], (2 * .95**2 + .25) / 3)


    def test_audit_dry_run_is_offline_and_labels_stay_local(self):
        argv = ["jev.py", "--queue", "address", "--split", "stress", "--limit", "20"]
        text = io.StringIO()
        with patch("sys.argv", argv), patch.object(jev, "send") as send, redirect_stdout(text):
            jev.main()
            send.assert_not_called()
        header, body = text.getvalue().splitlines()
        self.assertIn("20 proposed requests | 0 sent | no Jev metrics", header)
        for record in json.loads(body)["state"].values():
            self.assertEqual(set(record), {"name", "address", "phone"})

    def test_audit_compares_the_same_pairs_with_strict_cutoffs(self):
        rows = [
            dict(pair_id="x", model="fixture", truth=False, jev=.49, local=.95,
                 addresses_match=False, usage=dict(input_tokens=20, output_tokens=2), elapsed_s=.1),
            dict(pair_id="y", model="fixture", truth=True, jev=.5, local=.94,
                 addresses_match=True, usage=dict(input_tokens=50, output_tokens=3), elapsed_s=.7),
        ]
        s = jev.summarize(rows, "uniform", (2., 4.))
        self.assertEqual(s["jev"]["pairs"], s["local"]["pairs"])
        self.assertEqual(s["same_pairs"]["jev_below_050"], dict(
            flagged=1, wrong_links_flagged=1, correct_links_flagged=0, wrong_links_left=0))
        self.assertEqual(s["same_pairs"]["no_address_agreement"], s["same_pairs"]["jev_below_050"])
        self.assertEqual(s["same_pairs"]["local_below_095"], dict(
            flagged=1, wrong_links_flagged=0, correct_links_flagged=1, wrong_links_left=1))
        self.assertAlmostEqual(s["estimated_usd"], 160 / 1_000_000)
        self.assertAlmostEqual(s["mean_s"], .4)
        self.assertEqual(s["p95_s"], .7)
        self.assertEqual(s, jev.summarize(rows[::-1], "uniform", (2., 4.)))
        review = jev.summarize(rows, "review", (None, None))
        self.assertNotIn("same_pairs", review)
        self.assertIsNone(review["estimated_usd"])
        for bad in ([], rows[:1] * 2, [rows[0], dict(rows[1], elapsed_s=float("nan"))]):
            with self.assertRaises(ValueError):
                jev.summarize(bad, "score", (None, None))

    def test_partial_or_nonfinite_pricing_never_starts(self):
        with patch.object(jev, "send") as send, redirect_stderr(io.StringIO()):
            for rates in (["2"], ["0", "--output-per-million", "nan"],
                          ["-1", "--output-per-million", "0"]):
                argv = ["jev.py", "--live", "--limit", "2", "--input-per-million", *rates]
                with patch("sys.argv", argv), self.assertRaises(SystemExit):
                    jev.main()
            send.assert_not_called()

    def test_complete_audit_log_with_stubbed_calls(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "audit.jsonl"
            argv = ["jev.py", "--live", "--limit", "2", "--out", str(path),
                    "--queue", "score", "--seed", "22", "--split", "stress"]
            answers = [jev.decode(response(p)) for p in (.2, .9)]
            with patch("sys.argv", argv), patch.dict(os.environ, {"TYPESAFE_API_KEY": "fixture-only"}), \
                    patch.object(jev, "send", side_effect=answers) as send, redirect_stdout(io.StringIO()):
                jev.main()
            self.assertEqual(send.call_count, 2)
            raw = path.read_text()
            self.assertNotIn("fixture-only", raw)
            start, first, second, summary = map(json.loads, raw.splitlines())
            self.assertEqual((start["audit_seed"], summary["queue"], summary["type"]),
                             (22, "score", "complete"))
            self.assertEqual((summary["input_tokens"], summary["output_tokens"]), (84, 2))
            self.assertNotEqual(first["pair_id"], second["pair_id"])
            self.assertEqual(summary["same_pairs"]["jev_below_050"]["flagged"], 1)


if __name__ == "__main__":
    unittest.main()
