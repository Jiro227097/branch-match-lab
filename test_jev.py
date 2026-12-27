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


if __name__ == "__main__":
    unittest.main()
