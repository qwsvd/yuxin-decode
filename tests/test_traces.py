import json
import statistics
import unittest
from pathlib import Path


class Reports(unittest.TestCase):
    def test_replay(self):
        report = json.loads(Path("docs/results.json").read_text(encoding="utf8"))
        for c in report["cases"]:
            for mode, r in c["runs"].items():
                self.assertEqual(len(r["samples"]), report["repeats"])
                self.assertAlmostEqual(
                    statistics.median(x["total_ms"] for x in r["samples"]),
                    r["median_ms"],
                )
                tokens = c["ids"][:1]
                cursor = c["input_tokens"]
                for e in r["events"]:
                    k = e["accepted"]
                    self.assertEqual(e["before"], cursor)
                    self.assertTrue(0 <= k <= len(e["draft"]) <= report["width"])
                    self.assertEqual(e["draft"][:k], e["emit"][:k])
                    self.assertIn(len(e["emit"]) - k, (0, 1))
                    if mode == "greedy":
                        self.assertFalse(e["draft"])
                    tokens.extend(e["emit"])
                    cursor += len(e["emit"])
                    self.assertEqual(cursor, e["after"])
                self.assertEqual(tokens, c["ids"])
