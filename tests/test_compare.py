import copy
import json
import unittest
from pathlib import Path

from draftscope.compare import compare


class Gate(unittest.TestCase):
    def test_regression(self):
        a = json.loads(Path("docs/results.json").read_text(encoding="utf8"))
        b = copy.deepcopy(a)
        self.assertFalse(compare(a, b, 0.1))
        b["cases"][0]["ids"][0] = -1
        b["cases"][1]["runs"]["fixed"]["median_ms"] *= 2
        self.assertEqual(len(compare(a, b, 0.1)), 2)
