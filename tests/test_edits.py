import unittest

from draftscope.edits import apply, cases, score


class Edits(unittest.TestCase):
    def test_exact(self):
        for c in cases():
            self.assertEqual(score(c, c["gold"]), "exact")
            self.assertEqual(score(c, c["gold"] % 3 + 1), "wrong_line")
            self.assertEqual(score(c, "1 or 2"), "invalid")

    def test_scope(self):
        self.assertEqual(apply([" A ", "A"], "A", "B", 2), " A \nB")
        for i in [0, 1, 2, True]:
            with self.assertRaises(ValueError):
                apply(["AA"], "A", "B", i)
