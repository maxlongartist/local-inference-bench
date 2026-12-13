import unittest
from analyze import load, summarize


class BenchTests(unittest.TestCase):
    def test_pooled_default(self):
        n, rate, seconds = summarize(load(), ("baseline", "baseline2"))
        self.assertEqual(n, 6)
        self.assertAlmostEqual(rate, 70.95)
        self.assertAlmostEqual(seconds, 2.445)

    def test_alternative(self):
        self.assertEqual(summarize(load(), ("tuned",)), (3, 68, 2.67))

    def test_incomplete(self):
        with self.assertRaises(ValueError):
            summarize(load()[2:], ("baseline",))

    def test_cache_mismatch(self):
        rows = load()
        rows[1]["cached_tokens"] = "1"
        with self.assertRaises(ValueError):
            summarize(rows, ("baseline",))
