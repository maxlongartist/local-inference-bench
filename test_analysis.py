import tempfile
import unittest
from pathlib import Path

from analyze import DATA, load, summarize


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

    def test_duplicate_run_request_pair(self):
        lines = DATA.read_text(encoding="utf8").splitlines()
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "duplicate.csv"
            path.write_text("\n".join(lines + [lines[1]]) + "\n", encoding="utf8")
            with self.assertRaises(ValueError):
                load(path)

    def test_non_finite_timing_rejected(self):
        for column in ("decode_tok_s", "elapsed_s"):
            for value in ("nan", "inf", "-1"):
                rows = load()
                next(row for row in rows if row["request"] == "one")[column] = value
                with self.assertRaises(ValueError):
                    summarize(rows, ("baseline",))

    def test_unknown_run_is_incomplete(self):
        with self.assertRaises(ValueError):
            summarize(load(), ("missing",))

    def test_empty_run_selection_is_rejected(self):
        with self.assertRaises(ValueError):
            summarize(load(), ())

    def test_summarize_rejects_duplicate_pairs(self):
        rows = load()
        rows.append(dict(rows[0]))
        with self.assertRaises(ValueError):
            summarize(rows, ("baseline",))

    def test_load_reports_missing_columns_and_fields(self):
        header = "run,request,prompt_tokens,cached_tokens,output_tokens,decode_tok_s,elapsed_s"
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "broken.csv"
            path.write_text("run,request\nbaseline,one\n", encoding="utf8")
            with self.assertRaises(ValueError):
                load(path)
            path.write_text(header + "\nbaseline,one,588,0,128,70,2.4\nbaseline,two,,0,128,70,2.4\n", encoding="utf8")
            with self.assertRaises(ValueError):
                load(path)

    def test_load_rejects_invalid_values_in_any_row(self):
        header = "run,request,prompt_tokens,cached_tokens,output_tokens,decode_tok_s,elapsed_s"
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "invalid.csv"
            path.write_text(header + "\nbaseline,one,588,0,128,70,2.4\n", encoding="utf8")
            self.assertEqual(len(load(path)), 1)
            for bad in (
                "baseline,other,-1,0,128,70,2.4",
                "baseline,other,588,0,abc,70,2.4",
                "baseline,other,588,0,128,nan,2.4",
                "baseline,other,588,0,128,70,0",
                "baseline,other,588,0,128,70,inf",
            ):
                path.write_text(header + "\n" + bad + "\n", encoding="utf8")
                with self.subTest(bad=bad), self.assertRaises(ValueError):
                    load(path)
