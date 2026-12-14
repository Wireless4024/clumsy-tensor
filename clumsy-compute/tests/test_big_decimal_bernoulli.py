"""Formatting and corruption checks for the complete exact-rational cache gate."""
import copy
import importlib.util
from pathlib import Path
import pprint
import unittest

spec = importlib.util.spec_from_file_location("bernoulli", Path(__file__).with_name("big_decimal_bernoulli.py"))
bernoulli = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bernoulli)


def source(rows):
    return "pub(super) const COEFFICIENTS: [(i32, [u32; 36]); 320] = " + repr(rows) + ";\n"


class CoefficientCheck(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.generated = bernoulli.generate()
        cls.rows = bernoulli.parse_coefficients(cls.generated)

    def test_compact_pretty_and_committed_formatting(self):
        pretty = "pub(super) const COEFFICIENTS: [(i32, [u32; 36]); 320] = " + pprint.pformat(self.rows) + ";\n"
        committed = Path(__file__).resolve().parents[1] / "src/dtype/big_decimal/special/bernoulli.rs"
        for text in [self.generated, pretty, committed.read_text()]:
            bernoulli.check_coefficients(text, self.generated)

    def test_digits_beyond_270_including_final_coefficient(self):
        for row, chunk in [(0, 35), (137, 31), (319, 35)]:
            with self.subTest(row=row, chunk=chunk):
                changed = copy.deepcopy(self.rows)
                changed[row][1][chunk] = (changed[row][1][chunk] + 1) % 10**9
                with self.assertRaisesRegex(ValueError, f"coefficient {row + 1}, chunk {chunk + 1}:"):
                    bernoulli.check_coefficients(source(changed), self.generated)

    def test_changed_exponent(self):
        changed = copy.deepcopy(self.rows)
        exponent, chunks = changed[-1]
        changed[-1] = (exponent + 1, chunks)
        with self.assertRaisesRegex(ValueError, "coefficient 320: exponent"):
            bernoulli.check_coefficients(source(changed), self.generated)

    def test_missing_or_extra_row(self):
        for changed in [self.rows[:-1], self.rows + [self.rows[0]]]:
            with self.assertRaisesRegex(ValueError, "exactly 320"):
                bernoulli.check_coefficients(source(changed), self.generated)

    def test_missing_or_extra_chunk(self):
        for chunks in [self.rows[-1][1][:-1], self.rows[-1][1] + [0]]:
            changed = self.rows[:-1] + [(self.rows[-1][0], chunks)]
            with self.assertRaisesRegex(ValueError, "coefficient 320: expected exactly 36"):
                bernoulli.check_coefficients(source(changed), self.generated)

    def test_invalid_chunk_values(self):
        for value in [-1, 10**9, 1.0, True]:
            changed = copy.deepcopy(self.rows)
            changed[-1][1][-1] = value
            with self.assertRaisesRegex(ValueError, "coefficient 320: chunks must be integers"):
                bernoulli.check_coefficients(source(changed), self.generated)

    def test_non_normalized_prefix(self):
        changed = copy.deepcopy(self.rows)
        changed[0][1][0] = 1
        with self.assertRaisesRegex(ValueError, "324 significant digits"):
            bernoulli.check_coefficients(source(changed), self.generated)

    def test_wrong_declaration_or_trailing_data(self):
        text = source(self.rows)
        for changed in [text.replace("u32; 36", "u32; 35"), text.replace("i32,", "i64,"), text + "[1];"]:
            with self.assertRaises(ValueError):
                bernoulli.check_coefficients(changed, self.generated)


if __name__ == "__main__":
    unittest.main()
