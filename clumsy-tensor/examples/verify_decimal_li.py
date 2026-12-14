"""Check one decimal_li coefficient against Johansson's published Keiper intervals.

Python 3.11+, standard library only. Reads exact coefficient/scale JSON, not the
pretty-printed decimal. Downloads only the needed prefix of the reference archive;
no third-party source code or reference table is bundled with this tool.
Source and interval format: https://fredrikj.net/math/hurwitz_zeta.html
"""
import argparse
import json
import sys
import tarfile
from decimal import Decimal, localcontext, ROUND_CEILING
from fractions import Fraction
from pathlib import Path
from urllib.request import urlopen

REFERENCE_URL = "https://fredrikj.net/math/huge/keiperli100k110kb.txt.tar.bz2"


class BudgetReader:
    def __init__(self, response):
        self.response, self.used = response, 0

    def read(self, size):
        if size < 0 or self.used + size > 16 * 1024 * 1024:
            raise ValueError("reference prefix exceeded the 16 MiB compressed download budget")
        data = self.response.read(size)
        self.used += len(data)
        return data


def reference_ball(order):
    # Rows are n a b c d: Keiper_n lies in a*2^b +/- c*2^d.
    # Stream the tar member; never extract or download the complete large archive.
    with urlopen(REFERENCE_URL, timeout=60) as response:
        reader = BudgetReader(response)
        with tarfile.open(fileobj=reader, mode="r|bz2") as archive:
            member = archive.next()
            if member is None or not member.isfile():
                raise ValueError("expected a reference table as the first archive member")
            with archive.extractfile(member) as stream:
                for expected in range(order + 1):
                    line = stream.readline(200000)
                    fields = line.split()
                    if len(fields) != 5 or not line.endswith(b"\n"):
                        raise ValueError("invalid or oversized reference row")
                    n, a, b, c, d = map(int, fields)
                    if n != expected:
                        raise ValueError(f"expected reference order {expected}, got {n}")
        downloaded = reader.used
    # The example uses Li_n = n * Keiper_n, including the interval radius.
    midpoint = order * a * Fraction(2)**b
    radius = order * c * Fraction(2)**d
    if radius < 0 or midpoint <= radius:
        raise ValueError("expected a strictly positive reference interval")
    return midpoint, radius, downloaded


def decimal(value, precision=180, rounding=None):
    with localcontext() as context:
        context.prec = precision
        if rounding is not None:
            context.rounding = rounding
        return Decimal(value.numerator) / Decimal(value.denominator)


def compare(coefficient, scale, midpoint, radius):
    actual = int(coefficient) * Fraction(10)**(-scale)
    reference = decimal(midpoint - radius)
    if reference != decimal(midpoint + radius):
        raise ValueError("reference interval does not determine 180 rounded significant digits")
    absolute_upper = abs(actual - midpoint) + radius
    relative_upper = absolute_upper / (midpoint - radius)
    # Count a common leading digit prefix separately from the relative-error bound.
    actual_decimal = decimal(actual)
    matching = 0
    if actual_decimal > 0 and actual_decimal.adjusted() == reference.adjusted():
        for left, right in zip(actual_decimal.as_tuple().digits, reference.as_tuple().digits):
            if left != right:
                break
            matching += 1
    guaranteed = max((d for d in range(181) if relative_upper < Fraction(1, 10**d)), default=-1)
    report = dict(li_reference_180_significant_digits=str(reference),
                  stored_significant_digits=len(coefficient.lstrip("-")),
                  matching_leading_significant_digits=min(matching, len(coefficient.lstrip("-"))),
                  absolute_error_upper=str(decimal(absolute_upper, 25, ROUND_CEILING)),
                  relative_error_upper=str(decimal(relative_upper, 25, ROUND_CEILING)),
                  certified_relative_error_less_than_10_power_minus=guaranteed)
    return report, relative_upper


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log", type=Path, help="stdout from one decimal_li example run")
    parser.add_argument("--order", type=int, help="coefficient to check (default: last computed order)")
    parser.add_argument("--digits", type=int, help="require relative error < 10^(-digits); nonzero exit on failure")
    args = parser.parse_args()
    if args.digits is not None and args.digits < 0:
        parser.error("--digits must be nonnegative")
    sys.set_int_max_str_digits(100000)
    records = [json.loads(line[len("DECIMAL_LI "):]) for line in args.log.read_text().splitlines()
               if line.startswith("DECIMAL_LI ")]
    if len(records) != 1:
        parser.error("expected exactly one DECIMAL_LI record in the log")
    record = records[0]
    if record["normalization"] != "Li derivative convention":
        parser.error("expected Li derivative normalization")
    order = record["order"] if args.order is None else args.order
    if not 1 <= order <= record["order"] or len(record["values"]["li_coefficients"]) != record["order"]:
        parser.error("requested order is outside the recorded Li coefficient prefix")
    coefficient, scale = record["values"]["li_coefficients"][order - 1]
    midpoint, radius, downloaded = reference_ball(order)
    report, relative_upper = compare(coefficient, scale, midpoint, radius)
    report.update(bits=record["bits"], order=order, source_url=REFERENCE_URL,
                  reference_normalization="Keiper; midpoint and radius multiplied by order for Li",
                  compressed_bytes_read=downloaded)
    passed = args.digits is None or relative_upper < Fraction(1, 10**args.digits)
    if args.digits is not None:
        report.update(required_relative_digits=args.digits, passed=passed)
    print(json.dumps(report, indent=2))
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
