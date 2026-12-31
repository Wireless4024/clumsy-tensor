#!/usr/bin/env python3
"""Certify Decimal powf and asin fixtures with directed MPFR calls."""
import argparse
import json
from itertools import product
from pathlib import Path

from big_decimal_elementary_mpfr import MODES, rounded
from big_decimal_mpfr import BITS, Reference, precision_for
from mpfr import MP, lib


def reference(ref, x, exponent, precision, mode):
    for bits in BITS:
        xs = ref.import_pair(x, bits)
        endpoints = []
        if exponent is None:
            for v, direction in zip(xs, (3, 2)):
                result = MP(bits=bits)
                lib.mpfr_asin(result.raw, v.raw, direction)
                endpoints.append(ref.exact(result))
        else:
            # On a positive base the extrema are at corners, including when
            # monotonicity changes at base one or exponent zero.
            for v, p, direction in product(xs, ref.import_pair(exponent, bits), (3, 2)):
                result = MP(bits=bits)
                lib.mpfr_pow(result.raw, v.raw, p.raw, direction)
                endpoints.append(ref.exact(result))
        lo = rounded(min(endpoints), precision, mode)
        if lo == rounded(max(endpoints), precision, mode):
            return lo
    raise AssertionError((x, exponent, precision, mode))


def cases(ref, n):
    p = precision_for(n)
    near = 10**p - 1, p
    rows = []

    def add(x, exponent=None, digits=p, mode="HalfEven"):
        def parts(value):
            return [str(value[0]), value[1]] if value else None

        answer = reference(ref, x, exponent, digits, mode)
        rows.append([parts(x), parts(exponent), digits, mode, parts(answer)])

    for x in [(1, 0), near, (-near[0], p), (5, 1), (50001, 5), (-3, 1), (1, p + 12)]:
        add(x)
    add((10**p + 1, p), (1, -p))
    add(near, (-1, -p))
    add((2, 0), (5, 1))
    add((321, 2), (-1234, 3))
    add((7, 1), (567, 2))
    add((2, 0), (10**p + 1, p))
    add((12345, -12), (234, 0))
    for mode in MODES:
        add((-125, 3), None, 7, mode)
        add((3, 1), (-321, 2), 7, mode)
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    ref = Reference()
    path = Path(__file__).parent / "fixtures/big_decimal_power.json"
    result = {str(n): cases(ref, n) for n in (3, 15)}
    if args.write:
        path.write_text(json.dumps(result, separators=(",", ":")) + "\n")
    else:
        assert json.loads(path.read_text()) == result
    print(f"MPFR {ref.version}: {sum(map(len, result.values()))} certified cases")
