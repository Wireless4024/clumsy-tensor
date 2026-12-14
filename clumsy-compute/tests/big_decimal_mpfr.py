#!/usr/bin/env python3
"""Regenerate registered decimal-width fixtures using exact rationals and MPFR enclosures.

No production dependency. Uses the MPFR 4.x public C ABI on 64-bit Linux.
Each MPFR endpoint is exported exactly in base 2, then rounded to the decimal
context independently with integer arithmetic. Exact decimal ties are resolved
from the rational result; increasing binary precision cannot settle every tie.
"""
import argparse
from mpfr import C, MP, lib, bind, get_prec, set_str, get_str, free_str
import json
import random
from collections import Counter
from decimal import Decimal, localcontext, ROUND_HALF_EVEN
from fractions import Fraction
from pathlib import Path

def precision_for(limbs):
    return len(str(1 << (32 * limbs - 1))) - 1

BITS = (1024, 2048, 4096, 8192)
OPERATIONS = ("add", "sub", "mul", "div", "neg", "abs", "sqr", "cube")
RNDN, RNDU, RNDD = 0, 2, 3


class Reference:
    def __init__(self):
        if C.sizeof(C.c_long) != 8 or C.sizeof(C.c_void_p) != 8:
            raise RuntimeError("this reference binding requires the 64-bit Unix MPFR ABI")
        self.version = bind("get_version", C.c_char_p)().decode()
        if not self.version.startswith("4."):
            raise RuntimeError("reference ABI is qualified for MPFR 4.x")
        # Check directed import, exact export, and sign before trusting fixtures.
        for parts in ((1, 1), (-1, 1), (1, 0), (0, 0)):
            values = self.import_pair(parts, 64)
            lower, upper = map(self.exact, values)
            assert lower <= fraction(parts) <= upper
            assert get_prec(values[0].raw) == 64

    def import_pair(self, parts, bits):
        values = [MP(bits=bits), MP(bits=bits)]
        text = (str(parts[0]) + "e" + str(-parts[1])).encode()
        for value, mode in zip(values, (RNDD, RNDU)):
            assert set_str(value.raw, text, 10, mode) == 0
        return values

    def exact(self, value):
        exponent = C.c_long()
        pointer = get_str(None, C.byref(exponent), 2, 0, value.raw, RNDN)
        assert pointer
        try:
            digits = C.string_at(pointer).decode()
        finally:
            free_str(pointer)
        assert "@" not in digits, digits
        numerator = int(digits, 2)
        shift = exponent.value - len(digits.lstrip("-"))
        return (Fraction(numerator * (1 << shift)) if shift >= 0
                else Fraction(numerator, 1 << -shift))

    def enclosure(self, a, b, operation, bits):
        left, right = self.import_pair(a, bits), self.import_pair(b, bits)
        output = MP(bits=bits)
        if operation in ("neg", "abs"):
            lower, upper = map(self.exact, left)
            if operation == "neg":
                return -upper, -lower
            return (Fraction(0) if lower <= 0 <= upper else min(abs(lower), abs(upper)),
                    max(abs(lower), abs(upper)))
        if operation == "div":
            assert not (self.exact(right[0]) <= 0 <= self.exact(right[1]))
        function = getattr(lib, "mpfr_" + operation)
        bounds = []
        for mode, choose in ((RNDD, min), (RNDU, max)):
            candidates = []
            for x in left:
                for y in right:
                    function(output.raw, x.raw, y.raw, mode)
                    candidates.append(self.exact(output))
            bounds.append(choose(candidates))
        return tuple(bounds)


def fraction(parts):
    coefficient, scale = parts
    return (Fraction(coefficient, 10 ** scale) if scale >= 0
            else Fraction(coefficient * 10 ** -scale))


def rounded(value, precision):
    if value == 0:
        return (0, 0), False
    negative = value < 0
    numerator, denominator = abs(value.numerator), value.denominator
    exponent = len(str(numerator)) - len(str(denominator))
    if (numerator < denominator * 10 ** exponent if exponent >= 0
            else numerator * 10 ** -exponent < denominator):
        exponent -= 1
    scale = precision - 1 - exponent
    if scale >= 0:
        numerator *= 10 ** scale
    else:
        denominator *= 10 ** -scale
    coefficient, remainder = divmod(numerator, denominator)
    tie = remainder != 0 and 2 * remainder == denominator
    if 2 * remainder > denominator or (tie and coefficient % 2):
        coefficient += 1
    while coefficient % 10 == 0:
        coefficient //= 10
        scale -= 1
    return (-coefficient if negative else coefficient, scale), tie


def exact_operation(a, b, operation):
    x, y = fraction(a), fraction(b)
    return {"add": lambda: x+y, "sub": lambda: x-y, "mul": lambda: x*y,
            "div": lambda: x/y, "neg": lambda: -x, "abs": lambda: abs(x)}[operation]()


def decimal(parts):
    coefficient, scale = parts
    return Decimal((int(coefficient < 0), tuple(map(int, str(abs(coefficient)))), -scale))


def generate(reference, limbs):
    precision = precision_for(limbs)
    maximum, minimum = (1 << (32*limbs-1))-1, -(1 << (32*limbs-1))
    pairs = [(1,0,6,0), (-1,0,6,0), (0,0,3,0),
             (maximum,0,1,0), (minimum,0,-1,0),
             (maximum,precision,minimum,precision), (10**(precision-1),precision-1,1,precision-5)]
    for sign in (-1, 1):
        for coefficient in (10**precision+5, 10**precision+15, 10**precision-5, maximum):
            pairs.extend([(sign*coefficient,0,1,0),
                          (sign*coefficient,0,sign,1000),
                          (sign*coefficient,0,-sign,1000)])
    rng = random.Random(0xDEC1A1512)
    for index in range(65):
        a = rng.randrange(minimum, maximum+1)
        b = rng.randrange(minimum, maximum+1) or 1
        sa, sb = rng.randrange(-180,181), rng.randrange(-180,181)
        if index % 8 == 0:
            b, sb = -a+1, sa
        pairs.append((a,sa,b,sb))
    evidence, cases = Counter(), []
    for ac, sa, bc, sb in pairs:
        original_a, original_b = (ac,sa), (bc,sb)
        expected = []
        for operation in OPERATIONS:
            a, b, leaf = original_a, original_b, operation
            if operation == "sqr":
                b, leaf = a, "mul"
            elif operation == "cube":
                a, _ = rounded(fraction(original_a)**2,precision)
                b, leaf = original_a, "mul"
            exact = exact_operation(a,b,leaf)
            answer, tie = rounded(exact,precision)
            certified = False
            for bits in BITS:
                lower, upper = reference.enclosure(a,b,leaf,bits)
                assert lower <= exact <= upper, (operation, a, b, bits)
                if rounded(lower,precision)[0] == answer == rounded(upper,precision)[0]:
                    evidence[str(bits)] += 1
                    certified = True
                    break
                if tie:
                    # MPFR enclosed the exact midpoint; rational parity decides it.
                    evidence["exact_decimal_tie"] += 1
                    certified = True
                    break
            if not certified:
                raise AssertionError(("unresolved enclosure", operation, a, b))
            with localcontext() as context:
                context.prec, context.rounding = precision, ROUND_HALF_EVEN
                x, y = decimal(a), decimal(b)
                independently_rounded = {
                    "add": lambda: x+y, "sub": lambda: x-y, "mul": lambda: x*y,
                    "div": lambda: x/y, "neg": lambda: -x, "abs": lambda: abs(x),
                }[leaf]()
            assert Fraction(independently_rounded) == fraction(answer)
            expected.append([str(answer[0]),answer[1]])
        cases.append({"a":[str(ac),sa],"b":[str(bc),sb],"expected":expected,
                      "comparison":int(fraction(original_a)>fraction(original_b))-int(fraction(original_a)<fraction(original_b))})
    return {"limbs":limbs,"storage_bits":32*(limbs+1),"precision":precision,"rounding":"half-even","mpfr_version":reference.version,
            "operations":OPERATIONS,"enclosures":dict(sorted(evidence.items())),"cases":cases}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write",action="store_true")
    parser.add_argument("--limbs",type=int,choices=(3,15),default=15)
    arguments = parser.parse_args()
    result = generate(Reference(),arguments.limbs)
    destination = Path(__file__).resolve().parent / "fixtures" / f"big_decimal_{32*(arguments.limbs+1)}.json"
    if arguments.write:
        destination.parent.mkdir(parents=True,exist_ok=True)
        destination.write_text(json.dumps(result,separators=(",",":"))+"\n")
    else:
        existing = json.loads(destination.read_text())
        assert existing["limbs"] == result["limbs"]
        assert existing["storage_bits"] == result["storage_bits"]
        assert existing["precision"] == result["precision"]
        assert existing["rounding"] == result["rounding"]
        assert existing["operations"] == list(result["operations"])
        assert existing["cases"] == result["cases"]
    print(json.dumps({"limbs":arguments.limbs,"precision":result["precision"],"mpfr_version":result["mpfr_version"],"pairs":len(result["cases"]),
                      "results":len(result["cases"])*len(OPERATIONS),
                      "enclosures":result["enclosures"],"fixture":str(destination)}))


if __name__ == "__main__":
    main()
