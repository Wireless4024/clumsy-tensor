#!/usr/bin/env python3
"""Directed MPFR references for Decimal activations and two real derivatives."""
import argparse
import json
from itertools import product
from pathlib import Path

from big_decimal_elementary_mpfr import MODES, rounded
from big_decimal_mpfr import BITS, RNDD, RNDU, Reference, precision_for
from mpfr import C, MP, P, bind, lib

for name in ("erf", "erfc"):
    bind(name, C.c_int, P, P, C.c_int)


def evaluate(ref, bits, name, parts, alpha):
    def decimal(coefficient, scale=0):
        return ref.import_pair((coefficient, scale), bits)

    def op(function, *args):
        # Each primitive here is monotone or has its extrema at corners.
        # All divisors are strictly positive.
        result = []
        for direction, choose in [(RNDD, min), (RNDU, max)]:
            candidates = []
            for corner in product(*args):
                value = MP(bits=bits)
                getattr(lib, "mpfr_" + function)(value.raw, *(x.raw for x in corner), direction)
                candidates.append(value)
            result.append(choose(candidates, key=ref.exact))
        return result

    def add(a, b):
        return op("add", a, b)

    def mul(a, b):
        return op("mul", a, b)

    def negative(a):
        return op("neg", a)

    x = decimal(*parts)
    zero, one, two, half = decimal(0), decimal(1), decimal(2), decimal(5, 1)
    if name == "elu":
        if parts[0] >= 0:
            return x, one, zero
        slope = mul(decimal(*alpha), op("exp", x))
        return mul(decimal(*alpha), op("expm1", x)), slope, slope

    square = mul(x, x)
    pi = op("const_pi")
    if name == "erf":
        slope = mul(op("div", two, op("sqrt", pi)), op("exp", negative(square)))
        return op("erf", x), slope, mul(mul(decimal(-2), x), slope)
    if name in ("normcdf", "full"):
        gate = mul(half, op("erfc", op("div", negative(x), op("sqrt", two))))
        first = op("div", op("exp", mul(negative(half), square)), op("sqrt", mul(two, pi)))
        second = mul(negative(x), first)
        if name == "normcdf":
            return gate, first, second
    else:
        if name == "tanh":
            # Use the literal tanh form, not a logistic evaluation.
            c = op("sqrt", op("div", two, pi))
            cubic = decimal(44715, 6)
            z = mul(c, add(x, mul(cubic, mul(square, x))))
            gate = mul(half, add(one, op("tanh", z)))
            dz = mul(mul(two, c), add(one, mul(decimal(3), mul(cubic, square))))
            d2z = mul(decimal(12), mul(c, mul(cubic, x)))
        else:
            dz = decimal(1702, 3) if name == "quick" else one
            d2z = zero
            gate = op("div", one, add(one, op("exp", negative(mul(dz, x)))))
        slope = mul(gate, op("sub", one, gate))
        first = mul(slope, dz)
        second = mul(slope, add(d2z, mul(mul(dz, dz), op("sub", one, mul(two, gate)))))
        if name == "sigmoid":
            return gate, first, second
    return mul(x, gate), add(gate, mul(x, first)), add(mul(two, first), mul(x, second))


def cases(ref, n):
    p = precision_for(n)
    alpha = (10**(p-1) + 7, p-1)

    def pair(value):
        return [str(value[0]), value[1]]

    def answers(name, parts, digits=p, mode="HalfEven"):
        for bits in BITS:
            bounds = evaluate(ref, bits, name, parts, alpha)
            if digits < p:
                bounds = bounds[:1]
            endpoints = [[rounded(ref.exact(v), digits, mode) for v in interval] for interval in bounds]
            if all(lo == hi for lo, hi in endpoints):
                return [pair(lo) for lo, _ in endpoints]
        raise AssertionError((n, name, parts, mode))

    tails = {"sigmoid": [1000, -1000], "silu": [-1000], "quick": [-130], "tanh": [-20],
             "elu": [-400], "erf": [14, -15], "normcdf": [-11, -40], "full": [-40]}
    rows = []
    for name, extra in tails.items():
        inputs = [(-10**(p-1) - 5, p-1), (0, 0), (37, 2), (1, p+8)]
        for parts in inputs + [(x, 0) for x in extra]:
            rows.append([name, pair(parts), *answers(name, parts)])
    directed = []
    for name in ("erf", "normcdf", "tanh", "elu"):
        parts = (-375, 3)
        for mode in MODES:
            directed.append([name, pair(parts), mode, *answers(name, parts, 7, mode)])
    return {"alpha": pair(alpha), "rows": rows, "directed": directed}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    ref = Reference()
    path = Path(__file__).parent / "fixtures/big_decimal_activation.json"
    result = {str(n): cases(ref, n) for n in (3, 15)}
    if args.write:
        path.write_text(json.dumps(result, separators=(",", ":")) + "\n")
    else:
        assert json.loads(path.read_text()) == result
    print(f"MPFR {ref.version}: {sum(len(v['rows']) for v in result.values())} value/gradient/curvature rows, "
          f"{sum(len(v['directed']) for v in result.values())} directed cases")
