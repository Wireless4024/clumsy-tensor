#!/usr/bin/env python3
"""Independent MPFR oracle for the expansion-math probe TSV.

Evaluates reference functions directly rather than through the Rust expansion
algorithms or the integer constant generator. Requires Python 3 and host MPFR.
"""
import struct
import sys

from mpfr import (C, MP, cmp, constants, free_str, get_d, get_exp, get_si,
                  get_str, number_p, rootn, zero_p)


def decode(words, base, bits):
    result = MP(bits=bits)
    for word in words.split(","):
        raw = int(word, 16).to_bytes(base // 8, "little")
        native = struct.unpack("<f" if base == 32 else "<d", raw)[0]
        result = result + native
    return result


def reference(name, x, y):
    if name in ("pi", "ln2", "ln10", "e"):
        return constants(x.bits)[{"pi": "PI", "ln2": "LN_2", "ln10": "LN_10", "e": "E"}[name]]
    if name in ("pow", "hypot", "atan2"):
        return x.binary(name, y)
    if name in ("nroot", "nroot_max"):
        out = MP(bits=x.bits)
        rootn(out.raw, x.raw, 2**32 - 1 if name == "nroot_max" else get_si(y.raw, 0), 0)
        return out
    return x.unary({"rsqrt": "rec_sqrt"}.get(name, name))


def check(stream):
    import csv
    import math
    failures = []
    count = 0
    worst = {}
    for row in csv.DictReader(stream, delimiter="\t"):
        base, limbs, name = int(row["base"]), int(row["limbs"]), row["op"]
        p, emin = (24, -149) if base == 32 else (53, -1074)
        x, y, got = [decode(row[k], base, 4096) for k in ("x", "y", "result")]
        if name == "format":
            exponent = C.c_long()
            ptr = get_str(None, C.byref(exponent), 10, int(row["digits"]) + 1, x.raw, 0)
            try:
                digits = C.string_at(ptr).decode()
            finally:
                free_str(ptr)
            expected = MP(digits + "e" + str(exponent.value - len(digits.lstrip("-"))))
            assert cmp(MP(row["decimal"]).raw, expected.raw) == 0, (base, limbs, row["decimal"], digits)
            count += 1
            continue
        if name == "parse":
            expected, high = MP(row["decimal"]), MP(row["decimal"], 8192)
        else:
            expected = reference(name, x, y)
            high = reference(name, decode(row["x"], base, 8192), decode(row["y"], base, 8192))
        size = expected.unary("abs")
        # This is a finite-sample regression target, not a precision guarantee.
        # Leave twelve bits for accumulated truncation. Algorithms normalized
        # near one cannot retain more than -emin bits before rescaling, however
        # many limbs are requested. Remainder corrections also accumulate base
        # subnormal rounding: allow four steps per quotient correction, rather
        # than assuming a correctly rounded result at the exponent floor.
        precision = min(p * limbs, -emin)
        tolerance = size.scale(12 - precision) + MP(4 * (limbs + 2)).scale(emin)
        convergence = (expected - high).unary("abs")
        assert cmp(convergence.raw, tolerance.scale(-64).raw) <= 0, (name, "oracle did not converge")
        error = (got - expected).unary("abs")
        if not number_p(got.raw) or cmp(error.raw, tolerance.raw) > 0:
            failures.append((base, limbs, name, row["x"], get_d(got.raw, 0),
                             get_d(expected.raw, 0), get_exp(error.raw) if number_p(error.raw) and not zero_p(error.raw) else None))
        elif not zero_p(error.raw) and not zero_p(size.raw):
            relative = error / size
            exponent = get_exp(relative.raw)
            accuracy = -exponent - math.log2(get_d(relative.scale(-exponent).raw, 0))
            # Report ordinary-range observations separately from exponent-limited results.
            if get_exp(size.raw) > emin + p * limbs:
                key = (base, limbs)
                if key not in worst or accuracy < worst[key][0]:
                    worst[key] = (accuracy, name)
        count += 1
    for key, value in sorted(worst.items()):
        print(f"F{key[0]}x{key[1]}: worst observed ordinary-range accuracy {value[0]:.2f} bits ({value[1]})")
    if failures:
        for failure in failures[:30]:
            print("FAIL", failure)
        raise SystemExit(f"{len(failures)} / {count} MPFR comparisons failed")
    print(f"{count} expansion-math comparisons passed; MPFR references converge at 4096/8192 bits.")


if __name__ == "__main__":
    assert get_d(MP(2).unary("sqrt").raw, 0) == 2.0**0.5, "MPFR ABI smoke failed"
    if sys.argv[1:]:
        raise SystemExit("usage: float_expansion_mpfr.py < probe.tsv")
    check(sys.stdin)
