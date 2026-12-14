"""Independent whole-Tensor Taylor fixtures from FLINT/Arb series.

Generate the complete functions of s, including Gamma's affine argument.
The path s+a^2*t+b*t^2 has a=1/2 and a tracked b=0. Exact coefficient
identities give the later center/a/b gradients without the Tensor recurrence.
Run from a workspace with --output-dir clumsy-tensor/tests/fixtures.
"""
import argparse
import json
from fractions import Fraction
from math import factorial
from pathlib import Path
import flint
from flint import arb_series, ctx
from big_decimal_special_arb import certified, rational, parts
from big_decimal_mpfr import Reference, precision_for
from big_decimal_elementary_mpfr import enclosure, rounded

ORDERS = (16, 32, 64, 100)
MAX_ORDER = max(ORDERS)
FUNCTIONS = ("exp", "affine_gamma", "deflated_zeta")
S, A, B = Fraction(1, 2), Fraction(1, 2), Fraction(0)
V = A*A


def coefficients(function):
    ctx.cap = MAX_ORDER + 2
    s = arb_series([rational(S), 1], prec=ctx.cap)
    if function == "exp":
        result = s.exp()
    elif function == "affine_gamma":
        result = (1+s/2).gamma()
    elif function == "deflated_zeta":
        result = s.zeta(deflate=True)
    else:
        raise ValueError(function)
    return [result[k] for k in range(MAX_ORDER+2)]


def at_precision(function, precision, bits):
    ctx.prec = bits
    local = coefficients(function)
    encode = lambda value: certified(value, precision, "HalfEven")
    path = [local[k]*rational(V**k) for k in range(MAX_ORDER+1)]
    assert all(not value.contains(0) for value in path), function
    history = []
    for order in ORDERS:
        derivatives = {
            "s": (order+1)*local[order+1]*rational(V**order),
            "a": local[order]*rational(2*order*A*V**(order-1)),
            "b": local[order-1]*rational((order-1)*V**(order-2)),
        }
        assert all(not value.contains(0) for value in derivatives.values()), (function, order)
        history.append(dict(order=order, **{key: encode(value) for key,value in derivatives.items()}))
    return dict(local_coefficients=[encode(value) for value in local],
                path_coefficients=[encode(value) for value in path], history=history)


def mpfr_exp_check(case, precision):
    reference = Reference()
    lo, hi = enclosure(reference, (5,1), "exp", 2048)
    def check(factor, expected):
        lower = rounded(lo*factor, precision, "HalfEven")
        upper = rounded(hi*factor, precision, "HalfEven")
        assert lower == upper and [str(lower[0]),lower[1]] == expected
    for k,expected in enumerate(case["path_coefficients"]):
        check(V**k/factorial(k), expected)
    for row in case["history"]:
        p = row["order"]
        check(V**p/factorial(p), row["s"])
        check(2*p*A*V**(p-1)/factorial(p), row["a"])
        check((p-1)*V**(p-2)/factorial(p-1), row["b"])
    return dict(version=reference.version, bits=2048, checks=MAX_ORDER+1+3*len(ORDERS))


def generate(limbs):
    precision = precision_for(limbs)
    cases = []
    for function in FUNCTIONS:
        answers, precisions = [], []
        for bits in (1024, 2048, 4096, 8192):
            try:
                answer = at_precision(function, precision, bits)
            except AssertionError:
                answers, precisions = [], []
                continue
            answers.append(answer)
            precisions.append(bits)
            if len(answers) == 2:
                break
        assert len(answers) == 2 and answers[0] == answers[1], (function, precision, precisions)
        cases.append(dict(function=function, reference_bits=precisions, **answers[0]))
    crosscheck = mpfr_exp_check(cases[0], precision)
    return dict(schema=1, precision=precision, rounding="HalfEven", input=parts(S),
                parameters=[parts(A),parts(B)], orders=list(ORDERS),
                oracle="python-flint "+flint.__version__, mpfr_exp_crosscheck=crosscheck, cases=cases)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    for limbs in (3, 15):
        path = args.output_dir / f"big_decimal_whole_taylor_{32*(limbs+1)}.json"
        result = generate(limbs)
        text = json.dumps(result, indent=2)+"\n"
        if args.check:
            assert path.read_text() == text
        else:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text)
        print(json.dumps({"path":str(path),"precision":result["precision"],
            "reference_bits":[case["reference_bits"] for case in result["cases"]],
            "mpfr_exp_crosschecks":result["mpfr_exp_crosscheck"]["checks"]}), flush=True)
