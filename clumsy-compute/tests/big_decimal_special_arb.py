"""Independent FLINT/Arb interval fixtures; no production recurrence is reused.

Run with python-flint 0.8.0. Every coefficient is certified at two precisions,
starting at 1024 bits, with exact rational input and binary interval endpoints.
MPFR separately checks dyadic scalar gamma/log-gamma/digamma/zeta cases.
"""
import argparse
import ctypes as C
import json
from fractions import Fraction
from math import factorial
from pathlib import Path
import flint
from flint import arb, arb_series, fmpq, ctx
from big_decimal_mpfr import Reference, precision_for
from big_decimal_elementary_mpfr import rounded, MODES
from mpfr import MP, bind, P


def exact(x):
    m, e = x.man_exp()
    return Fraction(int(m)) * (Fraction(2) ** int(e))


def rational(x):
    return arb(fmpq(x.numerator, x.denominator))


def series(function, x, order, count):
    ctx.cap = count + order + 2
    a = arb_series([rational(x), 1], prec=ctx.cap)
    if function == "gamma":
        result = a.gamma()
    elif function in ("log_gamma", "log_gamma_coefficient", "polygamma"):
        result = a.lgamma()
    else:
        result = a.zeta(deflate=function == "deflated_zeta")
    if function == "polygamma":
        return [result[k + order + 1] * (factorial(k + order + 1) // factorial(k)) for k in range(count)]
    if function == "log_gamma_coefficient" or (function in ("zeta", "deflated_zeta") and order):
        return [result[order+k] * (factorial(order+k) // factorial(order) // factorial(k)) for k in range(count)]
    return [result[k] for k in range(count)]


def certified(value, precision, mode):
    lo, hi = exact(value.lower()), exact(value.upper())
    result = rounded(lo, precision, mode)
    assert result == rounded(hi, precision, mode), (lo, hi, precision, mode)
    return [str(result[0]), result[1]]


def parts(x):
    scale = 0
    while x.denominator != 1:
        x *= 10
        scale += 1
    return [str(x.numerator), scale]


def value(function, x, order):
    if function == "gamma" and x.denominator == 1:
        return arb(factorial(int(x) - 1))
    if function == "log_gamma" and x in (1, 2):
        return arb(0)
    if function in ("zeta", "deflated_zeta") and x == 0 and order == 0:
        return rational(Fraction(1 if function == "deflated_zeta" else -1, 2))
    return series(function, x, order, 1)[0]


def generate(limbs):
    precision = precision_for(limbs)
    eps = Fraction(1, 10 ** (20 if limbs == 3 else 100))
    specifications = []
    for function in ("gamma", "log_gamma", "polygamma", "zeta", "deflated_zeta"):
        inputs = [Fraction(v) for v in ("0.25", "0.5", "0.75", "1.25", "1.5", "2", "3", "10")]
        inputs += [1 - eps, 1 + eps]
        if function != "zeta":
            inputs += [Fraction(1)]
        if function in ("gamma", "log_gamma"):
            inputs += [Fraction("1.46163"), Fraction(100)]
        if function == "gamma":
            inputs += [Fraction(101), Fraction(106), Fraction(107)]
        if function in ("zeta", "deflated_zeta"):
            inputs += [Fraction(0), Fraction(1000), Fraction(1,10**1000)]
        for x in inputs:
            specifications.append((function, x, 0, precision, "HalfEven"))
        for mode in MODES:
            specifications.append((function, Fraction("1.25"), 0, 7, mode))
    for function in ("log_gamma_coefficient", "zeta", "deflated_zeta"):
        for order in (1, 2, 3, 4, 16, 32, 64, 100, 128):
            specifications.append((function, Fraction("0.5"), order, precision, "HalfEven"))
        if function == "deflated_zeta":
            for order in (1, 3, 16, 32, 64, 100):
                specifications.append((function, Fraction(1), order, precision, "HalfEven"))
    for x in (1-eps, 1+eps):
        specifications.append(("zeta", x, 3, precision, "HalfEven"))
    for x in (Fraction("1.5"), Fraction(2), Fraction(1000)):
        specifications.append(("deflated_zeta", x, 3, precision, "HalfEven"))
    for order in (1, 2, 3, 16, 100, 127):
        specifications.append(("polygamma", Fraction("0.5"), order, precision, "HalfEven"))
    cases = []
    for function, x, order, p, mode in specifications:
        answers, precisions = [], []
        for bits in (1024, 2048, 4096, 8192):
            ctx.prec = bits
            enclosure = value(function, x, order)
            try:
                answer = certified(enclosure, p, mode)
            except AssertionError:
                answers, precisions = [], []
                continue
            answers.append(answer)
            precisions.append(bits)
            if len(answers) == 2:
                break
        assert len(answers) == 2, (function, x, order, p, mode)
        assert answers[0] == answers[1]
        cases.append(dict(function=function, input=parts(x), order=order, precision=p, rounding=mode,
                          expected=answers[0], reference_bits=precisions))
    # Independent implementation and arithmetic: MPFR on exact dyadic inputs.
    reference = Reference()
    for function, name in (("gamma", "gamma"), ("log_gamma", "lngamma"), ("polygamma", "digamma"), ("zeta", "zeta")):
        call = bind(name, C.c_int, P, P, C.c_int)
        for x in (Fraction(1, 2), Fraction(5, 4), Fraction(3, 2)):
            endpoints = []
            for mode in (3, 2):
                argument = MP(float(x), bits=2048)
                output = MP(bits=2048)
                call(output.raw, argument.raw, mode)
                endpoints.append(reference.exact(output))
            answer = rounded(endpoints[0], precision, "HalfEven")
            assert answer == rounded(endpoints[1], precision, "HalfEven")
            matching = [c for c in cases if c["function"] == function and c["input"] == parts(x) and c["precision"] == precision and c["order"] == 0]
            assert matching[0]["expected"] == [str(answer[0]), answer[1]]
    ad = []
    for function, x, order in (("gamma", Fraction(1, 2), 0), ("log_gamma", Fraction(5, 4), 0),
                               ("polygamma", Fraction(3, 4), 0), ("polygamma", Fraction(3, 2), 2),
                               ("zeta", Fraction(1, 2), 0), ("deflated_zeta", Fraction(1), 0),
                               ("log_gamma_coefficient", Fraction(5,4), 2), ("deflated_zeta", Fraction(1), 2)):
        answers = []
        for bits in (1024, 2048):
            ctx.prec = bits
            f = series(function, x, order, 5)
            a, b, c = map(rational, (Fraction(3, 10), Fraction(1, 5), Fraction(2, 5)))
            f1, f2, f3, f4 = [f[k] * factorial(k) for k in range(1, 5)]
            expected = dict(forward=f[0], d1=f1, d2=f2, d3=f3, d4=f4, vjp=f1*a*a,
                jvp=f1*a*a, seed_history=2*a*f1, direction_history=2*a*f1,
                hvp=f2*a*a, hvp_history=2*a*f2,
                t1=f1*a*a, t2=f1*b+f[2]*a**4, t3=f1*c*c+f2*a*a*b+f[3]*a**6,
                t3_a=2*a*f2*b+f3*a**5, t3_b=f2*a*a, t3_c=2*c*f1,
                t3_x=f2*c*c+f3*a*a*b+(f4/6)*a**6)
            answers.append({key: certified(v, precision, "HalfEven") for key, v in expected.items()})
        assert answers[0] == answers[1]
        ad.append(dict(function=function, order=order, input=parts(x),
                       parameters=[parts(Fraction(3,10)),parts(Fraction(1,5)),parts(Fraction(2,5))], expected=answers[0]))
    return dict(precision=precision, oracle="python-flint "+flint.__version__,
                minimum_reference_bits=1024, ad_reference_bits=[1024, 2048], mpfr_crosschecks=12,
                mpfr_crosscheck_bits=2048, cases=cases, ad=ad)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--tensor-fixtures", type=Path, help="also write or check Tensor's package-local fixture directory")
    args = parser.parse_args()
    for limbs in (3, 15):
        path = Path(__file__).resolve().parent / "fixtures" / f"big_decimal_special_{32*(limbs+1)}.json"
        text = json.dumps(generate(limbs), indent=2) + "\n"
        paths = [path] + ([args.tensor_fixtures / path.name] if args.tensor_fixtures else [])
        for destination in paths:
            if args.check:
                assert destination.read_text() == text
            else:
                destination.parent.mkdir(parents=True, exist_ok=True)
                destination.write_text(text)
        print(path.name, "certified at both precisions", flush=True)
