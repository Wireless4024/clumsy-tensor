"""Independent Arb coefficient prefixes, certified at two binary precisions."""
import argparse
import json
from fractions import Fraction
from pathlib import Path
import flint
from flint import arb_series, ctx
from big_decimal_special_arb import certified, rational, parts
from big_decimal_mpfr import precision_for
from big_decimal_elementary_mpfr import MODES


def generate(limbs):
    precision = precision_for(limbs)
    specs = [("log_gamma", "1", 0, 4), ("log_gamma", "1.5", 1, 20),
             ("zeta", "0.5", 0, 4), ("zeta", "1.25", 2, 5),
             ("deflated_zeta", "0", 0, 3), ("deflated_zeta", "1", 0, 21),
             ("deflated_zeta", "1.5", 0, 4), ("deflated_zeta", "1000", 0, 3),
             ("log_gamma", "1.5", 17, 21), ("deflated_zeta", "1", 17, 21)]
    specs = [(f, Fraction(x), first, end, precision, "HalfEven") for f, x, first, end in specs]
    for mode in MODES:
        for function in ("log_gamma", "deflated_zeta"):
            specs.append((function, Fraction("1.25"), 0, 3, 7, mode))
    result = []
    for function, x, first, end, digits, mode in specs:
        answers = []
        for bits in (1024, 2048):
            ctx.prec, ctx.cap = bits, end + 2
            argument = arb_series([rational(x), 1], prec=ctx.cap)
            series = argument.lgamma() if function == "log_gamma" else argument.zeta(deflate=function == "deflated_zeta")
            answers.append([certified(series[n], digits, mode) for n in range(first, end + 1)])
        assert answers[0] == answers[1]
        result.append(dict(function=function, input=parts(x), first=first, end=end,
                           precision=digits, rounding=mode, expected=answers[0]))
    return dict(oracle="python-flint " + flint.__version__, reference_bits=[1024, 2048], cases=result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--tensor-fixtures", type=Path)
    args = parser.parse_args()
    for limbs in (3, 15):
        tests = Path(__file__).resolve().parent
        filename = f"big_decimal_prefix_{32*(limbs+1)}.json"
        paths = [tests / "fixtures" / filename]
        if args.tensor_fixtures:
            paths.append(args.tensor_fixtures / filename)
        text = json.dumps(generate(limbs), indent=2) + "\n"
        for path in paths:
            if args.check:
                assert path.read_text() == text
            else:
                path.write_text(text)
        print(filename, "certified twice", "copies", len(paths), flush=True)
