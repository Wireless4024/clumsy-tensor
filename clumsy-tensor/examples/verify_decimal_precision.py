"""Check decimal_precision JSON on stdin using only the Python standard library."""
import json
import sys
from decimal import Decimal, localcontext
from fractions import Fraction
from math import factorial
from statistics import median


def references(steps):
    # One exact kick-drift-kick matrix, not a rounded simulation at a wider dtype.
    h = Fraction(1, steps)
    a = 1 - h * h / 2
    b = -h * (1 - h * h / 4)
    q, p = 1, 0
    for _ in range(steps):
        q, p = a * q + h * p, b * q + a * p

    # cos(1), -sin(1). At unit amplitude the omitted terms are bounded by 1/128!.
    cosine = sum(Fraction((-1)**k, factorial(2 * k)) for k in range(64))
    sine = sum(Fraction((-1)**k, factorial(2 * k + 1)) for k in range(64))
    return (q, p), (cosine, -sine)


def error(actual, reference):
    return max(abs(x - y) for x, y in zip(actual, reference, strict=True))


def check(row, digits, steps, batch, discrete, continuous):
    # Check every stored endpoint independently at the working precision. Parsing a
    # shortest F64 string directly as a rational would measure decimal printing too.
    number = Decimal if digits else float
    rounding = total = 0
    with localcontext() as context:
        if digits:
            context.prec = digits
        h = number(1) / steps
        for i, q_text, p_text in zip(range(1, batch + 1), row["q"], row["p"], strict=True):
            q, p = number(i) / batch, number(0)
            for _ in range(steps):
                p -= (h / 2) * q
                q += h * p
                p -= (h / 2) * q
            actual = number(q_text), number(p_text)
            if actual != (q, p):
                raise ValueError(f"oscillator {i}: {actual} != {(q, p)}")
            stored = tuple(map(Fraction, actual))
            amplitude = Fraction(i, batch)
            rounding = max(rounding, error(stored, (amplitude * x for x in discrete)))
            total = max(total, error(stored, (amplitude * x for x in continuous)))
    return rounding, total


def scientific(x):
    return f"{Decimal(x.numerator) / Decimal(x.denominator):.6e}"


def main():
    data = json.load(sys.stdin)
    steps, batch = data["steps"], data["batch"]
    discrete, continuous = references(steps)
    print(f"batch={batch} steps={steps} h=1/{steps} max absolute endpoint errors")
    print("discretization:", scientific(error(discrete, continuous)))
    for name, digits in [("F64", None), ("DECIMAL128", 28), ("DECIMAL512", 144)]:
        row = data[name]
        rounding, total = check(row, digits, steps, batch, discrete, continuous)
        paired = [t / base for t, base in zip(row["ns"], data["F64"]["ns"], strict=True)]
        print(f"{name}: rounding={scientific(rounding)} total={scientific(total)} "
              f"median_us={median(row['ns']) / 1000:.3f} paired_vs_f64={median(paired):.2f}x "
              f"input_bytes={row['input_bytes']} pool_bytes={row['pool_bytes']}")


if __name__ == "__main__":
    main()
