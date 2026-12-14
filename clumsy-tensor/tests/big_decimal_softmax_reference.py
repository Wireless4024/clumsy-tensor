"""Independent softmax calculus using Python Decimal, not production Tensor code.

Evaluate with 80 guard digits, then round to each registered decimal precision.
Run this file to regenerate the adjacent fixtures, or pass --check to verify them.
"""
import argparse
import json
from decimal import Decimal as D, localcontext
from pathlib import Path


def probabilities(row):
    maximum = max(row)
    exponentials = [(x - maximum).exp() for x in row]
    total = sum(exponentials)
    return [x / total for x in exponentials]


def dot(a, b):
    return sum(x * y for x, y in zip(a, b))


def taylor_row(x, v, quadratic):
    # Independently expand exponentials, then divide formal power series.
    exponentials = []
    for base, linear, curve in zip(x, v, quadratic):
        coefficients = [base, linear, curve, D(0)]
        e = [base.exp()]
        for k in range(1, 4):
            e.append(sum(j * coefficients[j] * e[k - j] for j in range(1, k + 1)) / k)
        exponentials.append(e)
    denominator = [sum(e[k] for e in exponentials) for k in range(4)]
    result = []
    for e in exponentials:
        y = [e[0] / denominator[0]]
        for k in range(1, 4):
            y.append((e[k] - sum(denominator[j] * y[k - j] for j in range(1, k + 1))) / denominator[0])
        result.append(y)
    return result


def fixture(precision, offset, tail):
    def parts(x):
        with localcontext() as context:
            context.prec = precision
            sign, digits, exponent = (+x).as_tuple()
        coefficient = ''.join(map(str, digits))
        return [('-' if sign and x else '') + coefficient, -exponent]

    def values(xs):
        return [parts(x) for x in xs]

    with localcontext() as context:
        context.prec = precision + 80
        x = list(map(D, ['0.25', '-0.5', '1.25', '-1.5', '0.75', '2']))
        g = list(map(D, ['0.5', '-1', '2', '0', '0', '0']))
        v = list(map(D, ['1', '-2', '0.5', '0.25', '-0.75', '1.5']))
        quadratic = list(map(D, ['0.5', '0.25', '-0.25', '-0.5', '0.75', '0']))
        taylor = [y for start in [0, 3] for y in taylor_row(x[start:start + 3], v[start:start + 3], quadratic[start:start + 3])]
        forward, reverse, tangent, hessian = [], [], [], []
        third = D(0)
        for start in [0, 3]:
            p = probabilities(x[start:start + 3])
            seed, direction = g[start:start + 3], v[start:start + 3]
            mean, velocity = dot(p, seed), dot(p, direction)
            a = [d - velocity for d in direction]
            q = [y * (s - mean) for y, s in zip(p, seed)]
            covariance = dot(q, a)
            variance = dot(p, [d * d for d in a])
            moment = dot(p, [d ** 3 for d in a])
            forward.extend(p)
            reverse.extend(q)
            tangent.extend(y * d for y, d in zip(p, a))
            hessian.extend(y * ((s - mean) * d - covariance) for y, s, d in zip(p, seed, a))
            third += sum(y * s * (d ** 3 - 3 * d * variance - moment) for y, s, d in zip(p, seed, a))
        large, tiny = D(10) ** offset, D(10) ** -tail
        rows = [[large + D('0.375'), large + D('0.375'), large - D('0.5')],
                [D(0), tiny, -tiny], [D(0), D(-20), D(-40)]]
        return dict(precision=precision, input=values(x), seed=values(g), direction=values(v),
                    forward=values(forward), vjp=values(reverse), jvp=values(tangent),
                    hvp=values(hessian), third=values([third]), quadratic=values(quadratic),
                    taylor=[values([y[k] for y in taylor]) for k in range(4)],
                    extra_input=values([x for row in rows for x in row]),
                    extra_forward=values([x for row in rows for x in probabilities(row)]))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check', action='store_true')
    args = parser.parse_args()
    for width, precision, offset, tail in [(128, 28, 20, 18), (512, 144, 100, 100)]:
        path = Path(__file__).parent / 'fixtures' / f'big_decimal_softmax_{width}.json'
        text = json.dumps(fixture(precision, offset, tail), indent=2) + '\n'
        if args.check:
            assert path.read_text() == text, f'stale fixture: {path}'
        else:
            path.write_text(text)
        print(f'{path.name}: OK')
