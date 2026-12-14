"""Independent direct-equation Decimal reference, checked at 320/640 digits.

No production coefficients or recurrence are imported. Ordinary optimizer
trajectories use the defining bias-corrected equations; very large counters use
Decimal's independent power implementation. Output rounds only for the fixture.
"""
import argparse
import json
from decimal import Decimal as D, localcontext
from pathlib import Path


def parts(value, precision):
    with localcontext() as context:
        context.prec = precision
        value = +value
    sign, digits, exponent = value.as_tuple()
    coefficient = ''.join(map(str, digits))
    return [('-' if sign and value else '') + coefficient, -exponent]


def reference(work_precision):
    result = {}
    with localcontext() as context:
        context.prec = work_precision
        lr, b1, b2, eps, decay, momentum = map(D, ['0.1', '0.5', '0.25', '1', '0.2', '0.5'])
        adam, nadam, sgd = [], [], []
        p, m, v, x, velocity = D(2), D(0), D(0), D(2), D(0)
        nesterov_p = D(2)
        for step, gradient in enumerate(map(D, [3, -1, 0, 2]), 1):
            m = b1 * m + (1 - b1) * gradient
            v = b2 * v + (1 - b2) * gradient * gradient
            corrected_m, corrected_v = m / (1 - b1 ** step), v / (1 - b2 ** step)
            p = p * (1 - lr * decay) - lr * corrected_m / (corrected_v.sqrt() + eps)
            adam.append((p, m, v))
            corrected_n = b1 * m / (1 - b1 ** (step + 1)) + (1 - b1) * gradient / (1 - b1 ** step)
            nesterov_p = nesterov_p * (1 - lr * decay) - lr * corrected_n / (corrected_v.sqrt() + eps)
            nadam.append((nesterov_p, m, v))
            velocity = momentum * velocity + gradient + decay * x
            x = x - lr * velocity
            sgd.append((x, velocity))
        for key, precision, gap_scale in [('f64', 20, 12), ('28', 28, 20), ('144', 144, 100)]:
            beta = 1 - D(10) ** -gap_scale
            if key == 'f64':
                beta = D.from_float(1.0 - 10.0 ** -gap_scale)
            counts = [1, 17, 2 ** 53 + 1, 2 ** 64 - 1]
            corrections = []
            for count in counts:
                correction = 1 - beta ** count
                corrections.append({'count': count, 'step_size': parts(1 / correction, precision),
                                    'root': parts(correction.sqrt(), precision),
                                    'momentum_scale': parts(beta * correction / (1 - beta ** (count + 1)), precision)})
            result[key] = {'adam': [[parts(v, precision) for v in row] for row in adam],
                           'nadam': [[parts(v, precision) for v in row] for row in nadam],
                           'sgd': [[parts(v, precision) for v in row] for row in sgd],
                           'gap_scale': gap_scale, 'corrections': corrections}
        # Independent two-term binomial witness for the 144-digit large-count
        # case: the third term is <1.1e-243, below the ~1e-224 rounding scale.
        n, q = 2 ** 64 - 1, D('1e-100')
        binomial = D(n) * q - D(n * (n - 1) // 2) * q * q
        assert parts(1 / binomial, 144) == result['144']['corrections'][-1]['step_size']
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--check', action='store_true')
    args = parser.parse_args()
    first, second = reference(320), reference(640)
    assert first == second, 'reference precision disagreement'
    data = {'reference': 'Python Decimal direct equations, identical rounded outputs at 320 and 640 digits', 'cases': second}
    path = Path(__file__).with_name('fixtures') / 'typed_optim.json'
    if args.check:
        assert json.loads(path.read_text()) == data, 'fixture differs from independent regeneration'
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(data, indent=2) + '\n')
    print('Verified three dtype references, four AdamW/NAdamW/SGD steps and twelve exact-counter cases at two precisions')


if __name__ == '__main__':
    main()
