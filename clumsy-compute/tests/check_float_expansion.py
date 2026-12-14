"""Check the precision example's TSV on stdin using exact rational arithmetic.

No third-party dependencies. The finite sample's (base_precision*N - 2)-bit
regression floor is not a promised accuracy bound for arbitrary inputs.
"""
from collections import defaultdict
from fractions import Fraction
import math
import struct
import sys


def decode(text, limbs, encoding):
    values = [struct.unpack('>' + encoding, bytes.fromhex(word))[0] for word in text.split(',')]
    assert len(values) == limbs and all(math.isfinite(value) for value in values)
    return values, sum((Fraction.from_float(value) for value in values), Fraction())


formats = {'F32': ('f', 24, -149, (1, 2, 3, 4, 5)),
           'F64': ('d', 53, -1074, (1, 2, 3, 4, 5, 8, 16, 17))}
measurements = defaultdict(list)
exact = defaultdict(int)
seen = set()
for line in sys.stdin:
    base, limbs, label, op, a_bits, b_bits, c_bits, result_bits = line.split()
    encoding, precision, min_exponent, sizes = formats[base]
    limbs = int(limbs)
    assert limbs in sizes
    case = (base, limbs, label, op)
    assert case not in seen, case
    seen.add(case)
    _, a = decode(a_bits, limbs, encoding)
    _, b = decode(b_bits, limbs, encoding)
    _, c = decode(c_bits, limbs, encoding)
    values, result = decode(result_bits, limbs, encoding)
    for hi, lo in zip(values, values[1:]):
        ulp = math.ldexp(1.0, max(math.frexp(hi)[1] - precision, min_exponent))
        assert (lo == 0.0 if hi == 0.0 else abs(lo) <= ulp / 2), case
    reference = {'add': lambda: a+b, 'sub': lambda: a-b,
                 'mul': lambda: a*b, 'div': lambda: a/b, 'fma': lambda: a*b+c}[op]()
    key = (base, limbs, op)
    if result == reference:
        exact[key] += 1
    else:
        assert reference != 0, (case, 'zero reference was not exact')
        error = abs((result-reference)/reference)
        bits = math.log2(error.denominator)-math.log2(error.numerator)
        assert bits >= precision*limbs-2, (case, bits)
        measurements[key].append(bits)
    if (label == 'equal' and op == 'sub') or (label == 'opposite' and op == 'add'):
        assert result == reference == 0, case
    if label in ('tiny-increment', 'low-limb-cancellation') and op == 'sub':
        assert result == reference, case

assert len(seen) == sum(len(spec[3]) for spec in formats.values()) * 101 * 5, len(seen)
print(f'{len(seen)} finite-sample checks passed against exact rational references.')
print('Worst relative-accuracy bits; exact results excluded from minima.')
print('These are observations, not guaranteed precision or correct rounding.')
print()
print('| Base | Limbs | Add | Subtract | Multiply | Divide | FMA | Approx. decimal digits |')
print('|---|---:|---:|---:|---:|---:|---:|---:|')
for base, (_, _, _, sizes) in formats.items():
    for limbs in sizes:
        worst = []
        for op in ('add', 'sub', 'mul', 'div', 'fma'):
            values = measurements[(base, limbs, op)]
            assert len(values) + exact[(base, limbs, op)] == 101, (base, limbs, op)
            worst.append(min(values) if values else None)
        digits = min(value for value in worst if value is not None) * math.log10(2)
        print(f'| {base} | {limbs} | ' + ' | '.join(f'{value:.2f}' if value is not None else 'all exact' for value in worst)
              + f' | {digits:.2f} |')
