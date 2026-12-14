#!/usr/bin/env python3
"""Regenerate checked-in expansion conversion fixtures with exact rational arithmetic.

Independent oracle: binary-search the ordered positive IEEE bit patterns, compare
exact Fraction distances to the two neighbors, and break ties by the low bit.
It does not use the production accumulator, its bit rounding, or expansion math.
"""
from fractions import Fraction
from pathlib import Path
import argparse
import json
import random

FORMATS = {32: (23, 8, 127), 64: (52, 11, 1023)}
KINDS = {'f32': (32, 1), 'f64': (64, 1), 'fe32x2': (32, 2),
         'fe32x4': (32, 4), 'fe64x2': (64, 2), 'fe64x4': (64, 4)}

def power(exponent):
    return Fraction(1 << exponent) if exponent >= 0 else Fraction(1, 1 << -exponent)

def decode(bits, width):
    fraction, exponent, bias = FORMATS[width]
    sign = -1 if bits >> (width - 1) else 1
    field = (bits >> fraction) & ((1 << exponent) - 1)
    tail = bits & ((1 << fraction) - 1)
    assert field != (1 << exponent) - 1
    return sign * (tail if field == 0 else (1 << fraction) + tail) * power((1 if field == 0 else field) - bias - fraction)

def rounded(value, width):
    fraction, exponent, bias = FORMATS[width]
    sign = (1 << (width - 1)) if value < 0 else 0
    value = abs(value)
    infinity = ((1 << exponent) - 1) << fraction
    maximum = infinity - 1
    max_value = decode(maximum, width)
    # The finite/infinity boundary is half an ulp above MAX, ties to infinity.
    if value >= max_value + power(bias - fraction - 1):
        return sign | infinity
    low, high = 0, maximum
    while low < high:
        middle = (low + high + 1) // 2
        if decode(middle, width) <= value:
            low = middle
        else:
            high = middle - 1
    if low == maximum:
        return sign | low
    a, b = decode(low, width), decode(low + 1, width)
    if value - a > b - value or (value - a == b - value and low & 1):
        low += 1
    return sign | low

def exact(limbs, width):
    fraction, exponent, _ = FORMATS[width]
    infinity = ((1 << exponent) - 1) << fraction
    special = 0
    total = Fraction()
    for bits in limbs:
        magnitude = bits & ((1 << (width - 1)) - 1)
        if magnitude >= infinity:
            special |= 3 if magnitude > infinity else 2 if bits >> (width - 1) else 1
        else:
            total += decode(bits, width)
    return total, special

def result(limbs, source_width, target):
    width, count = KINDS[target]
    fraction, exponent, _ = FORMATS[width]
    infinity = ((1 << exponent) - 1) << fraction
    value, special = exact(limbs, source_width)
    # An exactly zero input keeps the sign of its leading component.
    zero = 1 << (width - 1) if value == 0 and limbs[0] == 1 << (source_width - 1) else 0
    if count == 1:
        bits = (infinity if special == 1 else infinity | (1 << (width - 1)) if special == 2
                else infinity | (1 << (fraction - 1))) if special else rounded(value, width) | zero
        return {'status': 0, 'bits': [f'{bits:0{width//4}x}']}
    if special:
        return {'status': 1, 'bits': []}
    output = [0] * count
    for i in range(count):
        bits = rounded(value, width) | (zero if i == 0 else 0)
        if bits & ((1 << (width - 1)) - 1) == infinity:
            return {'status': 2, 'bits': []}
        output[i] = bits
        component = decode(bits, width)
        if component == 0:
            break
        value -= component
    return {'status': 0, 'bits': [f'{bits:0{width//4}x}' for bits in output]}

def inputs(width, count, rng):
    fraction, exponent, bias = FORMATS[width]
    infinity = ((1 << exponent) - 1) << fraction
    sign = 1 << (width - 1)
    one = bias << fraction
    anchors = [0, sign, 1, sign | 1, (1 << fraction) - 1, 1 << fraction,
               one, one + 1, sign | one, infinity - 1, sign | (infinity - 1),
               infinity, sign | infinity, infinity | 0x42]
    if width == 64:
        anchors.append(rounded(1 + 3 * power(-25), width))
    samples = [[x] + [0] * (count - 1) for x in anchors]
    if count >= 2:
        for pair in [[one, rounded(power(-fraction-1), width)],
                     [one + 1, rounded(power(-fraction-1), width)],
                     [infinity-1, infinity-1], [infinity-1, sign | (infinity-1)],
                     [infinity-1, 1], [infinity, sign | infinity], [1, sign | 1],
                     [rounded(1 + power(-24), width), rounded(power(-54), width)],
                     [rounded(1 + power(-30), width), 0]]:
            samples.append(pair + [0] * (count - 2))
    if count == 4:
        for values in [[1, power(-24), power(-50), 0], [1, power(-70), power(-140), 0]]:
            samples.append([rounded(Fraction(v), width) for v in values])
        samples.append([infinity-1, infinity-1, sign | (infinity-1), sign | (infinity-1)])
    # Deterministic rounding boundaries, including a correction much smaller than
    # the rounding format's minimum subnormal (so no intermediate float suffices).
    if count >= 2:
        half_ulp = rounded(power(bias - fraction - 1), width)
        for correction in [half_ulp - 1, half_ulp, half_ulp + 1]:
            samples.append([infinity - 1, correction] + [0] * (count - 2))
        if width == 64:
            samples.append([rounded(power(-126), width), rounded(-power(-150), width)] + [0] * (count - 2))
    if count == 4:
        samples.extend([[infinity - 1] * 4, [sign | (infinity - 1)] * 4])
        samples.extend([[infinity - 1, half_ulp, 1, 0], [infinity - 1, half_ulp, sign | 1, 0]])
        if width == 64:
            samples.extend([[rounded(power(-126), width), rounded(-power(-150), width), correction, 0]
                            for correction in [1, sign | 1]])
    # Finite broad exponents, clustered half-ulp corrections, and exact cancellation.
    for i in range(48):
        values = []
        for _ in range(count):
            field = rng.randrange((1 << exponent) - 1)
            bits = rng.getrandbits(fraction) | (field << fraction) | (rng.getrandbits(1) << (width - 1))
            values.append(bits)
        if count == 4 and i % 3 == 0:
            values[1] = values[0] ^ sign
        if count >= 2 and i % 3 == 1:
            main = decode(values[0], width)
            correction = power(rng.randrange(1-bias-fraction, bias-fraction))
            values[1] = rounded(correction if main >= 0 else -correction, width)
        samples.append(values)
    return samples

def generate():
    rng = random.Random(0xE32E64)
    records = []
    for source, (width, count) in KINDS.items():
        targets = [target for target in KINDS if target != source and (count > 1 or KINDS[target][1] > 1)]
        for limbs in inputs(width, count, rng):
            records.append({'source': source, 'input': [f'{bits:0{width//4}x}' for bits in limbs],
                            'results': {target: result(limbs, width, target) for target in targets}})
    return {'oracle': 'exact Fraction neighbor distances; nearest/even scalar or sequential exact-residual components'
                      '; an exactly zero input keeps the sign of its leading component',
            'seed': '0xE32E64', 'records': records}

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, default=Path(__file__).resolve().parents[1] / 'clumsy-compute/tests/fixtures/expansion_conversion.json')
    args = parser.parse_args()
    data = generate()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(data, separators=(',', ':')) + '\n')
    print(f'{len(data["records"])} inputs; {sum(len(r["results"]) for r in data["records"])} conversions; {args.output.stat().st_size} bytes')
