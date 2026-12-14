#!/usr/bin/env python3
"""Generate independent MPFR F32 activation corpora for activation_cuda.cpp.

Run from the checkout: python3 clumsy-compute/tests/activation_reference.py
Outputs go to ignored target/compute-variants/math-oracles by default.
References use the defining logistic, sigmoid-weighted and tanh formulas
at 256 and 512 bits, with direct MPFR-to-F32 rounding. They do not call Clumsy.
Only the public positive-minimum-subnormal compatibility rule is applied after
rounding SiLU. The format is documented in VARIANTS.md.
"""
import argparse
import ctypes as C
import math
from pathlib import Path
import random
import struct

from mpfr import MP, P, bind

get_flt = bind("get_flt", C.c_float, P, C.c_int)
version = bind("get_version", C.c_char_p)


def bits(value):
    return struct.unpack("<I", struct.pack("<f", value))[0]


def value(raw):
    return struct.unpack("<f", struct.pack("<I", raw))[0]


def inputs(samples):
    rows = {bits(i / 256) for i in range(-4096, 4097)}
    rows.update(bits(-112 + i / 128) for i in range(4097))
    for center in (-104, -103, -100, -90, -88, -87, -11, -10, -9, -8,
                   -1, 0, 1, 8, 9, 10, 11, 87, 88, 90, 100, 104):
        raw = bits(float(center))
        rows.update((raw + offset) & 0xffffffff for offset in range(-8, 9))
    for raw in (0, 1, 2, 3, 0x7ffffe, 0x7fffff, 0x800000, 0x800001,
                0x7f7fffff, 0x7f800000, 0x7fc00000):
        rows.update((raw, raw | 0x80000000))
    rng = random.Random(0x41435456)
    rows.update(rng.getrandbits(32) for _ in range(samples))
    return sorted(rows)


def references(raw, precision):
    x = value(raw)
    if math.isnan(x):
        return [0x7fc00000] * 3
    if math.isinf(x):
        return ([0, 0x80000000, bits(-1.)] if x < 0 else
                [bits(1.), raw, bits(1.)])
    a = MP(x, bits=precision)
    one = MP(1, bits=precision)
    # These far tails round to their exact F32 limits. This also avoids asking
    # MPFR for an exponential whose exponent exceeds its own allowed range.
    if abs(x) > 1024:
        sigmoid = MP(0 if x < 0 else 1, bits=precision)
        silu = MP(-0.0 if x < 0 else x, bits=precision)
        tanh = MP(-1 if x < 0 else 1, bits=precision)
    else:
        sigmoid = one / (one + a.unary("neg").unary("exp"))
        silu = a * sigmoid
        tanh = a.unary("tanh")
    result = [bits(get_flt(v.raw, 0)) for v in (sigmoid, silu, tanh)]
    if x > 0 and result[1] == 0:
        result[1] = 1
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path(__file__).resolve().parents[2] /
                        "target/compute-variants/math-oracles")
    parser.add_argument("--samples", type=int, default=8192,
                        help="additional deterministic random F32 bit patterns")
    args = parser.parse_args()
    if args.samples < 0:
        parser.error("--samples must be nonnegative")
    rows = inputs(args.samples)
    data = {name: bytearray(b"ACTV\x20\0\0\0") for name in ("sigmoid", "silu", "tanh")}
    for raw in rows:
        expected = references(raw, 256)
        assert expected == references(raw, 512), f"precision disagreement for input {raw:08x}"
        for (name, output), reference in zip(data.items(), expected):
            y = value(reference)
            kind = 0 if math.isnan(y) else 1 if y == 0 or math.isinf(y) else 2
            output.extend(struct.pack("<QQB", raw, reference, kind))
    args.output.mkdir(parents=True, exist_ok=True)
    for name, output in data.items():
        path = args.output / (name + "-f32.bin")
        path.write_bytes(output)
        print(f"{name}: {len(rows)} inputs, MPFR {version().decode()}, 256/512-bit agreement, {path}")


if __name__ == "__main__":
    main()
