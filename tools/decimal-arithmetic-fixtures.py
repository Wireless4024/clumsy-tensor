#!/usr/bin/env python3
"""Pack existing independent decimal fixtures for the native arithmetic runner."""
from pathlib import Path
import json,struct
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'target/decimal-arithmetic-20261109'
OUT.mkdir(parents=True,exist_ok=True)
for bits in (128,512):
    source=ROOT/f'clumsy-compute/tests/fixtures/big_decimal_{bits}.json'
    fixture=json.loads(source.read_text());n=fixture['limbs'];rows=fixture['cases']
    def value(parts):
        coefficient=int(parts[0])%(1<<(32*n))
        return coefficient.to_bytes(4*n,'little')+struct.pack('<i',parts[1])
    data=struct.pack('<4sII',b'CDA1',n,len(rows))
    for row in rows:
        for parts in [row['a'],row['b'],*row['expected'][:3]]:data+=value(parts)
    path=OUT/f'cases-{bits}.bin';path.write_bytes(data)
    print(json.dumps({'path':str(path),'source':str(source),'cases':len(rows),'bytes':len(data)}))
