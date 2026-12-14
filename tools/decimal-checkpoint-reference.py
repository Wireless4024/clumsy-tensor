#!/usr/bin/env python3
"""Exact sampled quadratic updates and restored normalized-field references.

The codec corpus is literal storage, never decimal arithmetic. The update has
an exact closed form; held-out physical fields reuse independent rational and
nilpotent reference algebra, not the production Session or tensor operations.
"""
from fractions import Fraction as F
from pathlib import Path
import argparse
import hashlib
import importlib.util
import json

ROOT=Path(__file__).resolve().parents[1]
DEST=ROOT/'clumsy-tensor/tests/fixtures/decimal_checkpoint_512.json'
spec=importlib.util.spec_from_file_location('normalization_reference',Path(__file__).with_name('decimal-normalization-reference.py'))
reference=importlib.util.module_from_spec(spec);spec.loader.exec_module(reference)
parts=reference.parts
def fraction(pair):return F(int(pair[0]))*F(10)**(-pair[1])
def sample(state):
    mask=(1<<64)-1;state=(state+0x9e3779b97f4a7c15)&mask;z=state
    z=((z^(z>>30))*0xbf58476d1ce4e5b9)&mask;z=((z^(z>>27))*0x94d049bb133111eb)&mask
    return state,1+((z^(z>>31))%2)
def generate():
    source=json.loads((ROOT/'clumsy-tensor/tests/fixtures/decimal_normalization_512.json').read_text());cases=[]
    selected=['normalized','value','dxx','dyy','residual','loss','gradient_coordinates','gradient_amplitude','gradient_viscosity',
        'later_viscosity_amplitude','later_viscosity_viscosity','jet_probe','jet_mixed_coordinates','jet_third']
    for original in source['cases'][:2]:
        raw=[fraction(v) for v in original['raw']];initial=raw.copy();state=0;trace=[]
        for step in range(2):
            state,weight=sample(state);loss=weight*sum(x*x for x in raw)/2;gradient=[weight*x for x in raw]
            raw=[x-F(1,8)*g for x,g in zip(raw,gradient)]
            trace.append({'iteration':step+1,'weight':weight,'rng':state,'loss':parts(loss),
                'gradient':[parts(v) for v in gradient],'state':[parts(v) for v in raw]})
        assert [row['weight'] for row in trace]==[2,1]
        assert raw==[F(21,32)*x for x in initial]
        heldout,_=reference.make_case(original['label']+'-restored',raw,[fraction(v) for v in original['center']],[fraction(v) for v in original['scale']])
        cases.append({'label':original['label'],'initial':original['raw'],'center':original['center'],'scale':original['scale'],
            'trace':trace,'final':[parts(v) for v in raw],'rng':state,'expected':{key:heldout['expected'][key] for key in selected},
            'rational_sha256':heldout['rational_sha256']})
    corpus=[['0',0],['0',-37],['0',-2147483648],['0',2147483647],['1200',3],['-2500',3],
        ['1',1000],['1',-1000],['-1',1000],['-1',-1000],['1',-2147483648],['1',2147483647],
        ['-1',-2147483648],['-1',2147483647],['1'*145,144],[str(-(1<<479)),0],[str((1<<479)-1),0],
        [str(10**100+1),100]]
    return {'schema':'decimal-checkpoint-reference-v1','precision':144,'oracle':'exact sampled quadratic update; rational physical jets and producer gradients with 24 nilpotent crosschecks',
        'ordinary_relative_tolerance':['1',139],'seed':0,'updates':2,'rate':['125',3],
        'codec_pairs':corpus,'cases':cases,'source_fixture_sha256':hashlib.sha256((ROOT/'clumsy-tensor/tests/fixtures/decimal_normalization_512.json').read_bytes()).hexdigest(),
        'rational_derivative_cross_checks':24}
if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--check',action='store_true');args=parser.parse_args()
    text=json.dumps(generate(),indent=2,sort_keys=True)+'\n'
    if args.check:assert DEST.read_text()==text,'reference fixture changed'
    else:DEST.write_text(text)
    print(json.dumps({'path':str(DEST),'sha256':hashlib.sha256(text.encode()).hexdigest(),'cases':2,'weights':[2,1],'final_multiplier':'21/32','rational_derivative_cross_checks':24,'checked':args.check}))
