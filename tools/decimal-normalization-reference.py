#!/usr/bin/env python3
"""Exact polynomial and certified square-root references, independent of tensor AD.

Reuse only the existing reference generator's rational algebra/decimal encoding.
Physical jets are closed-form derivatives; later producer derivatives use exact
gradient/Hessian algebra and separate nilpotent third-derivative checks.
Norms square and sum exactly before one integer-certified square-root rounding.
"""
from fractions import Fraction as F
from pathlib import Path
from math import isqrt
import argparse
import hashlib
import importlib.util
import json

ROOT=Path(__file__).resolve().parents[1]
DEST=ROOT/'clumsy-tensor/tests/fixtures/decimal_normalization_512.json'
spec=importlib.util.spec_from_file_location('rational_reference',Path(__file__).with_name('decimal-time-grid-reference.py'))
reference=importlib.util.module_from_spec(spec);spec.loader.exec_module(reference)
parts,exact_parts,Dual,Cube=reference.parts,reference.exact_parts,reference.Dual,reference.Cube

def sqrt_parts(value):
    value=F(value);assert value>=0
    if not value:return ['0',0]
    exponent=len(str(value.numerator))-len(str(value.denominator))
    if value<F(10)**exponent:exponent-=1
    scale=143-exponent//2
    numerator=value.numerator*10**max(0,2*scale)
    denominator=value.denominator*10**max(0,-2*scale)
    coefficient=isqrt(numerator//denominator)
    assert coefficient**2*denominator<=numerator<(coefficient+1)**2*denominator
    midpoint=denominator*(2*coefficient+1)**2
    if 4*numerator>midpoint or (4*numerator==midpoint and coefficient%2):coefficient+=1
    while coefficient%10==0:coefficient//=10;scale-=1
    return [str(coefficient),scale]

def field(raw,center,scale):
    a=raw[6]**2;nu=raw[7]**2+F(1,100)
    z=[(r*r-center[i%3])*scale[i%3] for i,r in enumerate(raw[:6])]
    values=[a*q**3 for q in z];residual=[]
    for row in range(2):
        t,x,y=z[3*row:3*row+3]
        residual.extend([3*a*scale[0]*t*t,
            a*t**3*(3*a*scale[1]*x*x)+3*a*scale[2]*y*y-6*nu*a*scale[1]**2*x,raw[0]*0])
    loss=sum(q*q for q in residual)/4
    probe=sum(6*a*scale[i%3]**2*z[i] for i in range(6) if i%3!=0)
    return z,values,residual,loss,probe

def make_case(label,raw,center,scale):
    dual=[Dual.leaf(v,8,i) for i,v in enumerate(raw)]
    z,values,residual,loss,probe=field(dual,center,scale);a=raw[6]**2
    expected={'normalized':[q.v for q in z],'value':[q.v for q in values],
        'residual':[q.v for q in residual],'loss':[loss.v],'jet_probe':[probe.v],
        'gradient_coordinates':loss.g[:6],'gradient_amplitude':[loss.g[6]],'gradient_viscosity':[loss.g[7]],
        'later_viscosity_amplitude':[loss.h[7][6]],'later_viscosity_viscosity':[loss.h[7][7]],
        'jet_gradient_coordinates':probe.g[:6],'jet_gradient_amplitude':[probe.g[6]],
        'jet_mixed_coordinates':probe.h[6][:6],
        'jet_third':[24*sum(scale[i%3]**3*raw[i] for i in range(6) if i%3!=0)]}
    for name,axis,degree in [('dt',0,1),('dx',1,1),('dy',2,1),('dxx',1,2),('dyy',2,2)]:
        expected[name]=[(3*a*scale[axis]*q.v**2 if degree==1 else 6*a*scale[axis]**2*q.v) if i%3==axis else F(0) for i,q in enumerate(z)]
    for axis,name in enumerate(('momentum_u_mse','momentum_v_mse','divergence_mse')):
        expected[name]=[sum(residual[3*row+axis].v**2 for row in range(2))/2]
    # Check the producer derivatives independently from the rational AD algebra.
    assert probe.g[:6]==[12*a*scale[i%3]**3*raw[i] if i%3 else 0 for i in range(6)]
    assert probe.g[6]==12*raw[6]*sum(scale[i%3]**2*z[i].v for i in range(6) if i%3)
    assert probe.h[6][:6]==[24*raw[6]*scale[i%3]**3*raw[i] if i%3 else 0 for i in range(6)]
    selected=[1,6,7];cube=[Cube.leaf(v,selected.index(i) if i in selected else None) for i,v in enumerate(raw)]
    cube_loss=field(cube,center,scale)[3]
    for bit,index in enumerate(selected):assert cube_loss.c[1<<bit]==loss.g[index]
    for i,j in [(0,1),(0,2),(1,2)]:assert cube_loss.c[(1<<i)|(1<<j)]==loss.h[selected[i]][selected[j]]
    third=F(0)
    for i in range(6):
        cube=[Cube(v) for v in raw];cube[i].c[1]=F(1);cube[6].c[2]=cube[6].c[4]=F(1)
        derivative=field(cube,center,scale)[4].c[7]
        assert derivative==(24*scale[i%3]**3*raw[i] if i%3 else 0)
        third+=derivative
    assert third==expected['jet_third'][0]
    exact=expected.copy();encoded={name:[parts(v) for v in values] for name,values in expected.items()}
    encoded['gradient_norm']=[sqrt_parts(sum(v*v for v in loss.g))]
    rational_hash=hashlib.sha256(json.dumps({k:[[str(v.numerator),str(v.denominator)] for v in vals] for k,vals in exact.items()},sort_keys=True).encode()).hexdigest()
    return {'label':label,'raw':[exact_parts(v) for v in raw],'center':[exact_parts(v) for v in center],
        'scale':[exact_parts(v) for v in scale],'expected':encoded,'rational_sha256':rational_hash},exact

def generate():
    tiny=F(1,10**100);raw=[F(2,5),F(3,5),F(4,5),F(7,10),F(9,10),F(11,10),F(4,5),F(3,10)]
    center=[F(1,10),F(-3,10),F(1,5)];scale=[F(2),F(-1,2),F(3)]
    base,plain=make_case('ordinary',raw,center,scale)
    changed=raw.copy();changed[1]+=tiny;changed[6]+=tiny
    centers=center.copy();centers[0]+=tiny;scales=scale.copy();scales[2]+=tiny
    tail,tail_exact=make_case('tail',changed,centers,scales)
    near,_=make_case('near-center',[F(1)]*6+[F(1),F(3,10)],[F(1),F(1)-tiny,F(1)],[F(1,2),F(2),F(-3)])
    zero,_=make_case('zero-jet',[F(1)]*6+[F(1),F(3,10)],[F(1)]*3,[F(2)]*3)
    flat,_=make_case('zero-scale',raw,center,[F(2),F(-1,2),F(0)])
    norms=[]
    def norm(label,values):
        norms.append({'label':label,'inputs':[exact_parts(v) for v in values],'expected':sqrt_parts(sum(v*v for v in values)),'oracle':'exact square sum and integer square-root midpoint'})
    norm('empty',[]);norm('ordinary',[F(-3),F(4)]);norm('sqrt-two',[F(1),F(1)])
    norm('norm-plain',[F(1),F(2)]);norm('norm-tail',[F(1)+tiny,F(2)])
    norm('minimum-coefficient',[F(-(1<<479))])
    norms.append({'label':'scaled-zero','inputs':[['0',-37],['0',1000]],'expected':['0',0],'oracle':'exact zero'})
    norms.append({'label':'noncanonical','inputs':[['1200',3],['-2500',3]],'expected':sqrt_parts(F(769,100)),'oracle':'exact square sum and integer square-root midpoint'})
    for exponent in [-1000,1000,-1500000000,1500000000]:
        norms.append({'label':f'scale-{exponent}','inputs':[['3',exponent],['4',exponent]],'expected':['5',exponent],'oracle':'exact 3^2+4^2=5^2; common decimal exponent'})
    norms.append({'label':'opposite-scale-limits','inputs':[['1',-2147483648],['1',2147483647]],'expected':['1',-2147483648],
        'oracle':'sqrt(1+10^-8589934590) rounds to one at 144 significant digits'})
    # Bound the irrational norm-tail difference via exact rationalization and 200-digit endpoints.
    # Its expected 144-digit value is computed with extra integer-sqrt guard digits by scaling the input.
    def guarded_sqrt(v):
        n,d=v.numerator,v.denominator;factor=10**600;k=isqrt(n*factor//d)
        return F(k,10**300),F(k+1,10**300)
    lo,hi=guarded_sqrt((1+tiny)**2+4);base_lo,base_hi=guarded_sqrt(F(5))
    assert parts(lo-base_hi)==parts(hi-base_lo)
    return {'schema':'decimal-normalization-reference-v1','precision':144,
        'oracle':'exact rational physical jets and producer gradients/Hessians; nilpotent derivative cross-checks; integer-certified square roots',
        'ordinary_relative_tolerance':['1',139],'tail_relative_tolerance':['1',40],
        'cases':[base,tail,near,zero,flat],'norms':norms,
        'tail_differences':{name:[parts(a-b) for a,b in zip(tail_exact[name],plain[name])] for name in ('loss','gradient_amplitude','jet_probe')},
        'norm_tail_difference':parts(lo-base_hi),'rational_derivative_cross_checks':60}

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--check',action='store_true');args=parser.parse_args()
    text=json.dumps(generate(),indent=2,sort_keys=True)+'\n'
    if args.check:assert DEST.read_text()==text,'reference fixture changed'
    else:DEST.write_text(text)
    print(json.dumps({'path':str(DEST),'sha256':hashlib.sha256(text.encode()).hexdigest(),'cases':5,'rational_derivative_cross_checks':60,'checked':args.check}))
