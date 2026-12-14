#!/usr/bin/env python3
"""Exact rational references for the finite P3 timed-field map, not an ODE solver.

The local polynomial is read directly from y*exp(a*t*h+a*h*h/2).
Full gradient/Hessian chain rules and a separate eight-term nilpotent algebra
cross-check the selected derivatives. No tensor recurrence or binary floats
participate. Exports are rounded once, to 144 significant decimal digits.
"""
from fractions import Fraction as F
from pathlib import Path
import argparse
import hashlib
import json
import sys

sys.set_int_max_str_digits(100000)

ROOT=Path(__file__).resolve().parents[1]
DEST=ROOT/'clumsy-tensor/tests/fixtures/decimal_time_grid_512.json'

def parts(value,precision=144):
    value=F(value)
    if not value:return ['0',0]
    sign=-1 if value<0 else 1;n,d=abs(value.numerator),value.denominator
    exponent=len(str(n))-len(str(d))
    if (F(n,d)<F(10)**exponent):exponent-=1
    scale=precision-1-exponent
    numerator=n*10**max(0,scale);denominator=d*10**max(0,-scale)
    coefficient,remainder=divmod(numerator,denominator)
    if 2*remainder>denominator or (2*remainder==denominator and coefficient%2):coefficient+=1
    while coefficient%10==0:coefficient//=10;scale-=1
    return [str(sign*coefficient),scale]

def exact_parts(value):
    value=F(value);denominator=value.denominator;twos=fives=0
    while denominator%2==0:denominator//=2;twos+=1
    while denominator%5==0:denominator//=5;fives+=1
    assert denominator==1
    scale=max(twos,fives)
    return [str(value.numerator*2**(scale-twos)*5**(scale-fives)),scale]

class Dual:
    def __init__(self,value,gradient,hessian):self.v=F(value);self.g=gradient;self.h=hessian
    @classmethod
    def constant(cls,value,n):return cls(value,[F(0)]*n,[[F(0)]*n for _ in range(n)])
    @classmethod
    def leaf(cls,value,n,i):
        result=cls.constant(value,n);result.g[i]=F(1);return result
    def lift(self,other):return other if isinstance(other,Dual) else self.constant(other,len(self.g))
    def __add__(self,other):
        other=self.lift(other);n=len(self.g)
        return Dual(self.v+other.v,[self.g[i]+other.g[i] for i in range(n)],
            [[self.h[i][j]+other.h[i][j] for j in range(n)] for i in range(n)])
    __radd__=__add__
    def __neg__(self):return self*-1
    def __sub__(self,other):return self+-self.lift(other)
    def __mul__(self,other):
        other=self.lift(other);n=len(self.g)
        return Dual(self.v*other.v,[self.g[i]*other.v+self.v*other.g[i] for i in range(n)],
            [[self.h[i][j]*other.v+self.g[i]*other.g[j]+self.g[j]*other.g[i]+self.v*other.h[i][j]
              for j in range(n)] for i in range(n)])
    __rmul__=__mul__
    def reciprocal(self):
        n=len(self.g);first=-1/self.v**2;second=2/self.v**3
        return Dual(1/self.v,[first*x for x in self.g],
            [[first*self.h[i][j]+second*self.g[i]*self.g[j] for j in range(n)] for i in range(n)])
    def __truediv__(self,other):return self*self.lift(other).reciprocal()
    def __pow__(self,power):
        result=self.constant(1,len(self.g))
        for _ in range(power):result=result*self
        return result

class Cube:
    """Three distinct infinitesimals with each squared infinitesimal equal to zero."""
    def __init__(self,value):self.c=[F(value)]+[F(0)]*7
    @classmethod
    def leaf(cls,value,bit):
        result=cls(value)
        if bit is not None:result.c[1<<bit]=F(1)
        return result
    def lift(self,other):return other if isinstance(other,Cube) else Cube(other)
    def __add__(self,other):
        other=self.lift(other);result=Cube(0);result.c=[a+b for a,b in zip(self.c,other.c)];return result
    __radd__=__add__
    def __neg__(self):return self*-1
    def __sub__(self,other):return self+-self.lift(other)
    def __mul__(self,other):
        other=self.lift(other);result=Cube(0)
        for i,a in enumerate(self.c):
            for j,b in enumerate(other.c):
                if not i&j:result.c[i|j]+=a*b
        return result
    __rmul__=__mul__
    def reciprocal(self):
        base=self.c[0];u=(self-base)*(1/base)
        return (Cube(1)-u+u*u-u*u*u)*(1/base)
    def __truediv__(self,other):return self*self.lift(other).reciprocal()
    def __pow__(self,power):
        result=Cube(1)
        for _ in range(power):result=result*self
        return result

def timed_coefficients(a,t,y):
    return [y,a*t*y,(a+a*a*t*t)*y/2,(3*a*a*t+a*a*a*t*t*t)*y/6]

def finite_map(raw,mode):
    a=raw[0]**2;y=raw[1]**2;start=raw[2]**2+a/5
    controls=[r*r+F(1,100) for r in raw[3:(4 if mode=='uniform' else 6)]]
    requested=None;weights=[]
    if mode=='normalized':
        weights=controls;requested=start+raw[6]**2+F(1,5)
        intervals=[(requested-start)*(w/sum(weights)) for w in weights]
    else:intervals=controls*3 if mode=='uniform' else controls
    points=[start]
    for i,step in enumerate(intervals):points.append(start+(i+1)*step if mode=='uniform' else points[-1]+step)
    states=[y];coefficients=[]
    for t,step in zip(points,intervals):
        local=timed_coefficients(a,t,states[-1]);coefficients.append(local)
        states.append(sum(value*step**k for k,value in enumerate(local)))
    return states,coefficients,points,intervals,requested,weights

def make_case(mode,tail):
    inputs=[F('0.7')+(F(1,10**100) if tail else 0),F('0.8'),F('0.3'),F('0.2')]
    if mode!='uniform':inputs.extend([F('0.3'),F('0.4')])
    if mode=='normalized':inputs.append(F('0.7'))
    n=len(inputs);raw=[Dual.leaf(x,n,i) for i,x in enumerate(inputs)]
    states,coefficients,points,intervals,requested,weights=finite_map(raw,mode)
    loss=states[-1]**2;seed=F('0.35');early,late=(2,3) if mode=='uniform' else (3,5)
    selected=[0,early,late]
    cube_raw=[Cube.leaf(x,selected.index(i) if i in selected else None) for i,x in enumerate(inputs)]
    cube=finite_map(cube_raw,mode)[0][-1]**2
    for bit,index in enumerate(selected):assert cube.c[1<<bit]==loss.g[index]
    for i,j in [(0,1),(0,2),(1,2)]:assert cube.c[(1<<i)|(1<<j)]==loss.h[selected[i]][selected[j]]
    assert all(x!=0 for x in loss.g) and loss.h[early][late]!=0 and cube.c[7]!=0
    expected={f'state_{i}':x.v for i,x in enumerate(states)}
    expected.update({f'coefficient_{i}_{k}':x.v for i,row in enumerate(coefficients) for k,x in enumerate(row)})
    expected.update({'loss':loss.v,'mixed':loss.h[early][late],'third':cube.c[7],
        'seed_history':2*seed*sum((i+1)*x for i,x in enumerate(loss.g))})
    for i in range(n):
        expected[f'gradient_{i}']=loss.g[i]
        expected[f'hvp_{i}']=seed**2*sum((j+1)*loss.h[i][j] for j in range(n))
        expected[f'endpoint_gradient_{i}']=points[-1].g[i]
    if mode=='explicit':
        expected['future_interval_1']=states[1].g[4];expected['future_interval_2']=states[1].g[5]
        assert expected['future_interval_1']==expected['future_interval_2']==0
    rational_hash=hashlib.sha256(json.dumps({k:[str(v.numerator),str(v.denominator)] for k,v in expected.items()},sort_keys=True).encode()).hexdigest()
    grid={'points':[parts(v.v) for v in points],'intervals':[parts(v.v) for v in intervals],
        'elapsed':[parts(sum(v.v for v in intervals[:i])) for i in range(1,4)],
        'requested_terminal':None if requested is None else parts(requested.v),'weights':[parts(w.v) for w in weights]}
    return {'label':mode+('-tail' if tail else '-plain'),'mode':mode,'tail':tail,'inputs':[exact_parts(x) for x in inputs],
        'seed':exact_parts(seed),'early':early,'late':late,'expected':{k:parts(v) for k,v in expected.items()},
        'grid':grid,'rational_sha256':rational_hash},expected

def generate():
    cases=[];deltas=[]
    assert timed_coefficients(F(1),F(1),F(1))==[F(1),F(1),F(1),F(2,3)]
    for mode in ['uniform','explicit','normalized']:
        plain,base=make_case(mode,False);tail,changed=make_case(mode,True);cases.extend([plain,tail])
        deltas.append({'mode':mode,**{name:parts(changed[name]-base[name]) for name in ['loss','gradient_0']}})
    return {'schema':'decimal-time-grid-reference-v1','precision':144,'order':3,'steps':3,
        'oracle':'exact Fraction finite P3 map; full gradient/Hessian cross-checked by independent nilpotent algebra',
        'ordinary_relative_tolerance':['1',139],'tail_relative_tolerance':['1',40],
        'constructors':[['1200',3],['-2500',3],['1',1000],['1',-1000],['1'*145,144],['0',-37],
            [str(-(1<<479)),0],[str((1<<479)-1),0]],
        'unit':{name:parts(value) for name,value in {'coefficient_3':F(2,3),'gradient_a':F(3,2),
            'gradient_t':F(1),'mixed_a_t':F(5,2),'zero_coefficient_1':F(0),'zero_time_history':F(1),
            'zero_coefficient_3':F(0),'zero_third_time_history':F(1,2),'vector_loss':F(20,9),
            'vector_gradient_a':F(10),'vector_gradient_t':F(20,3),'vector_mixed_a_t':F(95,3)}.items()},
        'cases':cases,'tail_differences':deltas}

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--check',action='store_true');args=parser.parse_args()
    text=json.dumps(generate(),indent=2,sort_keys=True)+'\n'
    if args.check:assert DEST.read_text()==text,'reference fixture changed'
    else:DEST.write_text(text)
    print(json.dumps({'path':str(DEST),'sha256':hashlib.sha256(text.encode()).hexdigest(),'cases':6,'rational_derivative_cross_checks':36,'checked':args.check}))
