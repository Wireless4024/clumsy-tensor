#!/usr/bin/env python3
"""MPFR interval/dual oracle for the fixed two-step DECIMAL512 neural ODE map.

Uses explicit tanh composition formulas through degree three, rather than the
production slope-convolution recurrence. Every value, gradient and Hessian
direction is enclosed with directed MPFR arithmetic. No binary64 data path.
"""
import argparse
import json
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/"clumsy-compute"/"tests"))
from big_decimal_mpfr import Reference, rounded
from mpfr import MP, lib, cmp

REFERENCE=Reference()
BITS=1024
DIM=14
COUNTS={}
def count(name):
    COUNTS[name]=COUNTS.get(name,0)+1
def binary(name,a,b,mode):
    out=MP(bits=BITS)
    getattr(lib,"mpfr_"+name)(out.raw,a.raw,b.raw,mode)
    return out
def choose(values,minimum):
    result=values[0]
    for value in values[1:]:
        if (cmp(value.raw,result.raw)<0)==minimum:
            result=value
    return result

class I:
    def __init__(self,value=0,bounds=None):
        if bounds is not None:
            self.lo,self.hi=bounds
        elif isinstance(value,I):
            self.lo,self.hi=value.lo,value.hi
        else:
            parts=value if isinstance(value,tuple) else (value,0)
            self.lo,self.hi=REFERENCE.import_pair(parts,BITS)
    @staticmethod
    def cast(value):
        return value if isinstance(value,I) else I(value)
    def __add__(self,other):
        count("add");other=I.cast(other)
        return I(bounds=(binary("add",self.lo,other.lo,3),binary("add",self.hi,other.hi,2)))
    __radd__=__add__
    def __neg__(self):
        count("neg")
        lo,hi=MP(bits=BITS),MP(bits=BITS)
        lib.mpfr_neg(lo.raw,self.hi.raw,3);lib.mpfr_neg(hi.raw,self.lo.raw,2)
        return I(bounds=(lo,hi))
    def __sub__(self,other):
        return self+-I.cast(other)
    def __rsub__(self,other):
        return I.cast(other)+-self
    def __mul__(self,other):
        count("mul");other=I.cast(other)
        return I(bounds=tuple(choose([binary("mul",a,b,mode) for a in (self.lo,self.hi)
            for b in (other.lo,other.hi)],mode==3) for mode in (3,2)))
    __rmul__=__mul__
    def __truediv__(self,other):
        count("div");other=I.cast(other)
        zero=MP(bits=BITS)
        assert cmp(other.lo.raw,zero.raw)>0 or cmp(other.hi.raw,zero.raw)<0
        return I(bounds=tuple(choose([binary("div",a,b,mode) for a in (self.lo,self.hi)
            for b in (other.lo,other.hi)],mode==3) for mode in (3,2)))
    def tanh(self):
        count("tanh")
        lo,hi=MP(bits=BITS),MP(bits=BITS)
        lib.mpfr_tanh(lo.raw,self.lo.raw,3);lib.mpfr_tanh(hi.raw,self.hi.raw,2)
        return I(bounds=(lo,hi))

class D:
    def __init__(self,value,gradient=None,direction=None,hessian=None):
        self.v=I.cast(value)
        self.g=gradient if gradient is not None else [I(0) for _ in range(DIM)]
        self.d=I(0) if direction is None else direction
        self.h=hessian if hessian is not None else [I(0) for _ in range(DIM)]
    @staticmethod
    def cast(value):
        return value if isinstance(value,D) else D(value)
    def __add__(self,other):
        other=D.cast(other)
        return D(self.v+other.v,[a+b for a,b in zip(self.g,other.g)],self.d+other.d,
            [a+b for a,b in zip(self.h,other.h)])
    __radd__=__add__
    def __neg__(self):
        return D(-self.v,[-x for x in self.g],-self.d,[-x for x in self.h])
    def __sub__(self,other):
        return self+-D.cast(other)
    def __rsub__(self,other):
        return D.cast(other)+-self
    def __mul__(self,other):
        other=D.cast(other)
        return D(self.v*other.v,[a*other.v+self.v*b for a,b in zip(self.g,other.g)],
            self.d*other.v+self.v*other.d,
            [a*other.v+b*other.d+self.d*c+self.v*d for a,b,c,d in zip(self.h,self.g,other.g,other.h)])
    __rmul__=__mul__
    def __truediv__(self,integer):
        assert isinstance(integer,int) and integer!=0
        return self*D(I(1)/integer)
    def tanh(self):
        y=self.v.tanh();s=1-y*y;second=-2*y*s
        return D(y,[s*g for g in self.g],s*self.d,
            [second*self.d*g+s*h for g,h in zip(self.g,self.h)])

PARAMETERS=[(125,3),(-2,1),(3*10**99+1,100),(1,1),(-25,2),(4,1),
    (5,2),(-75,3),(2,1),(-1,1),(-3,1),(25,2),(25,3),(-5,2)]
DIRECTIONS=[(n,2) for n in (1,-2,3,-1,2,-3,1,2,-1,3,-2,1,2,-1)]
TARGETS=[[(23125,5),(-315625,6)],[(2625,4),(-33125,5)]]

def rollout(parameters):
    state=[D((2,1)),D((-3,1))]
    time=D(0);step=D((125,3));states=[]
    for _ in range(2):
        a=[state];u=[];y=[]
        for k in range(4):
            inputs=[time if k==0 else D(1 if k==1 else 0),*a[k]]
            uk=[sum((inputs[i]*parameters[2*i+j] for i in range(3)),D(0))+
                (parameters[6+j] if k==0 else D(0)) for j in range(2)]
            u.append(uk)
            if k==0:
                yk=[v.tanh() for v in uk]
                slope=[1-v*v for v in yk]
            elif k==1:
                yk=[slope[j]*u[1][j] for j in range(2)]
            elif k==2:
                yk=[slope[j]*u[2][j]-y[0][j]*slope[j]*u[1][j]*u[1][j] for j in range(2)]
            else:
                yk=[slope[j]*u[3][j]-2*y[0][j]*slope[j]*u[1][j]*u[2][j]+
                    (2*y[0][j]*y[0][j]*slope[j]-slope[j]*slope[j])*u[1][j]*u[1][j]*u[1][j]/3
                    for j in range(2)]
            y.append(yk)
            rhs=[sum((yk[i]*parameters[8+2*i+j] for i in range(2)),D(0))+
                (parameters[12+j] if k==0 else D(0)) for j in range(2)]
            a.append([v/(k+1) for v in rhs])
        state=a[4]
        for k in range(3,-1,-1):
            state=[state[j]*step+a[k][j] for j in range(2)]
        states.append(state);time=time+step
    loss=sum(((states[i][j]-D(TARGETS[i][j]))*(states[i][j]-D(TARGETS[i][j]))
        for i in range(2) for j in range(2)),D(0))/8
    return states,loss

def encode(value):
    lower,upper=REFERENCE.exact(value.lo),REFERENCE.exact(value.hi)
    assert lower<=upper
    a,b=rounded(lower,144)[0],rounded(upper,144)[0]
    assert a==b,("uncertified output",a,b)
    return [str(a[0]),a[1]]

def generate(bits):
    global BITS,DIM,COUNTS
    BITS=bits;DIM=14;COUNTS={}
    parameters=[]
    for i,parts in enumerate(PARAMETERS):
        gradient=[I(int(i==j)) for j in range(DIM)]
        parameters.append(D(I(parts),gradient,I(DIRECTIONS[i])))
    states,loss=rollout(parameters)
    updated=[p.v-I((1,2))*g for p,g in zip(parameters,loss.g)]
    DIM=0
    after,after_loss=rollout([D(v) for v in updated])
    without=list(PARAMETERS);without[2]=(3,1)
    plain,plain_loss=rollout([D(I(v)) for v in without])
    results={
        "states":[v.v for row in states for v in row],"loss":[loss.v],
        "gradients":loss.g,"hvp":loss.h,"direction_gradients":loss.g,
        "parameters_after":updated,"states_after":[v.v for row in after for v in row],
        "loss_after":[after_loss.v],"tail_loss_delta":[loss.v-plain_loss.v],
        "tail_states_delta":[states[i][j].v-plain[i][j].v for i in range(2) for j in range(2)],
    }
    assert REFERENCE.exact(after_loss.v.hi)<REFERENCE.exact(loss.v.lo)
    assert not (REFERENCE.exact(results["tail_loss_delta"][0].lo)<=0<=REFERENCE.exact(results["tail_loss_delta"][0].hi))
    return {key:[encode(v) for v in values] for key,values in results.items()},dict(COUNTS)

def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument("--write",action="store_true")
    args=parser.parse_args()
    first,counts=generate(1024);second,counts2=generate(2048)
    assert first==second and counts==counts2
    result={"dtype":"DECIMAL512","precision":144,"solver_order":4,"steps":2,
        "rounding":"half-even","mpfr_version":REFERENCE.version,"enclosure_bits":[1024,2048],
        "oracle":"MPFR directed intervals; explicit tanh coefficients; forward dual gradient and Hessian direction",
        "acceptance_relative_or_absolute_scale":136,"interval_operations":counts,
        "parameters":[[str(c),s] for c,s in PARAMETERS],
        "directions":[[str(c),s] for c,s in DIRECTIONS],"expected":first}
    path=Path(__file__).resolve().parent/"fixtures"/"big_decimal_neural_ode_512.json"
    if args.write:
        path.write_text(json.dumps(result,separators=(",",":"))+"\n")
    else:
        previous=json.loads(path.read_text())
        for field in ("dtype","precision","solver_order","steps","parameters","directions","expected","acceptance_relative_or_absolute_scale"):
            assert previous[field]==result[field],field
    print(json.dumps({"path":str(path),"mpfr":REFERENCE.version,"enclosure_bits":[1024,2048],
        "values":sum(map(len,first.values())),"interval_operations":counts}))
if __name__=="__main__":
    main()
