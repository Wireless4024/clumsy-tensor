#!/usr/bin/env python3
"""Independent directed-MPFR certificates for analytic Taylor-Green fields.

Uses closed-form derivatives and viscosity identities, not the production jet
algorithm. Trigonometric intervals include input uncertainty via the global
unit Lipschitz bound. Every nonzero reference has agreeing decimal-rounded
endpoints at both 1024 and 2048 bits. No binary64 input staging.
"""
import argparse,json,sys
from fractions import Fraction
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/"clumsy-compute"/"tests"))
from big_decimal_mpfr import Reference,rounded
from mpfr import MP,lib,cmp

REFERENCE=Reference()
BITS=1024
COUNTS={}
def binary(name,a,b,mode):
    out=MP(bits=BITS)
    getattr(lib,"mpfr_"+name)(out.raw,a.raw,b.raw,mode)
    return out
def choose(values,minimum):
    result=values[0]
    for value in values[1:]:
        if (cmp(value.raw,result.raw)<0)==minimum:result=value
    return result

class I:
    def __init__(self,value=0,bounds=None):
        if bounds is not None:self.lo,self.hi=bounds
        elif isinstance(value,I):self.lo,self.hi=value.lo,value.hi
        else:self.lo,self.hi=REFERENCE.import_pair(value if isinstance(value,tuple) else (value,0),BITS)
    @staticmethod
    def cast(value):return value if isinstance(value,I) else I(value)
    def __add__(self,other):
        other=I.cast(other)
        return I(bounds=(binary("add",self.lo,other.lo,3),binary("add",self.hi,other.hi,2)))
    __radd__=__add__
    def __neg__(self):
        lo,hi=MP(bits=BITS),MP(bits=BITS)
        lib.mpfr_neg(lo.raw,self.hi.raw,3);lib.mpfr_neg(hi.raw,self.lo.raw,2)
        return I(bounds=(lo,hi))
    def __sub__(self,other):return self+-I.cast(other)
    def __rsub__(self,other):return I.cast(other)+-self
    def __mul__(self,other):
        other=I.cast(other)
        return I(bounds=tuple(choose([binary("mul",a,b,mode) for a in (self.lo,self.hi)
            for b in (other.lo,other.hi)],mode==3) for mode in (3,2)))
    __rmul__=__mul__
    def __truediv__(self,integer):
        assert isinstance(integer,int) and integer>0
        other=I(integer)
        return I(bounds=tuple(choose([binary("div",a,b,mode) for a in (self.lo,self.hi)
            for b in (other.lo,other.hi)],mode==3) for mode in (3,2)))
    def unary(self,name):
        COUNTS[name]=COUNTS.get(name,0)+1
        lo,hi=MP(bits=BITS),MP(bits=BITS)
        function=getattr(lib,"mpfr_"+name)
        if name=="exp":
            function(lo.raw,self.lo.raw,3);function(hi.raw,self.hi.raw,2)
        else:
            assert name in ("sin","cos")
            function(lo.raw,self.lo.raw,3);function(hi.raw,self.lo.raw,2)
            width=binary("sub",self.hi,self.lo,2)
            lo=binary("sub",lo,width,3);hi=binary("add",hi,width,2)
        return I(bounds=(lo,hi))

BASE=[2,3,-4,6,7,5,4,-2,8]
TAILS=[1,-2,3,-1,2,-3,1,-2,3]
COORDINATES=[(c*10**99+tail,100) for c,tail in zip(BASE,TAILS)]
ROOT=(3*10**99+1,100)
FITTED=(17*10**98+2,100)
NAMES=("field","dt","dx","dy","dxx","dyy")

def fields(parts,nu):
    rows=[]
    for i in range(0,len(parts),3):
        t,x,y=map(I,parts[i:i+3])
        sx,cx=x.unary("sin"),x.unary("cos");sy,cy=y.unary("sin"),y.unary("cos")
        s2x,c2x=(2*x).unary("sin"),(2*x).unary("cos")
        s2y,c2y=(2*y).unary("sin"),(2*y).unary("cos")
        e=(-2*nu*t).unary("exp");e2=e*e
        u=-cx*sy*e;v=sx*cy*e;p=-(c2x+c2y)*e2/4
        j=[[u,v,p],[-2*nu*u,-2*nu*v,-4*nu*p],
            [sx*sy*e,cx*cy*e,s2x*e2/2],[-cx*cy*e,-sx*sy*e,s2y*e2/2],
            [-u,-v,c2x*e2],[-u,-v,c2y*e2]]
        # An independent energy identity avoids copying the runtime u^2+v^2 contraction.
        energy=(1-c2x*c2y)*(-4*nu*t).unary("exp")/2
        rows.append((t,j,energy))
    return rows

def encode(value):
    lower,upper=REFERENCE.exact(value.lo),REFERENCE.exact(value.hi)
    assert lower<=upper
    a,b=rounded(lower,144)[0],rounded(upper,144)[0]
    assert a==b,("uncertified output",a,b)
    return [str(a[0]),a[1]]

def generate(bits):
    global BITS,COUNTS
    BITS=bits;COUNTS={}
    root=I(ROOT);nu=root*root;fitted=I(FITTED);delta=fitted-nu
    rows=fields(COORDINATES,nu)
    result={name:[value for _,jet,_ in rows for value in jet[k]] for k,name in enumerate(NAMES)}
    result["coordinates"]=[I(parts) for parts in COORDINATES]
    result["parameters"]=[root,nu,fitted]
    result["matched_residual"]=[I(0) for _ in COORDINATES]
    result["residual"]=[v for _,jet,_ in rows for v in (2*delta*jet[0][0],2*delta*jet[0][1],I(0))]
    m=sum((a for _,_,a in rows),I(0))/3
    moment=sum((t*a for t,_,a in rows),I(0))/3
    loss=2*delta*delta*m
    result["loss"]=[loss]
    result["gradients"]=[2*root*(-4*delta*m-8*delta*delta*moment),4*delta*m]
    result["viscosity_second"]=[2*root*(-4*m-16*delta*moment),4*m]
    history=[I(0) for _ in range(5)]
    for t,jet,_ in rows:
        u,v,p=jet[0]
        history[0]=history[0]+(-2+4*nu*t)*(u+v)+(-4+16*nu*t)*p
        for k in range(1,5):
            history[k]=history[k]-2*t*(jet[k+1][0]+jet[k+1][1])-4*t*jet[k+1][2]
    result["jet_history"]=[2*root*v for v in history]
    plain_coordinates=fields([(c,1) for c in BASE],nu)
    plain_viscosity=fields(COORDINATES,I((9,2)))
    for name,plain in (("coordinate_tail_delta",plain_coordinates),("viscosity_tail_delta",plain_viscosity)):
        result[name]=[a-b for (_,j,_),(_,q,_) in zip(rows,plain) for a,b in zip(j[0],q[0])]
    plain_delta=I((17,2))-nu
    result["loss_tail_delta"]=[loss-2*plain_delta*plain_delta*m]
    # Check the PDE cancellation independently before assigning its analytic zero reference.
    for _,j,_ in rows:
        u,v,_=j[0]
        residual=[j[1][k]+u*j[2][k]+v*j[3][k]+j[2 if k==0 else 3][2]-nu*(j[4][k]+j[5][k]) for k in (0,1)]
        residual.append(j[2][0]+j[3][1])
        for value in residual:
            lo,hi=REFERENCE.exact(value.lo),REFERENCE.exact(value.hi)
            assert lo<=0<=hi and max(abs(lo),abs(hi))<Fraction(1,10**280)
    for name in ("gradients","viscosity_second","jet_history","coordinate_tail_delta","viscosity_tail_delta","loss_tail_delta"):
        for value in result[name]:
            assert not REFERENCE.exact(value.lo)<=0<=REFERENCE.exact(value.hi),name
    return {name:[encode(value) for value in values] for name,values in result.items()},dict(COUNTS)

def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument("--write",action="store_true")
    args=parser.parse_args();first,counts=generate(1024);second,counts2=generate(2048)
    assert first==second and counts==counts2
    result={"dtype":"DECIMAL512","precision":144,"rounding":"half-even",
        "mpfr_version":REFERENCE.version,"enclosure_bits":[1024,2048],
        "oracle":"directed MPFR; analytic field derivatives and two-viscosity identities; no production jet recurrence",
        "relative_scale":138,"zero_absolute_scale":138,"tail_relative_scale":39,
        "scope":"derivatives at the coordinate expansion point; no finite-step Taylor map or PDE discretization",
        "transcendental_evaluations":counts,"expected":first}
    path=Path(__file__).resolve().parent/"fixtures"/"big_decimal_taylor_green_512.json"
    if args.write:path.write_text(json.dumps(result,separators=(",",":"))+"\n")
    else:
        previous=json.loads(path.read_text())
        for key in ("dtype","precision","rounding","enclosure_bits","relative_scale","zero_absolute_scale","tail_relative_scale","expected"):
            assert previous[key]==result[key],key
    print(json.dumps({"path":str(path),"mpfr":REFERENCE.version,"enclosure_bits":[1024,2048],
        "values":sum(map(len,first.values())),"transcendental_evaluations":counts}))
if __name__=="__main__":main()
