#!/usr/bin/env python3
"""Independent real-function derivatives and ordinary Taylor coefficients.

Directed MPFR encloses sqrt/log only. Exact rational interval arithmetic derives
all derivative, seed/direction and Taylor expectations, without production code.
"""
import argparse
import json
import math
import sys
from collections import Counter
from fractions import Fraction
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/"clumsy-compute"/"tests"))
from big_decimal_mpfr import Reference, BITS, precision_for, fraction
from big_decimal_elementary_mpfr import rounded
from mpfr import MP, lib

def point(x):
    x=Fraction(x);return (x,x)
def add(a,b):
    return a[0]+b[0],a[1]+b[1]
def neg(a):
    return -a[1],-a[0]
def mul(a,b):
    values=[x*y for x in a for y in b]
    return min(values),max(values)
def div(a,b):
    assert not b[0]<=0<=b[1]
    return mul(a,(1/b[1],1/b[0]))
def power(a,n):
    result=point(1)
    for _ in range(n):result=mul(result,a)
    return result

def function_bounds(reference,parts,function,bits):
    exact=fraction(parts)
    if function=="sqrt":
        n,d=math.isqrt(exact.numerator),math.isqrt(exact.denominator)
        if n*n==exact.numerator and d*d==exact.denominator:return point(Fraction(n,d))
    if function=="log" and exact==1:return point(0)
    inputs=reference.import_pair(parts,bits);outputs=[MP(bits=bits),MP(bits=bits)]
    for out,x,mode in zip(outputs,inputs,(3,2)):
        getattr(lib,"mpfr_"+function)(out.raw,x.raw,mode)
    return tuple(map(reference.exact,outputs))

def expected(reference,parts,function,parameters,bits):
    x=point(fraction(parts));y=function_bounds(reference,parts,function,bits)
    if function=="sqrt":
        derivatives=[div(point(1),mul(point(2),y)),
            div(point(-1),mul(point(4),mul(x,y))),
            div(point(3),mul(point(8),mul(power(x,2),y))),
            div(point(-15),mul(point(16),mul(power(x,3),y)))]
    else:
        derivatives=[div(point(1),x),div(point(-1),power(x,2)),
            div(point(2),power(x,3)),div(point(-6),power(x,4))]
    d1,d2,d3,d4=derivatives
    a,b,c=[point(fraction(v)) for v in parameters]
    direction=power(a,2);third=power(c,2)
    rows={"forward":y,"d1":d1,"d2":d2,"d3":d3,"d4":d4,
        "vjp":mul(d1,direction),"jvp":mul(d1,direction),
        "seed_history":mul(point(2),mul(a,d1)),
        "direction_history":mul(point(2),mul(a,d1)),
        "hvp":mul(d2,direction),"hvp_history":mul(point(2),mul(a,d2)),
        "t1":mul(d1,direction),
        "t2":add(mul(d1,b),div(mul(d2,power(direction,2)),point(2))),
        "t3":add(add(mul(d1,third),mul(d2,mul(direction,b))),div(mul(d3,power(direction,3)),point(6))),
        "t3_b":mul(d2,direction),"t3_c":mul(point(2),mul(c,d1)),
        "t3_a":add(mul(point(2),mul(a,mul(d2,b))),mul(d3,power(a,5)))}
    return rows

def generate(limbs):
    p=precision_for(limbs);tail=18 if limbs==3 else 100
    parameters=[(2*10**(tail-1)+1,tail),(-3,1),(4,1)]
    specs=[("sqrt_four",(4,0),"sqrt"),("sqrt_two",(2,0),"sqrt"),
        ("log_two",(2,0),"log"),("log_fraction",(125,3),"log"),
        ("log_near_one_above",(10**tail+1,tail),"log"),
        ("log_near_one_below",(10**tail-1,tail),"log")]
    reference=Reference();evidence=Counter();cases=[]
    encode=lambda x:[str(x[0]),x[1]]
    for label,parts,function in specs:
        for bits in BITS:
            rows=expected(reference,parts,function,parameters,bits);answers={}
            for name,(lower,upper) in rows.items():
                a,b=rounded(lower,p,"HalfEven"),rounded(upper,p,"HalfEven")
                if a!=b:break
                answers[name]=encode(a)
            else:
                evidence[str(bits)]+=1;break
        else:
            raise AssertionError(("uncertified derivative",label,name))
        cases.append({"label":label,"input":encode(parts),"function":function,
            "parameters":list(map(encode,parameters)),"expected":answers})
    return {"limbs":limbs,"precision":p,"storage_bits":32*(limbs+1),"mpfr_version":reference.version,
        "enclosures":dict(sorted(evidence.items())),"cases":cases}

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--limbs",type=int,choices=(3,15),required=True)
    parser.add_argument("--write",action="store_true")
    args=parser.parse_args();result=generate(args.limbs)
    path=Path(__file__).resolve().parent/"fixtures"/f"big_decimal_sqrt_log_ad_{32*(args.limbs+1)}.json"
    if args.write:path.write_text(json.dumps(result,separators=(",",":"))+"\n")
    else:
        saved=json.loads(path.read_text())
        for field in ("limbs","precision","storage_bits","cases"):assert saved[field]==result[field],field
    print(json.dumps({"path":str(path),"cases":len(result["cases"]),"values":sum(len(c["expected"]) for c in result["cases"]),
        "mpfr":result["mpfr_version"],"enclosures":result["enclosures"]}))
if __name__=="__main__":main()
