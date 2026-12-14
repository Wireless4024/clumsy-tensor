#!/usr/bin/env python3
"""MPFR trig certificates widened by input error using the global Lipschitz bound.

Evaluating one directed input endpoint and widening by the entire input interval
is valid across extrema and quadrant boundaries; no production reducer is used.
"""
import argparse,json,random
from pathlib import Path
from fractions import Fraction
from collections import Counter
from big_decimal_mpfr import Reference,BITS,precision_for
from big_decimal_elementary_mpfr import rounded,MODES
from mpfr import MP,lib

def enclosure(reference,parts,function,bits):
    inputs=reference.import_pair(parts,bits)
    a,b=map(reference.exact,inputs)
    outputs=[MP(bits=bits),MP(bits=bits)]
    for out,mode in zip(outputs,(3,2)):
        getattr(lib,"mpfr_"+function)(out.raw,inputs[0].raw,mode)
    lower,upper=map(reference.exact,outputs);delta=b-a
    return max(Fraction(-1),lower-delta),min(Fraction(1),upper+delta)

def pi_parts(reference,multiplier,places,offset=0):
    lo,hi=MP(bits=8192),MP(bits=8192)
    lib.mpfr_const_pi(lo.raw,3);lib.mpfr_const_pi(hi.raw,2)
    low,high=(reference.exact(v)*multiplier*10**places for v in (lo,hi))
    a,b=low.numerator//low.denominator,high.numerator//high.denominator
    assert a==b
    return a+offset,places

def generate(limbs):
    reference=Reference();p=precision_for(limbs)
    base=[("zero",(0,0)),("fraction",(125,3)),("half",(5,1)),("one",(1,0)),("two",(2,0)),("ten",(10,0)),
        ("tiny",(1,p+8)),("far_tiny",(1,1000)),("large",(1,-(40 if limbs==3 else 150))),
        ("raw_max",((1<<(32*limbs-1))-1,0)),("raw_scaled",((1<<(32*limbs-1))-1,p)),
        ("above_one",(10**p+1,p)),("below_one",(10**p-1,p))]
    for multiplier in (Fraction(1,4),Fraction(1,2),Fraction(3,4),Fraction(1),Fraction(5,4),Fraction(3,2),Fraction(7,4),Fraction(2)):
        for delta in (-1,0,1):
            base.append((f"pi_{multiplier}_{delta}",pi_parts(reference,multiplier,p-1,delta)))
    expanded=[]
    for label,parts in base:
        expanded.append((label,parts))
        if parts[0]:expanded.append(("negative_"+label,(-parts[0],parts[1])))
    expanded.append(("signed_min",(-(1<<(32*limbs-1)),p)))
    rng=random.Random(0x512_128_51C05)
    for i in range(8):expanded.append((f"mixed_{i}",(rng.randrange(-10**p,10**p),rng.randrange(0,p+4))))
    specs=[(label,parts,p,"HalfEven") for label,parts in expanded]
    for mode in MODES:
        for sign in (-1,1):
            specs.extend([("directed_fraction",(sign*125,3),7,mode),("unit_low_precision",(sign,0),1,mode),
                ("directed_tiny",(sign*125,p+8),2,mode),
                ("near_quadrant",(sign*pi_parts(reference,Fraction(1,2),p-1)[0],p-1),p,mode)])
        specs.append(("large_low_precision",(1,-(70 if limbs==3 else 250)),7,mode))
    rows=[];evidence=Counter()
    for label,parts,precision,mode in specs:
        for function in ("sin","cos"):
            if parts[0]==0:result=(0,0) if function=="sin" else (1,0);proof="exact_zero"
            else:
                for bits in BITS:
                    lower,upper=enclosure(reference,parts,function,bits)
                    a,b=rounded(lower,precision,mode),rounded(upper,precision,mode)
                    if a==b:result=a;proof=str(bits);break
                else:raise AssertionError(("uncertified",label,parts,precision,mode,function))
            evidence[proof]+=1
            rows.append({"label":label,"input":[str(parts[0]),parts[1]],"precision":precision,
                "rounding":mode,"function":function,"expected":[str(result[0]),result[1]]})
    return {"limbs":limbs,"precision":p,"storage_bits":32*(limbs+1),"mpfr_version":reference.version,
        "enclosures":dict(evidence),"cases":rows}

def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument("--limbs",type=int,choices=(3,15),required=True)
    parser.add_argument("--write",action="store_true");args=parser.parse_args()
    result=generate(args.limbs);path=Path(__file__).resolve().parent/"fixtures"/f"big_decimal_trig_{32*(args.limbs+1)}.json"
    if args.write:path.write_text(json.dumps(result,separators=(",",":"))+"\n")
    else:assert json.loads(path.read_text())["cases"]==result["cases"]
    print(json.dumps({"path":str(path),"cases":len(result["cases"]),"mpfr":result["mpfr_version"],"enclosures":result["enclosures"]}))
if __name__=="__main__":main()
