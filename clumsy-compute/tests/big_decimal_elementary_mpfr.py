#!/usr/bin/env python3
"""Independent MPFR enclosures for registered decimal elementary functions.

Inputs are exact decimal rationals, imported separately downward and upward.
The slope oracle uses 1/cosh(x)^2 rather than production's exponential formula.
Each binary endpoint is exported exactly and rounded with integer arithmetic.
"""
import argparse
import json
import random
from collections import Counter
from fractions import Fraction
from pathlib import Path
from big_decimal_mpfr import Reference, BITS, precision_for, fraction
from mpfr import MP, lib

MODES=("HalfEven","HalfUp","HalfDown","TowardZero","AwayFromZero","TowardPositive","TowardNegative")
FUNCTIONS=("exp","expm1","tanh","tanh_slope")

def rounded(value, precision, mode):
    if not value:
        return (0,0)
    negative=value<0
    numerator,denominator=abs(value.numerator),value.denominator
    exponent=len(str(numerator))-len(str(denominator))
    if (numerator<denominator*10**exponent if exponent>=0 else numerator*10**-exponent<denominator):
        exponent-=1
    scale=precision-1-exponent
    if scale>=0:
        numerator*=10**scale
    else:
        denominator*=10**-scale
    coefficient,remainder=divmod(numerator,denominator)
    if mode.startswith("Half"):
        increment=2*remainder>denominator or (2*remainder==denominator and
            (mode=="HalfUp" or (mode=="HalfEven" and coefficient%2)))
    else:
        increment=bool(remainder) and (mode=="AwayFromZero" or
            (mode=="TowardNegative" and negative) or (mode=="TowardPositive" and not negative))
    coefficient+=int(increment)
    while coefficient and coefficient%10==0:
        coefficient//=10;scale-=1
    return (-coefficient if negative else coefficient,scale)

def enclosure(reference, parts, function, bits):
    if function!="tanh_slope":
        inputs=reference.import_pair(parts,bits)
        outputs=[MP(bits=bits),MP(bits=bits)]
        for out,x,mode in zip(outputs,inputs,(3,2)):
            getattr(lib,"mpfr_"+function)(out.raw,x.raw,mode)
        return tuple(map(reference.exact,outputs))
    inputs=reference.import_pair((abs(parts[0]),parts[1]),bits)
    one=MP(1,bits=bits)
    lower,upper=MP(bits=bits),MP(bits=bits)
    lib.mpfr_cosh(lower.raw,inputs[0].raw,3)
    lib.mpfr_mul(lower.raw,lower.raw,lower.raw,3)
    lib.mpfr_div(upper.raw,one.raw,lower.raw,2)
    lib.mpfr_cosh(lower.raw,inputs[1].raw,2)
    lib.mpfr_mul(lower.raw,lower.raw,lower.raw,2)
    lib.mpfr_div(lower.raw,one.raw,lower.raw,3)
    return reference.exact(lower),reference.exact(upper)

def generate(limbs):
    reference=Reference();precision=precision_for(limbs)
    cases=[("zero",(0,0)),("one",(1,0)),("fraction",(125,3)),("half",(5,1)),
        ("two",(2,0)),("ten",(10,0)),("saturated",(40 if limbs==3 else 200,0)),
        ("far_tail",(100 if limbs==3 else 500,0)),("tiny",(1,precision+8)),
        ("tiny_five",(5,precision+8)),("binary64_tail",(10**(18 if limbs==3 else 100)+1,18 if limbs==3 else 100)),
        ("raw_max",((1<<(32*limbs-1))-1,precision)),
        ("raw_min_magnitude",(1<<(32*limbs-1),precision))]
    expanded=[]
    for label,parts in cases:
        if label!="raw_min_magnitude":
            expanded.append((label,parts))
        if parts[0]:
            expanded.append(("negative_"+label,(-parts[0],parts[1])))
    rng=random.Random(0xDEC1A1_E1E)
    for i in range(8):
        expanded.append(("mixed_"+str(i),(rng.randrange(-10**precision,10**precision),precision)))
    rows=[];evidence=Counter()
    specifications=[(label,parts,precision,"HalfEven") for label,parts in expanded]
    for mode in MODES:
        for sign in (-1,1):
            specifications.extend([
                ("midpoint_tiny",(sign*125,precision+8),2,mode),
                ("directed_fraction",(sign*125,3),7,mode),
                ("directed_saturation",(sign*(100 if limbs==3 else 500),0),precision,mode),
            ])
    for label,parts,p,mode in specifications:
        for function in FUNCTIONS:
            if not parts[0]:
                answer=(1,0) if function in ("exp","tanh_slope") else (0,0)
                evidence["exact_zero_input"]+=1
            else:
                for bits in BITS:
                    lower,upper=enclosure(reference,parts,function,bits)
                    assert lower<=upper
                    a,b=rounded(lower,p,mode),rounded(upper,p,mode)
                    if a==b:
                        answer=a;evidence[str(bits)]+=1;break
                else:
                    raise AssertionError(("uncertified MPFR result",label,parts,p,mode,function))
            encode=lambda x:[str(x[0]),x[1]]
            rows.append({"label":label,"input":encode(parts),"precision":p,"rounding":mode,
                "function":function,"expected":encode(answer)})
    return {"limbs":limbs,"precision":precision,"storage_bits":32*(limbs+1),
        "mpfr_version":reference.version,"enclosures":dict(sorted(evidence.items())),"cases":rows}

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--limbs",type=int,choices=(3,15),required=True)
    parser.add_argument("--write",action="store_true")
    args=parser.parse_args();result=generate(args.limbs)
    path=Path(__file__).resolve().parent/"fixtures"/f"big_decimal_elementary_{32*(args.limbs+1)}.json"
    if args.write:
        path.write_text(json.dumps(result,separators=(",",":"))+"\n")
    else:
        previous=json.loads(path.read_text())
        for field in ("limbs","precision","storage_bits","cases"):
            assert result[field]==previous[field],field
    print(json.dumps({"path":str(path),"cases":len(result["cases"]),"mpfr":result["mpfr_version"],"enclosures":result["enclosures"]}))
if __name__=="__main__":
    main()
