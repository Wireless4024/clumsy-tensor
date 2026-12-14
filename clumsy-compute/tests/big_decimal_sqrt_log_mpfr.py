#!/usr/bin/env python3
"""Directed MPFR certificates for decimal sqrt/log, with exact rational sqrt ties.

Square-root inputs are normalized by an even power of ten before import, so
I32 scale endpoints never require enormous Python integers or binary exports.
Logarithm inputs use a widened MPFR exponent range; their outputs are moderate.
"""
import argparse
import json
import math
import random
from collections import Counter
from pathlib import Path
from big_decimal_mpfr import Reference, BITS, precision_for, fraction
from big_decimal_elementary_mpfr import rounded, MODES
from mpfr import C, MP, lib, bind

def certificate(reference, parts, function, precision, mode):
    shift=0
    if function=="sqrt":
        shift,parity=divmod(parts[1],2)
        parts=(parts[0],parity)
        exact_input=fraction(parts)
        numerator=math.isqrt(exact_input.numerator)
        denominator=math.isqrt(exact_input.denominator)
        exact=(fraction((numerator,0))/denominator if
            numerator*numerator==exact_input.numerator and denominator*denominator==exact_input.denominator else None)
    else:
        exact=0 if parts==(1,0) else None
    for bits in BITS:
        inputs=reference.import_pair(parts,bits)
        outputs=[MP(bits=bits),MP(bits=bits)]
        for out,x,direction in zip(outputs,inputs,(3,2)):
            getattr(lib,"mpfr_"+function)(out.raw,x.raw,direction)
        lower,upper=map(reference.exact,outputs)
        assert lower<=upper
        if exact is not None:
            assert lower<=exact<=upper
            result=rounded(exact,precision,mode)
            evidence="exact_rational"
            break
        a,b=rounded(lower,precision,mode),rounded(upper,precision,mode)
        if a==b:
            result=a;evidence=str(bits);break
    else:
        raise AssertionError(("uncertified",parts,function,precision,mode))
    coefficient,scale=result
    return (coefficient,scale+shift if coefficient else 0),evidence

def generate(limbs):
    # Enough exponent range for decimal I32 scales, with no production dependency.
    assert bind("set_emin",C.c_int,C.c_long)(-10_000_000_000)==0
    assert bind("set_emax",C.c_int,C.c_long)(10_000_000_000)==0
    reference=Reference();p=precision_for(limbs)
    base=[("zero",(0,0)),("one",(1,0)),("two",(2,0)),("four",(4,0)),
        ("half",(5,1)),("quarter",(25,2)),("five",(5,0)),("ten",(10,0)),
        ("exact_fraction",(15625,4)),("odd_exact",(225,2)),("small",(1,101)),
        ("large",(3,-100)),("tiny",(2,1000)),("huge",(7,-1000)),
        ("raw_max",((1<<(32*limbs-1))-1,p)),
        ("raw_extra_digits",((1<<(32*limbs-1))-1,0))]
    for k in (18 if limbs==3 else 100,p-1,p):
        for sign in (-1,1):
            base.append((f"near_one_{k}_{sign}",(10**k+sign,k)))
    for coefficient,scale in ((5,1),(2,0),(5,0)):
        for sign in (-1,1):
            k=p-2
            base.append((f"threshold_{coefficient}_{scale}_{sign}",(coefficient*10**k+sign,k+scale)))
    for scale in (-(1<<31),-(1<<31)+1,(1<<31)-2,(1<<31)-1):
        for coefficient in (1,3):
            base.append((f"scale_limit_{coefficient}_{scale}",(coefficient,scale)))
    rng=random.Random(0x512_128_5106)
    for i in range(16):
        base.append((f"mixed_{i}",(rng.randrange(1,10**p),rng.randrange(-80,p+81))))
    specs=[(label,parts,p,"HalfEven") for label,parts in base]
    for mode in MODES:
        specs.append(("rounding_carry",(990025,4),2,mode))
        for precision in (1,2,7):
            for label,parts in [("tie_even",(15625,4)),("tie_odd",(18225,4)),
                    ("tie_below",(1562499999,9)),("tie_above",(1562500001,9)),
                    ("below_one",(9999,4)),("non_square",(2,0))]:
                specs.append((label,parts,precision,mode))
        for sign in (-1,1):
            specs.append((f"directed_near_one_{sign}",(10**(p-1)+sign,p-1),p,mode))
    rows=[];evidence=Counter()
    for label,parts,precision,mode in specs:
        for function in ("sqrt","log"):
            if function=="log" and not parts[0]:
                continue
            result,proof=certificate(reference,parts,function,precision,mode)
            evidence[proof]+=1
            encode=lambda x:[str(x[0]),x[1]]
            rows.append({"label":label,"input":encode(parts),"precision":precision,"rounding":mode,
                "function":function,"expected":encode(result)})
    return {"limbs":limbs,"precision":p,"storage_bits":32*(limbs+1),
        "mpfr_version":reference.version,"enclosures":dict(sorted(evidence.items())),"cases":rows}

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--limbs",type=int,choices=(3,15),required=True)
    parser.add_argument("--write",action="store_true")
    args=parser.parse_args();result=generate(args.limbs)
    path=Path(__file__).resolve().parent/"fixtures"/f"big_decimal_sqrt_log_{32*(args.limbs+1)}.json"
    if args.write:
        path.write_text(json.dumps(result,separators=(",",":"))+"\n")
    else:
        previous=json.loads(path.read_text())
        for field in ("limbs","precision","storage_bits","cases"):
            assert previous[field]==result[field],field
    print(json.dumps({"path":str(path),"cases":len(result["cases"]),"mpfr":result["mpfr_version"],"enclosures":result["enclosures"]}))
if __name__=="__main__":
    main()
