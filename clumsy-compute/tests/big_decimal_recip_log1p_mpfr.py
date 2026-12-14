#!/usr/bin/env python3
"""Direct MPFR Recip/Rsqrt/Log1p certificates, with exact rational tie detection.

Reciprocal/root inputs are normalized before MPFR import so I32 scale endpoints
never become enormous Python integers. Every export is certified at two working
precisions; no production algorithm or destination-rounded sqrt is used.
"""
import argparse,json,math,random,sys
from collections import Counter
from fractions import Fraction
from pathlib import Path
from big_decimal_mpfr import Reference,precision_for,fraction
from big_decimal_elementary_mpfr import rounded,MODES
from mpfr import C,MP,lib,bind
sys.set_int_max_str_digits(0)
BITS=(1024,2048,4096,8192,16384)

def direct_bounds(reference,parts,function,bits):
    inputs=reference.import_pair(parts,bits);outputs=[MP(bits=bits),MP(bits=bits)]
    if function in ("recip","rsqrt"):inputs.reverse()
    one=MP(1,bits=bits)
    for out,x,direction in zip(outputs,inputs,(3,2)):
        if function=="recip":lib.mpfr_div(out.raw,one.raw,x.raw,direction)
        else:getattr(lib,"mpfr_"+("rec_sqrt" if function=="rsqrt" else function))(out.raw,x.raw,direction)
    result=tuple(map(reference.exact,outputs))
    assert result[0]<=result[1]
    return result

def exact_result(parts,function):
    x=fraction(parts)
    if function=="recip":return 1/x
    if function=="log1p":return Fraction(0) if not x else None
    n,d=math.isqrt(x.numerator),math.isqrt(x.denominator)
    return Fraction(d,n) if n*n==x.numerator and d*d==x.denominator else None

def certificate(reference,parts,function,precision,mode):
    shift=0
    if function=="recip":shift=parts[1];parts=(parts[0],0)
    elif function=="rsqrt":
        shift,parity=divmod(parts[1],2);parts=(parts[0],parity)
    exact=exact_result(parts,function) if function!="log1p" or abs(parts[1])<=2000 else None
    accepted=[]
    for bits in BITS:
        lo,hi=direct_bounds(reference,parts,function,bits)
        if exact is not None:
            assert lo<=exact<=hi
            result=rounded(exact,precision,mode)
        else:
            a,b=rounded(lo,precision,mode),rounded(hi,precision,mode)
            if a!=b:continue
            result=a
        accepted.append((bits,result))
        if len(accepted)==2:
            assert accepted[0][1]==result
            c,s=result
            return (c,s-shift if c else 0),"/".join(str(b) for b,_ in accepted)
    raise AssertionError(("uncertified",parts,function,precision,mode,accepted))

def generate(limbs):
    assert bind("set_emin",C.c_int,C.c_long)(-10_000_000_000)==0
    assert bind("set_emax",C.c_int,C.c_long)(10_000_000_000)==0
    reference=Reference();p=precision_for(limbs);tail=18 if limbs==3 else 100
    positive=[("one",(1,0)),("two",(2,0)),("three",(3,0)),("four",(4,0)),
        ("half",(5,1)),("quarter",(25,2)),("ten",(10,0)),("fraction",(125,3)),
        ("double_rounding",(15625,4)),("root_tie",(64,2)),("odd_scale",(3,101)),
        ("tiny",(1,1000)),("huge",(7,-1000)),
        ("raw_max",((1<<(32*limbs-1))-1,p)),("raw_integer",((1<<(32*limbs-1))-1,0))]
    for k in (tail,p-1,p):
        for sign in (-1,1):positive.append((f"near_one_{k}_{sign}",(10**k+sign,k)))
    for s in (-(1<<31),-(1<<31)+1,(1<<31)-2,(1<<31)-1):
        for c in (1,3):positive.append((f"scale_limit_{c}_{s}",(c,s)))
    rng=random.Random(0x512_128_1A)
    for i in range(12):positive.append((f"mixed_{i}",(rng.randrange(1,10**p),rng.randrange(-80,p+81))))
    specs=[]
    for label,parts in positive:
        specs.append(("rsqrt",label,parts,p,"HalfEven"))
        for sign in (-1,1):specs.append(("recip",f"{label}_{sign}",(sign*parts[0],parts[1]),p,"HalfEven"))
    logs=[("zero",(0,0)),("one",(1,0)),("two",(2,0)),("huge",(7,-1000)),
        ("scale_min",(1,-(1<<31))),("raw_max",((1<<(32*limbs-1))-1,p))]
    for sign in (-1,1):
        for label,parts in (("fraction",(125,3)),("half",(5,1)),("tiny",(1,1000)),("tiny_midpoint",(125,p+8))):
            logs.append((f"{label}_{sign}",(sign*parts[0],parts[1])))
        for delta in (-1,1):logs.append((f"half_neighbor_{sign}_{delta}",(sign*(5*10**(p-2)+delta),p-1)))
    for k in (tail,p-1,p):logs.append((f"near_domain_{k}",(-(10**k-1),k)))
    for i in range(8):logs.append((f"mixed_{i}",(rng.randrange(-9*10**(p-1),9*10**(p-1)),p)))
    specs.extend(("log1p",label,parts,p,"HalfEven") for label,parts in logs)
    for mode in MODES:
        for precision in (1,2,7):
            for function,parts_list in (
                ("recip",((8,0),(-8,0),(3,0),(-3,0),(1005,5),(15625,4))),
                ("rsqrt",((64,2),(639999999,9),(640000001,9),(15625,4),(101,6),(2,0))),
                ("log1p",((1,0),(5,1),(-5,1),(-9999999,7),(125,p+8),(-125,p+8)))):
                for index,parts in enumerate(parts_list):specs.append((function,f"round_{index}",parts,precision,mode))
        for sign in (-1,1):specs.append(("log1p",f"directed_tiny_{sign}",(sign,1000),p,mode))
    rows=[];evidence=Counter();encode=lambda x:[str(x[0]),x[1]]
    for function,label,parts,precision,mode in specs:
        result,proof=certificate(reference,parts,function,precision,mode);evidence[proof]+=1
        row={"function":function,"label":label,"input":encode(parts),"precision":precision,"rounding":mode}
        if not -(1<<31)<=result[1]<(1<<31):row["error"]="ScaleOverflow"
        else:row["expected"]=encode(result)
        rows.append(row)
    return {"limbs":limbs,"precision":p,"storage_bits":32*(limbs+1),"mpfr_version":reference.version,
        "enclosures":dict(sorted(evidence.items())),"cases":rows}

def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument("--limbs",type=int,choices=(3,15),required=True)
    parser.add_argument("--write",action="store_true");args=parser.parse_args();result=generate(args.limbs)
    path=Path(__file__).resolve().parent/"fixtures"/f"big_decimal_recip_log1p_{32*(args.limbs+1)}.json"
    if args.write:path.write_text(json.dumps(result,separators=(",",":"))+"\n")
    else:
        saved=json.loads(path.read_text())
        for key in ("limbs","precision","storage_bits","cases"):assert saved[key]==result[key],key
    print(json.dumps({"path":str(path),"cases":len(result["cases"]),"mpfr":result["mpfr_version"],"enclosures":result["enclosures"]}))
if __name__=="__main__":main()
