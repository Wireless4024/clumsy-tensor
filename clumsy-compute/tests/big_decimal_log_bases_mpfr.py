#!/usr/bin/env python3
"""Direct MPFR Log2/Log10 enclosures and independent exact-power certificates.

Every decimal export agrees at two MPFR precisions. Exact rational powers are
identified independently before integer-result ties are rounded; production's
natural-log/base-constant quotient is not used by this oracle.
"""
import argparse,json,random,sys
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
    for out,x,direction in zip(outputs,inputs,(3,2)):
        getattr(lib,"mpfr_"+function)(out.raw,x.raw,direction)
    result=tuple(map(reference.exact,outputs));assert result[0]<=result[1]
    return result

def exact_result(parts,function):
    coefficient,scale=parts;assert coefficient>0
    if function=="log10":
        text=str(coefficient)
        return Fraction(len(text)-1-scale) if text[0]=="1" and not text[1:].strip("0") else None
    # A power of two's reduced fraction has only binary numerator/denominator.
    # This scale bound excludes enormous decimal powers before constructing one.
    if scale<0 or scale>coefficient.bit_length():return None
    x=fraction(parts);n,d=x.numerator,x.denominator
    return Fraction(n.bit_length()-d.bit_length()) if n&(n-1)==0 and d&(d-1)==0 else None

def certificate(reference,parts,function,precision,mode):
    exact=exact_result(parts,function);accepted=[]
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
            return result,"/".join(str(b) for b,_ in accepted)
    raise AssertionError(("uncertified",parts,function,precision,mode))

def generate(limbs):
    assert bind("set_emin",C.c_int,C.c_long)(-10_000_000_000)==0
    assert bind("set_emax",C.c_int,C.c_long)(10_000_000_000)==0
    reference=Reference();p=precision_for(limbs);tail=18 if limbs==3 else 100
    inputs=[("one",(1,0)),("two",(2,0)),("three",(3,0)),("eight",(8,0)),
        ("half",(5,1)),("fraction",(3,1)),("ten",(10,0)),("tiny",(1,1000)),
        ("huge",(7,-1000)),("noncanonical",(200,2)),("noncanonical_half",(50,2)),
        ("raw_max",((1<<(32*limbs-1))-1,p)),("raw_integer",((1<<(32*limbs-1))-1,0)),
        ("raw_binary_power",(1<<(32*limbs-2),0)),("raw_decimal_power",(10**p,p+7))]
    for k in (tail,p-1,p):
        for sign in (-1,1):inputs.append((f"near_one_{k}_{sign}",(10**k+sign,k)))
    for s in (-(1<<31),-(1<<31)+1,(1<<31)-2,(1<<31)-1):
        for c in (1,3,10**p):inputs.append((f"scale_limit_{c}_{s}",(c,s)))
    rng=random.Random(0x512_128_210)
    for i in range(12):inputs.append((f"mixed_{i}",(rng.randrange(1,10**p),rng.randrange(-80,p+81))))
    specs=[(fn,label,parts,p,"HalfEven") for fn in ("log2","log10") for label,parts in inputs]
    for mode in MODES:
        for precision in (1,2,3,7):
            for fn in ("log2","log10"):
                for i,parts in enumerate(((3,0),(3,1),(1<<25,0),(5**25,25),(1,-125),(1,125))):
                    specs.append((fn,f"round_{i}",parts,precision,mode))
        # Perturb exact-result rounding midpoints using the full input width.
        for fn,center,scale,precision in (("log2",(1<<25)*10**(p-8),p-8,1),
                ("log2",5**25*10**(p-len(str(5**25))),25+p-len(str(5**25)),1),
                ("log10",10**(p-1),p-1-125,2),("log10",10**(p-1),p-1+125,2)):
            for sign in (-1,1):specs.append((fn,f"midpoint_neighbor_{scale}_{sign}",(center+sign,scale),precision,mode))
        for fn in ("log2","log10"):
            for sign in (-1,1):specs.append((fn,f"directed_near_one_{sign}",(10**p+sign,p),p,mode))
    rows=[];evidence=Counter();encode=lambda x:[str(x[0]),x[1]]
    for function,label,parts,precision,mode in specs:
        result,proof=certificate(reference,parts,function,precision,mode);evidence[proof]+=1
        assert -(1<<31)<=result[1]<(1<<31)
        rows.append({"function":function,"label":label,"input":encode(parts),"precision":precision,
            "rounding":mode,"expected":encode(result)})
    return {"limbs":limbs,"precision":p,"storage_bits":32*(limbs+1),"mpfr_version":reference.version,
        "enclosures":dict(sorted(evidence.items())),"cases":rows}

def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument("--limbs",type=int,choices=(3,15),required=True)
    parser.add_argument("--write",action="store_true");args=parser.parse_args();result=generate(args.limbs)
    path=Path(__file__).resolve().parent/"fixtures"/f"big_decimal_log_bases_{32*(args.limbs+1)}.json"
    if args.write:path.write_text(json.dumps(result,separators=(",",":"))+"\n")
    else:
        saved=json.loads(path.read_text())
        for key in ("limbs","precision","storage_bits","cases"):assert saved[key]==result[key],key
    print(json.dumps({"path":str(path),"cases":len(result["cases"]),"mpfr":result["mpfr_version"],"enclosures":result["enclosures"]}))
if __name__=="__main__":main()
