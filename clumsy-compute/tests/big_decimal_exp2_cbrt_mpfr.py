#!/usr/bin/env python3
"""Independent MPFR Exp2/Cbrt intervals and exact rational tie certificates.

Cube-root input scales are reduced modulo three before reference evaluation,
so I32 scale endpoints never require huge integers. A binary-search integer
root identifies exact rational cubes independently of production's Newton root.
Every fixture is certified at two MPFR precisions.
"""
import argparse,json,random,sys
from collections import Counter
from fractions import Fraction
from pathlib import Path
from big_decimal_mpfr import Reference,precision_for,fraction
from big_decimal_elementary_mpfr import rounded,MODES
from mpfr import MP,lib
sys.set_int_max_str_digits(0)
BITS=(1024,2048,4096,8192,16384)

def integer_root(n):
    lo,hi=0,1<<((n.bit_length()+2)//3)
    while lo<hi:
        middle=(lo+hi+1)//2
        if middle**3<=n:lo=middle
        else:hi=middle-1
    return lo

def exact_result(parts,function):
    x=fraction(parts)
    if function=="exp2":
        if x.denominator!=1:return None
        k=x.numerator
        return Fraction(1<<k) if k>=0 else Fraction(1,1<<-k)
    negative=x<0;x=abs(x)
    a,b=integer_root(x.numerator),integer_root(x.denominator)
    return Fraction(-a if negative else a,b) if a**3==x.numerator and b**3==x.denominator else None

def direct_bounds(reference,parts,function,bits):
    inputs=reference.import_pair(parts,bits);outputs=[MP(bits=bits),MP(bits=bits)]
    for out,x,direction in zip(outputs,inputs,(3,2)):
        getattr(lib,"mpfr_"+function)(out.raw,x.raw,direction)
    result=tuple(map(reference.exact,outputs));assert result[0]<=result[1]
    return result

def certificate(reference,parts,function,precision,mode):
    offset=0
    if function=="cbrt":
        offset,scale=divmod(parts[1],3);parts=(parts[0],scale)
    exact=exact_result(parts,function);accepted=[]
    for bits in BITS:
        lo,hi=direct_bounds(reference,parts,function,bits)
        if exact is not None:
            assert lo<=exact<=hi
            answer=rounded(exact,precision,mode)
        else:
            a,b=rounded(lo,precision,mode),rounded(hi,precision,mode)
            if a!=b:continue
            answer=a
        result=(answer[0],answer[1]+offset) if answer[0] else (0,0)
        accepted.append((bits,result))
        if len(accepted)==2:
            assert accepted[0][1]==result
            return result,"/".join(str(b) for b,_ in accepted)
    raise AssertionError(("uncertified",parts,function,precision,mode))

def generate(limbs):
    reference=Reference();p=precision_for(limbs);tail=18 if limbs==3 else 100
    common=[("zero",(0,0)),("one",(1,0)),("two",(2,0)),("fraction",(125,3)),
        ("raw_max",((1<<(32*limbs-1))-1,p)),("raw_min",(-(1<<(32*limbs-1)),p)),
        ("binary64_tail",(10**tail+1,tail))]
    inputs={"exp2":common+[("dyadic_exact",(-40 if limbs==3 else -206,0)),
        ("dyadic_midpoint",(-41 if limbs==3 else -207,0)),("dyadic_after",(-42 if limbs==3 else -208,0)),
        ("noncanonical",(200,2)),("range_reduction",(320125,3)),("large",(1000,0)),
        ("tiny",(1,p+30)),("tiny_negative",(-1,p+30))],
        "cbrt":common+[("eight",(8,0)),("negative_cube",(-27,0)),("tiny",(7,1000)),
        ("huge",(3,-1000)),("unrounded_min",(-(1<<(32*limbs-1)),0)),
        ("unrounded_max",((1<<(32*limbs-1))-1,0))]}
    for s in (-(1<<31),-(1<<31)+1,(1<<31)-2,(1<<31)-1):
        for c in (1,-1,7,-7):inputs["cbrt"].append((f"scale_{c}_{s}",(c,s)))
    rng=random.Random(0xCBE2_512)
    for function in inputs:
        for i in range(12):
            c=rng.randrange(-10**p,10**p)
            inputs[function].append((f"mixed_{i}",(c,p if function=="exp2" else rng.randrange(-80,p+81))))
    specs=[(fn,label,parts,p,"HalfEven") for fn,cases in inputs.items() for label,parts in cases]
    for mode in MODES:
        for precision in (1,2,7,p):
            for parts in ((3,1),(-3,1),(-3,0),(-10,0),(117,0),(-59,0)):
                specs.append(("exp2","directed",parts,precision,mode))
            for sign in (-1,1):
                for c in (2,7,8,9,999):specs.append(("cbrt","directed",(sign*c,0),precision,mode))
        # Exact root=1.25, and neighbors distinguish the midpoint sticky bit.
        for sign in (-1,1):
            for delta in (-1,0,1):
                specs.append(("cbrt","midpoint",(sign*(1953125*10**(p-7)+delta),p-1),2,mode))
            specs.append(("exp2","near_zero",(sign,p+30),p,mode))
        for parts in ((-41 if limbs==3 else -207,0),(-42 if limbs==3 else -208,0)):
            specs.append(("exp2","default_dyadic",parts,p,mode))
        # A root carry to a new decimal exponent.
        specs.append(("cbrt","carry",(999,p%3),2,mode))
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
    path=Path(__file__).resolve().parent/"fixtures"/f"big_decimal_exp2_cbrt_{32*(args.limbs+1)}.json"
    if args.write:path.write_text(json.dumps(result,separators=(",",":"))+"\n")
    else:
        saved=json.loads(path.read_text())
        for key in ("limbs","precision","storage_bits","cases"):assert saved[key]==result[key],key
    print(json.dumps({"path":str(path),"cases":len(result["cases"]),"mpfr":result["mpfr_version"],"enclosures":result["enclosures"]}))
if __name__=="__main__":main()
