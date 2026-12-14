#!/usr/bin/env python3
"""Independent trig derivatives, retained Taylor histories and mapped gradients."""
import argparse,json,sys
from pathlib import Path
from fractions import Fraction
from collections import Counter
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/"clumsy-compute/tests"))
from big_decimal_mpfr import Reference,BITS,precision_for,fraction
from big_decimal_elementary_mpfr import rounded
from big_decimal_trig_mpfr import enclosure,pi_parts
from big_decimal_sqrt_log_ad_mpfr import point,add,neg,mul,div,power

def bounds(reference,parts,function,bits):
    if parts[0]==0:return point(0 if function=="sin" else 1)
    return enclosure(reference,parts,function,bits)
def expected(reference,parts,function,parameters,bits):
    s=bounds(reference,parts,"sin",bits);c=bounds(reference,parts,"cos",bits)
    y=s if function=="sin" else c
    d1,d2,d3,d4=(c,neg(s),neg(c),s) if function=="sin" else (neg(s),neg(c),s,c)
    a,b,c=[point(fraction(v)) for v in parameters]
    direction=power(a,2);third=power(c,2)
    return {"forward":y,"d1":d1,"d2":d2,"d3":d3,"d4":d4,
        "vjp":mul(d1,direction),"jvp":mul(d1,direction),
        "seed_history":mul(point(2),mul(a,d1)),"direction_history":mul(point(2),mul(a,d1)),
        "hvp":mul(d2,direction),"hvp_history":mul(point(2),mul(a,d2)),
        "t1":mul(d1,direction),"t2":add(mul(d1,b),div(mul(d2,power(direction,2)),point(2))),
        "t3":add(add(mul(d1,third),mul(d2,mul(direction,b))),div(mul(d3,power(direction,3)),point(6))),
        "t3_a":add(mul(point(2),mul(a,mul(d2,b))),mul(d3,power(a,5))),
        "t3_b":mul(d2,direction),"t3_c":mul(point(2),mul(c,d1)),
        "t3_x":add(add(mul(d2,third),mul(d3,mul(direction,b))),div(mul(d4,power(direction,3)),point(6)))}
def generate(limbs):
    reference=Reference();p=precision_for(limbs);tail=18 if limbs==3 else 100
    parameters=[(2*10**(tail-1)+1,tail),(-3,1),(4,1)]
    specs=[(f"{function}_{label}",parts,function) for label,parts in (("zero",(0,0)),("fraction",(125,3)),("negative",(-25,1))) for function in ("sin","cos")]
    specs.extend([("sin_near_extremum",pi_parts(reference,Fraction(1,2),p-1),"sin"),
        ("cos_near_extremum",pi_parts(reference,Fraction(1),p-1),"cos")])
    evidence=Counter();encode=lambda x:[str(x[0]),x[1]]
    def certify(make):
        for bits in BITS:
            result={}
            for name,(lo,hi) in make(bits).items():
                a,b=rounded(lo,p,"HalfEven"),rounded(hi,p,"HalfEven")
                if a!=b:break
                result[name]=encode(a)
            else:evidence[str(bits)]+=1;return result
        raise AssertionError(("uncertified",name))
    cases=[]
    for label,parts,function in specs:
        answers=certify(lambda bits:expected(reference,parts,function,parameters,bits))
        cases.append({"label":label,"input":encode(parts),"function":function,"parameters":list(map(encode,parameters)),"expected":answers})
    mapped=[]
    for parts in ((-2,0),(-1,0),(0,0),(5,1),(1,0),(2,0)):
        def make(bits):
            s=bounds(reference,parts,"sin",bits);c=bounds(reference,parts,"cos",bits)
            return {"gradient":div(add(c,neg(s)),point(2)),"second":div(neg(add(s,c)),point(2))}
        mapped.append({"input":encode(parts),"expected":certify(make)})
    return {"limbs":limbs,"precision":p,"storage_bits":32*(limbs+1),"mpfr_version":reference.version,"enclosures":dict(evidence),"cases":cases,"mapped":mapped}
def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument("--limbs",type=int,choices=(3,15),required=True)
    parser.add_argument("--write",action="store_true");args=parser.parse_args();result=generate(args.limbs)
    path=Path(__file__).resolve().parent/"fixtures"/f"big_decimal_trig_ad_{32*(args.limbs+1)}.json"
    if args.write:path.write_text(json.dumps(result,separators=(",",":"))+"\n")
    else:
        saved=json.loads(path.read_text())
        assert saved["cases"]==result["cases"] and saved["mapped"]==result["mapped"]
    print(json.dumps({"path":str(path),"cases":len(result["cases"]),"values":sum(len(c["expected"]) for c in result["cases"])+2*len(result["mapped"]),"mpfr":result["mpfr_version"],"enclosures":result["enclosures"]}))
if __name__=="__main__":main()
