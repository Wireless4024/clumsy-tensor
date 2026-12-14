#!/usr/bin/env python3
"""Independent Recip/Rsqrt/Log1p derivatives and retained Taylor histories.

Closed real derivative formulas and exact rational interval arithmetic derive
the observations. This does not evaluate the production Taylor recurrences.
"""
import argparse,json,sys
from pathlib import Path
from collections import Counter
sys.set_int_max_str_digits(0)
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/"clumsy-compute/tests"))
from big_decimal_mpfr import Reference,precision_for,fraction
from big_decimal_elementary_mpfr import rounded
from big_decimal_recip_log1p_mpfr import BITS,direct_bounds,exact_result
from big_decimal_sqrt_log_ad_mpfr import point,add,neg,mul,div,power

def derivatives(reference,parts,function,bits):
    x=point(fraction(parts));exact=exact_result(parts,function)
    y=point(exact) if exact is not None else direct_bounds(reference,parts,function,bits)
    if function=="recip":
        ds=[div(point(c),power(x,k)) for c,k in ((-1,2),(2,3),(-6,4),(24,5))]
    elif function=="rsqrt":
        ds=[div(mul(point(c),y),mul(point(d),power(x,k))) for c,d,k in ((-1,2,1),(3,4,2),(-15,8,3),(105,16,4))]
    else:
        shifted=add(point(1),x)
        ds=[div(point(c),power(shifted,k)) for c,k in ((1,1),(-1,2),(2,3),(-6,4))]
    return y,ds

def expected(reference,parts,function,parameters,bits):
    y,(d1,d2,d3,d4)=derivatives(reference,parts,function,bits)
    a,b,c=[point(fraction(v)) for v in parameters];direction=power(a,2);third=power(c,2)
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
    specs=[("recip_three",(3,0),"recip"),("recip_negative",(-25,1),"recip"),("recip_exact",(8,0),"recip"),
        ("rsqrt_four",(4,0),"rsqrt"),("rsqrt_two",(2,0),"rsqrt"),
        ("log1p_zero",(0,0),"log1p"),("log1p_fraction",(125,3),"log1p"),("log1p_negative",(-75,2),"log1p"),
        ("log1p_tiny",(1,1000),"log1p"),("log1p_negative_tiny",(-1,1000),"log1p"),
        ("log1p_near_domain",(-(10**tail-1),tail),"log1p"),("log1p_huge",(1,-1000),"log1p")]
    for function in ("recip","rsqrt"):
        specs.extend([(function+"_tail",(10**tail+1,tail),function),
            (function+"_huge",(1,-1000),function),(function+"_tiny",(1,1000),function)])
    evidence=Counter();encode=lambda x:[str(x[0]),x[1]]
    def certify(make):
        accepted=[]
        for bits in BITS:
            result={}
            for name,(lo,hi) in make(bits).items():
                assert lo<=hi
                if name!="forward":assert not lo<=0<=hi,("zero witness",name)
                a,b=rounded(lo,p,"HalfEven"),rounded(hi,p,"HalfEven")
                if a!=b:break
                result[name]=encode(a)
            else:
                accepted.append((bits,result))
                if len(accepted)==2:
                    assert accepted[0][1]==result
                    evidence["/".join(str(b) for b,_ in accepted)]+=1
                    return result
        raise AssertionError(("uncertified",name))
    cases=[]
    for label,parts,function in specs:
        answers=certify(lambda bits:expected(reference,parts,function,parameters,bits))
        cases.append({"label":label,"input":encode(parts),"function":function,"parameters":list(map(encode,parameters)),"expected":answers})
    mapped=[]
    for parts in ((5,1),(1,0),(2,0),(3,0),(4,0),(5,0)):
        def make(bits):
            ds=[derivatives(reference,parts,function,bits)[1] for function in ("recip","rsqrt","log1p")]
            return {name:div(add(add(ds[0][k],ds[1][k]),ds[2][k]),point(2)) for k,name in enumerate(("gradient","second"))}
        mapped.append({"input":encode(parts),"expected":certify(make)})
    return {"limbs":limbs,"precision":p,"storage_bits":32*(limbs+1),"mpfr_version":reference.version,
        "enclosures":dict(sorted(evidence.items())),"cases":cases,"mapped":mapped}

def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument("--limbs",type=int,choices=(3,15),required=True)
    parser.add_argument("--write",action="store_true");args=parser.parse_args();result=generate(args.limbs)
    path=Path(__file__).resolve().parent/"fixtures"/f"big_decimal_recip_log1p_ad_{32*(args.limbs+1)}.json"
    if args.write:path.write_text(json.dumps(result,separators=(",",":"))+"\n")
    else:
        saved=json.loads(path.read_text());assert saved["cases"]==result["cases"] and saved["mapped"]==result["mapped"]
    print(json.dumps({"path":str(path),"cases":len(result["cases"]),"values":sum(len(c["expected"]) for c in result["cases"])+2*len(result["mapped"]),
        "mpfr":result["mpfr_version"],"enclosures":result["enclosures"]}))
if __name__=="__main__":main()
