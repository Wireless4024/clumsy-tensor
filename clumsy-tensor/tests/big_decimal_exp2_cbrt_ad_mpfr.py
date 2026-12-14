#!/usr/bin/env python3
"""Independent Exp2/Cbrt derivatives and retained Taylor histories.

MPFR supplies directed primals and ln(2). Closed real derivatives and rational
interval arithmetic certify values independently of production's recurrences.
"""
import argparse,json,sys
from pathlib import Path
from collections import Counter
sys.set_int_max_str_digits(0)
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/"clumsy-compute/tests"))
from big_decimal_mpfr import Reference,precision_for,fraction
from big_decimal_elementary_mpfr import rounded
from big_decimal_exp2_cbrt_mpfr import BITS,direct_bounds,exact_result
from big_decimal_sqrt_log_ad_mpfr import point,add,mul,div,power

def derivatives(reference,parts,function,bits):
    x=point(fraction(parts));exact=exact_result(parts,function)
    y=direct_bounds(reference,parts,function,bits)
    if exact is not None:
        assert y[0]<=exact<=y[1]
        y=point(exact)
    if function=="exp2":
        base=direct_bounds(reference,(2,0),"log",bits)
        ds=[mul(y,power(base,k)) for k in range(1,5)]
    else:
        ds=[div(mul(point(c),y),mul(point(d),power(x,k))) for c,d,k in ((1,3,1),(-2,9,2),(10,27,3),(-80,81,4))]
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
    inputs={"exp2":[("zero",(0,0)),("one",(1,0)),("negative",(-3,0)),("fraction",(3,1)),
        ("tail",(10**tail+1,tail)),("large",(1000,0)),("tiny",(1,p+8))],
        "cbrt":[("one",(1,0)),("two",(2,0)),("eight",(8,0)),("negative",(-27,0)),
        ("negative_fraction",(-125,3)),("fraction",(3,1)),("huge",(1,-1000)),
        ("tiny",(-1,1000)),("tail",(10**tail+1,tail))]}
    specs=[(function+"_"+label,parts,function) for function,cases in inputs.items() for label,parts in cases]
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
    for parts in ((-8,0),(-2,0),(-125,3),(125,3),(2,0),(8,0)):
        def make(bits):
            ds=[derivatives(reference,parts,function,bits)[1] for function in ("exp2","cbrt")]
            return {name:div(add(ds[0][k],ds[1][k]),point(2)) for k,name in enumerate(("gradient","second"))}
        mapped.append({"input":encode(parts),"expected":certify(make)})
    return {"limbs":limbs,"precision":p,"storage_bits":32*(limbs+1),"mpfr_version":reference.version,
        "enclosures":dict(sorted(evidence.items())),"cases":cases,"mapped":mapped}

def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument("--limbs",type=int,choices=(3,15),required=True)
    parser.add_argument("--write",action="store_true");args=parser.parse_args();result=generate(args.limbs)
    path=Path(__file__).resolve().parent/"fixtures"/f"big_decimal_exp2_cbrt_ad_{32*(args.limbs+1)}.json"
    if args.write:path.write_text(json.dumps(result,separators=(",",":"))+"\n")
    else:
        saved=json.loads(path.read_text())
        for key in ("limbs","precision","storage_bits","cases","mapped"):assert saved[key]==result[key],key
    print(json.dumps({"path":str(path),"cases":len(result["cases"]),"values":sum(len(c["expected"]) for c in result["cases"])+2*len(result["mapped"]),
        "mpfr":result["mpfr_version"],"enclosures":result["enclosures"]}))
if __name__=="__main__":main()
