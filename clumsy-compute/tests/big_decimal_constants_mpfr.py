#!/usr/bin/env python3
"""Independent directed MPFR references for generic decimal constants."""
import argparse,json
from pathlib import Path
from collections import Counter
from big_decimal_mpfr import Reference,BITS,precision_for
from big_decimal_elementary_mpfr import rounded,MODES
from mpfr import C,P,MP,lib,bind
bind("const_log2",C.c_int,P,C.c_int)

FUNCTIONS=("pi","tau","frac_pi_2","frac_pi_4","e","ln_2","ln_10")
def enclosure(reference,function,bits):
    outputs=[MP(bits=bits),MP(bits=bits)]
    for out,mode in zip(outputs,(3,2)):
        if function in ("pi","tau","frac_pi_2","frac_pi_4"):lib.mpfr_const_pi(out.raw,mode)
        elif function=="ln_2":lib.mpfr_const_log2(out.raw,mode)
        else:
            x=MP(1 if function=="e" else 10,bits=bits)
            getattr(lib,"mpfr_exp" if function=="e" else "mpfr_log")(out.raw,x.raw,mode)
    lower,upper=map(reference.exact,outputs)
    if function=="tau":lower*=2;upper*=2
    if function in ("frac_pi_2","frac_pi_4"):
        divisor=2 if function=="frac_pi_2" else 4
        lower/=divisor;upper/=divisor
    return lower,upper

def generate():
    reference=Reference();rows=[];evidence=Counter()
    for limbs in (1,3,9,15,33,40,129):
        for precision in sorted({1,2,7,precision_for(limbs)}):
            for mode in MODES:
                for function in FUNCTIONS:
                    for bits in BITS:
                        lower,upper=enclosure(reference,function,bits)
                        a,b=rounded(lower,precision,mode),rounded(upper,precision,mode)
                        if a==b:break
                    else:raise AssertionError((limbs,precision,mode,function))
                    evidence[str(bits)]+=1
                    rows.append({"limbs":limbs,"precision":precision,"rounding":mode,"function":function,
                        "expected":[str(a[0]),a[1]]})
    return {"mpfr_version":reference.version,"enclosures":dict(evidence),"cases":rows}
def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument("--write",action="store_true")
    args=parser.parse_args();result=generate()
    path=Path(__file__).resolve().parent/"fixtures/big_decimal_constants.json"
    if args.write:path.write_text(json.dumps(result,separators=(",",":"))+"\n")
    else:assert json.loads(path.read_text())["cases"]==result["cases"]
    print(json.dumps({"path":str(path),"cases":len(result["cases"]),"mpfr":result["mpfr_version"],"enclosures":result["enclosures"]}))
if __name__=="__main__":main()
