#!/usr/bin/env python3
"""Independent staged decimal GEMM references: rational, MPFR and Python decimal.

Stored coefficients are widened before products. The work context is 2*N+3
limbs with I64 scale; each product and running sum round half-even there, and
the completed dot rounds to the output context. This is not an exact-dot oracle.
"""
import argparse
import json
import random
from collections import Counter
from decimal import localcontext, ROUND_HALF_EVEN
from fractions import Fraction
from pathlib import Path
from big_decimal_mpfr import Reference, BITS, decimal, fraction, rounded, precision_for, exact_operation

def checked(reference, a, b, operation, precision, evidence):
    exact = exact_operation(a, b, operation)
    answer, tie = rounded(exact, precision)
    for bits in BITS:
        lower, upper = reference.enclosure(a, b, operation, bits)
        assert lower <= exact <= upper
        if exact == 0:
            evidence["exact_zero"] += 1
            break
        if rounded(lower, precision)[0] == answer == rounded(upper, precision)[0]:
            evidence[str(bits)] += 1
            break
        if tie:
            evidence["exact_decimal_tie"] += 1
            break
    else:
        raise AssertionError(("unresolved enclosure", a, b, operation, precision))
    with localcontext() as context:
        context.prec, context.rounding = precision, ROUND_HALF_EVEN
        x, y = decimal(a), decimal(b)
        independent = x*y if operation == "mul" else x+y
    assert Fraction(independent) == fraction(answer)
    return answer

def generate(limbs):
    reference = Reference()
    precision, work = precision_for(limbs), precision_for(2*limbs+3)
    tail, gap = (18, 40) if limbs == 3 else (100, 200)
    maximum, minimum = (1 << (32*limbs-1))-1, -(1 << (32*limbs-1))
    c = 35*10**27 if limbs == 3 else 15*10**143
    cases = [
        ("wide_product_tail", [(10**tail+1,tail),(-1,0)], [(10**tail+1,tail),(10**tail+2,tail)]),
        ("wide_sum_residue", [(1,-gap),(1,0),(-1,-gap)], [(1,0)]*3),
        ("full_coefficient_products", [(c+1,0),(-c,0)], [(c+1,0),(c+2,0)]),
        ("raw_product_cancellation", [(maximum,0),(-maximum,0),(-maximum,0)], [(maximum,0),(maximum-1,0),(1,0)]),
        ("signed_minimum", [(minimum,0)], [(-1,0)]),
        ("finite_guard_capacity", [(1,-work-2),(1,0),(-1,-work-2)], [(1,0)]*3),
        ("empty_dot", [], []),
    ]
    for sign in [-1,1]:
        for tail_value in [5,15]:
            cases.append((f"final_tie_{sign}_{tail_value}",[(sign*10**precision,0),(sign*tail_value,0)],[(1,0)]*2))
    rng = random.Random(0xDEC1A1_6E44)
    for i in range(24):
        k = 1+i%7
        left=[(rng.randrange(minimum,maximum+1),rng.randrange(-240,241)) for _ in range(k)]
        right=[(rng.randrange(minimum,maximum+1),rng.randrange(-240,241)) for _ in range(k)]
        cases.append((f"mixed_{i}",left,right))
    evidence, rows = Counter(), []
    for label,left,right in cases:
        assert len(left)==len(right)
        assert all(minimum<=coefficient<=maximum for coefficient,_ in left+right)
        total=(0,0)
        for a,b in zip(left,right):
            product=checked(reference,a,b,"mul",work,evidence)
            total=checked(reference,total,product,"add",work,evidence)
        answer=checked(reference,total,(0,0),"add",precision,evidence)
        exact=sum((fraction(a)*fraction(b) for a,b in zip(left,right)),Fraction(0))
        exact_answer,_=rounded(exact,precision)
        encode=lambda x:[str(x[0]),x[1]]
        rows.append({"label":label,"lhs":list(map(encode,left)),"rhs":list(map(encode,right)),
                     "expected":encode(answer),"exact_dot_rounded":encode(exact_answer)})
    by_name={row["label"]:row for row in rows}
    assert by_name["wide_product_tail"]["expected"]==["1",2*tail]
    assert by_name["wide_sum_residue"]["expected"]==["1",0]
    assert by_name["full_coefficient_products"]["expected"]==["1",0]
    assert by_name["raw_product_cancellation"]["expected"]==["0",0]
    assert by_name["finite_guard_capacity"]["expected"]==["0",0]
    assert by_name["finite_guard_capacity"]["exact_dot_rounded"]==["1",0]
    return {"limbs":limbs,"storage_bits":32*(limbs+1),"precision":precision,
            "work_limbs":2*limbs+3,"work_precision":work,"work_scale_bits":64,"rounding":"half-even",
            "sequence":"wide product; wide add in increasing k; output round",
            "mpfr_version":reference.version,"enclosures":dict(sorted(evidence.items())),"cases":rows}

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--limbs",type=int,choices=(3,15),required=True)
    parser.add_argument("--write",action="store_true")
    args=parser.parse_args()
    result=generate(args.limbs)
    destination=Path(__file__).resolve().parent/"fixtures"/f"big_decimal_gemm_{32*(args.limbs+1)}.json"
    if args.write:
        destination.write_text(json.dumps(result,separators=(",",":"))+"\n")
    else:
        previous=json.loads(destination.read_text())
        for field in ["limbs","storage_bits","precision","work_limbs","work_precision","work_scale_bits","rounding","sequence","cases"]:
            assert previous[field]==result[field],field
    print(json.dumps({"fixture":str(destination),"cases":len(result["cases"]),"work_precision":result["work_precision"],
                      "mpfr_version":result["mpfr_version"],"enclosures":result["enclosures"]}))
if __name__=="__main__":
    main()
