"""Independent bounded Riemann xi / Li fixtures from FLINT/Arb intervals.

The production route uses deflated zeta at one. Cross-check with ordinary zeta
at zero and Johansson's generating series, before either route is rounded.
Li's derivative convention is n times the generating-series coefficient.
"""
import argparse
import json
from fractions import Fraction
from math import comb
from pathlib import Path
import flint
from flint import arb, arb_series, ctx
from big_decimal_special_arb import certified, rational, parts
from big_decimal_mpfr import precision_for

INPUTS = tuple(map(Fraction, ("0", "1", "0.25", "0.75", "2")))


def log_xi(s):
    return (1+s/2).lgamma()-s*arb.pi().log()/2+(1+(s-1)*s.zeta(deflate=True)).log()


def log_xi_zero(s):
    return (-s.zeta()).log()+(1+s/2).lgamma()+(1-s).log()-s*arb.pi().log()/2


def at_precision(precision, bits, order):
    ctx.prec, ctx.cap = bits, order+2
    t = arb_series([0, 1], prec=ctx.cap)
    local, zero = log_xi(1+t), log_xi_zero(t)
    generating = log_xi_zero(t/(t-1))
    encode = lambda value: certified(value, precision, "HalfEven")

    def same(left, right):
        assert (left-right).contains(0)
        assert encode(left) == encode(right)

    for k in range(order+2):
        same(local[k], (-1)**k*zero[k])
    li = [sum(k*comb(n,k)*local[k] for k in range(1,n+1)) for n in range(1,order+1)]
    for n, value in enumerate(li, 1):
        same(value, n*generating[n])
    same(li[0], 1+arb.const_euler()/2-arb(2).log()-arb.pi().log()/2)
    derivative = sum(k*comb(order,k)*(k+1)*local[k+1] for k in range(1,order+1))
    same(derivative, sum(k*comb(order,k)*(k+1)*(-1)**(k+1)*zero[k+1] for k in range(1,order+1)))
    same(local[0], -arb(2).log())
    xi = local.exp()
    same(xi[0], rational(Fraction(1,2)))
    scalars = []
    for x in INPUTS:
        # A unit seed also avoids python-flint 0.8's zero-series division defect.
        value = log_xi(arb_series([rational(x),1], prec=ctx.cap))[0]
        if x in (0,1):
            same(value, -arb(2).log())
        elif x == 2:
            same(value, (arb.pi()/6).log())
        scalars.append(dict(input=parts(x), log_xi=encode(value), xi=encode(value.exp())))
    assert scalars[2]["log_xi"] == scalars[3]["log_xi"]
    assert scalars[2]["xi"] == scalars[3]["xi"]
    return dict(log_xi_coefficients=[encode(local[k]) for k in range(order+2)],
                xi_at_one=encode(xi[0]), li_coefficients=[encode(value) for value in li],
                **{f"li{order}_center_derivative":encode(derivative)}, scalar_cases=scalars)


def generate(limbs,order):
    precision = precision_for(limbs)
    answers, precisions = [], []
    for bits in (1024,2048,4096,8192):
        try:
            answer = at_precision(precision,bits,order)
        except AssertionError:
            answers, precisions = [], []
            continue
        answers.append(answer)
        precisions.append(bits)
        if len(answers) == 2:
            break
    assert len(answers) == 2 and answers[0] == answers[1], (precision,precisions)
    return dict(schema=1, precision=precision, rounding="HalfEven", order=order,
                center=["1",0], seed=[["1",0]]+[["0",0]]*(order-1),
                normalization="Li derivative convention; generating series coefficient is lambda_n/n",
                oracle="python-flint "+flint.__version__, reference_bits=precisions,
                relative_scale=precision-8,
                crosschecks=dict(center_zero_symmetry_coefficients=order+2,
                    generating_series_li_coefficients=order, lambda1_anchor=True,
                    retained_center_derivative=True, endpoint_and_pi_anchors=True),
                **answers[0])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir",type=Path,required=True)
    parser.add_argument("--check",action="store_true")
    parser.add_argument("--order",type=int,choices=(4,8,20),default=4)
    args = parser.parse_args()
    for limbs in (3,15):
        tag="li" if args.order==4 else f"li{args.order}"
        path = args.output_dir/f"big_decimal_{tag}_{32*(limbs+1)}.json"
        result = generate(limbs,args.order)
        text = json.dumps(result,indent=2)+"\n"
        if args.check:
            assert path.read_text() == text
        else:
            path.parent.mkdir(parents=True,exist_ok=True)
            path.write_text(text)
        print(json.dumps(dict(path=str(path),precision=result["precision"],
            reference_bits=result["reference_bits"],crosschecks=result["crosschecks"])),flush=True)
