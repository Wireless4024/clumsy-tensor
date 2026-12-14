#!/usr/bin/env python3
"""Independent registered-decimal conversion fixtures: exact rationals, decimal, MPFR."""
import argparse,json,random,struct
from pathlib import Path
from fractions import Fraction
from decimal import Decimal,localcontext,ROUND_HALF_EVEN
from big_decimal_mpfr import Reference,rounded,fraction,decimal,precision_for
from mpfr import C,MP,P,bind,get_d,get_str,free_str

get_flt=bind("get_flt",C.c_float,P,C.c_int)
def binary(bits,width):
    return struct.unpack("<f" if width==32 else "<d",bits.to_bytes(width//8,"little"))[0]
def encoding(value,width):
    return int.from_bytes(struct.pack("<f" if width==32 else "<d",value),"little")
def pack(parts):
    return {"coefficient":str(parts[0]),"scale":parts[1]}
def mp_decimal(value,precision):
    exponent=C.c_long()
    pointer=get_str(None,C.byref(exponent),10,precision,value.raw,0)
    assert pointer
    try:digits=C.string_at(pointer).decode()
    finally:free_str(pointer)
    coefficient=int(digits);scale=len(digits.lstrip("-"))-exponent.value
    if coefficient==0:return (0,0)
    while coefficient%10==0:coefficient//=10;scale-=1
    return coefficient,scale
def binary_round(value,width):
    fraction_bits,bias,exponent_bits=(23,127,8) if width==32 else (52,1023,11)
    sign=int(value<0)<<(fraction_bits+exponent_bits)
    if value==0:return 0
    n,d=abs(value.numerator),value.denominator
    e=n.bit_length()-d.bit_length()
    if (n<d<<e if e>=0 else n<<-e<d):e-=1
    infinity=((1<<exponent_bits)-1)<<fraction_bits
    if e>bias:return sign|infinity
    unit=max(e,1-bias)-fraction_bits
    if unit<0:n<<=-unit
    else:d<<=unit
    q,r=divmod(n,d)
    q+=2*r>d or (2*r==d and q%2!=0)
    if e<1-bias:return sign|q
    if q==1<<(fraction_bits+1):q>>=1;e+=1
    if e>bias:return sign|infinity
    return sign|((e+bias)<<fraction_bits)|(q-(1<<fraction_bits))
def finite_samples(width,rng):
    if width==32:
        values=[0,1,2,0x007fffff,0x00800000,0x00800001,0x3dcccccd,0x3f800000,0x3f800001,0x7f7fffff]
        fraction_bits,exponent_bits=23,8
    else:
        values=[0,1,2,0x000fffffffffffff,0x0010000000000000,0x0010000000000001,
                0x3fb999999999999a,0x3ff0000000000000,0x3ff0000000000001,0x7fefffffffffffff,0x4340000000000001]
        fraction_bits,exponent_bits=52,11
    values += [value|(1<<(width-1)) for value in values]
    while len(values)<128:
        value=rng.getrandbits(width)
        if (value>>fraction_bits)&((1<<exponent_bits)-1)!=(1<<exponent_bits)-1:values.append(value)
    return values
def generate(limbs):
    precision=precision_for(limbs)
    reference=Reference();rng=random.Random(0xDEC512C057)
    result={"limbs":limbs,"storage_bits":32*(limbs+1),"precision":precision,"rounding":"half-even","mpfr":reference.version}
    for width in (32,64):
        cases=[]
        for bits in finite_samples(width,rng):
            value=binary(bits,width);exact=Fraction.from_float(value);expected=rounded(exact,precision)[0]
            mp=MP(value,bits=4096)
            assert reference.exact(mp)==exact
            assert mp_decimal(mp,precision)==expected
            with localcontext() as context:
                context.prec=precision;context.rounding=ROUND_HALF_EVEN
                assert context.create_decimal_from_float(value)==decimal(expected)
            cases.append({"bits":bits,"expected":pack(expected)})
        result["imports"+str(width)]=cases
    values=[Fraction(0),Fraction(1,10),Fraction(1),Fraction(-1)]
    for width,frac in ((32,24),(64,53)):
        for odd in (1,3):
            middle=Fraction(1)+Fraction(odd,1<<frac)
            values += [middle,middle+Fraction(1,10**(precision-1)),middle-Fraction(1,10**(precision-1))]
    half=Fraction(1,1<<150)
    values += [half,half+Fraction(1,10**(precision+45)),half-Fraction(1,10**(precision+45)),
               Fraction(1,1<<126)-half,Fraction((1<<128)-(1<<103)-1),
               Fraction((1<<128)-(1<<103)),Fraction((1<<128)-(1<<103)+1)]
    values += [Fraction(1,1<<1075),Fraction(1,1<<1022)-Fraction(1,1<<1075),
               Fraction((1<<1024)-(1<<970))]
    parts=[]
    for value in values:
        rounded_parts=rounded(value,precision)[0]
        parts.append(rounded_parts)
        if value and fraction(rounded_parts)!=value:
            parts.extend([(rounded_parts[0]-1,rounded_parts[1]),(rounded_parts[0]+1,rounded_parts[1])])
    parts += [((1<<(32*limbs-1))-1,0),(-(1<<(32*limbs-1)),0),(1,1000),(1,-1000)]
    for _ in range(96):
        parts.append((rng.randrange(1,10**precision),rng.randrange(-308,478)))
    parts += [(-c,s) for c,s in parts if c>0]
    cases=[]
    for item in parts:
        expected={};bounds=reference.import_pair(item,4096)
        for width in (32,64):
            bits=binary_round(fraction(item),width)
            fn=get_flt if width==32 else get_d
            assert all(encoding(fn(bound.raw,0),width)==bits for bound in bounds),(item,width)
            expected["f"+str(width)]=bits
        cases.append({"value":pack(item),**expected})
    result["exports"]=cases
    return result
def main():
    parser=argparse.ArgumentParser();parser.add_argument("--write",action="store_true");parser.add_argument("--limbs",type=int,choices=(3,15),default=15);args=parser.parse_args()
    result=generate(args.limbs);path=Path(__file__).parent/f"fixtures/big_decimal_conversions_{32*(args.limbs+1)}.json"
    text=json.dumps(result,separators=(",",":"))+"\n"
    if args.write:path.write_text(text)
    else:assert path.read_text()==text,"conversion fixture differs"
    print(json.dumps({"limbs":args.limbs,"precision":result["precision"],"mpfr":result["mpfr"],"imports32":len(result["imports32"]),"imports64":len(result["imports64"]),
                      "exports":len(result["exports"]),"binary_reference_checks":2*len(result["exports"])}))
if __name__=="__main__":main()
