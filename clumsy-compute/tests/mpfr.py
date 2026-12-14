"""Host MPFR binding for the independent expansion-math oracle.

Uses the public mpfr_t ABI with unsigned-long GMP limbs (tested with MPFR 4.2.1).
All operations round to nearest, ties to even; no Python package is required.
"""
import ctypes as C
import ctypes.util


class Raw(C.Structure):
    _fields_ = [("precision", C.c_long), ("sign", C.c_int),
                ("exponent", C.c_long), ("limbs", C.POINTER(C.c_ulong))]

    def __del__(self):
        # Attribute access on a temporary MP may outlive its wrapper; the raw
        # ctypes object, not that wrapper, owns the MPFR allocation.
        if self.limbs and globals().get("clear") is not None:
            clear(self)


lib = C.CDLL(ctypes.util.find_library("mpfr") or "libmpfr.so.6")
P = C.POINTER(Raw)


def bind(name, result, *args):
    fn = getattr(lib, "mpfr_" + name)
    fn.restype, fn.argtypes = result, args
    return fn


init = bind("init2", None, P, C.c_long)
clear = bind("clear", None, P)
set_d = bind("set_d", C.c_int, P, C.c_double, C.c_int)
set_str = bind("set_str", C.c_int, P, C.c_char_p, C.c_int, C.c_int)
get_d = bind("get_d", C.c_double, P, C.c_int)
get_prec = bind("get_prec", C.c_long, P)
get_si = bind("get_si", C.c_long, P, C.c_int)
get_exp = bind("get_exp", C.c_long, P)
cmp = bind("cmp", C.c_int, P, P)
zero_p = bind("zero_p", C.c_int, P)
number_p = bind("number_p", C.c_int, P)
mul_2si = bind("mul_2si", C.c_int, P, P, C.c_long, C.c_int)
pi = bind("const_pi", C.c_int, P, C.c_int)
for name in ("add", "sub", "mul", "div", "pow", "atan2", "hypot"):
    bind(name, C.c_int, P, P, P, C.c_int)
for name in ("neg", "abs", "sqrt", "rec_sqrt", "cbrt", "exp", "expm1", "exp2",
             "log", "log1p", "log2", "log10", "sin", "cos", "tan", "asin", "acos",
             "atan", "sinh", "cosh", "tanh", "asinh", "acosh", "atanh"):
    bind(name, C.c_int, P, P, C.c_int)
rootn = bind("rootn_ui", C.c_int, P, P, C.c_ulong, C.c_int)
pow_si = bind("pow_si", C.c_int, P, P, C.c_long, C.c_int)
get_str = bind("get_str", C.c_void_p, C.c_void_p, C.POINTER(C.c_long), C.c_int, C.c_size_t, P, C.c_int)
free_str = bind("free_str", None, C.c_void_p)


class MP:
    def __init__(self, value=0, bits=4096):
        self.raw = Raw()
        init(self.raw, bits)
        assert get_prec(self.raw) == bits
        self.bits = bits
        if isinstance(value, str):
            assert set_str(self.raw, value.encode(), 10, 0) == 0
        else:
            set_d(self.raw, value, 0)

    def unary(self, name):
        out = MP(bits=self.bits)
        getattr(lib, "mpfr_" + name)(out.raw, self.raw, 0)
        return out

    def binary(self, name, other):
        if not isinstance(other, MP):
            other = MP(other, self.bits)
        out = MP(bits=self.bits)
        getattr(lib, "mpfr_" + name)(out.raw, self.raw, other.raw, 0)
        return out

    def scale(self, exponent):
        out = MP(bits=self.bits)
        mul_2si(out.raw, self.raw, exponent, 0)
        return out

    def __add__(self, other): return self.binary("add", other)
    def __sub__(self, other): return self.binary("sub", other)
    def __mul__(self, other): return self.binary("mul", other)
    def __truediv__(self, other): return self.binary("div", other)


def constants(bits):
    p = MP(bits=bits)
    pi(p.raw, 0)
    return {"PI": p, "LN_2": MP(2, bits).unary("log"),
            "LN_10": MP(10, bits).unary("log"), "E": MP(1, bits).unary("exp")}
