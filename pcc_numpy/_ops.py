"""NumPy-compatible names, aliases and reduction identities."""

from ._ufunc import ufunc

pi = 3.141592653589793
e = 2.718281828459045
euler_gamma = 0.5772156649015329
PZERO = 0.0
NZERO = -0.0
FLOATING_POINT_SUPPORT = 1
UFUNC_BUFSIZE_DEFAULT = 8192
MAXDIMS = 64
BUFSIZE = 8192

absolute = ufunc("absolute", 1)
add = ufunc("add", 2, 0)
arccos = ufunc("arccos", 1)
arccosh = ufunc("arccosh", 1)
arcsin = ufunc("arcsin", 1)
arcsinh = ufunc("arcsinh", 1)
arctan = ufunc("arctan", 1)
arctan2 = ufunc("arctan2", 2)
arctanh = ufunc("arctanh", 1)
bitwise_and = ufunc("bitwise_and", 2, -1)
bitwise_count = ufunc("bitwise_count", 1)
bitwise_or = ufunc("bitwise_or", 2, 0)
bitwise_xor = ufunc("bitwise_xor", 2, 0)
cbrt = ufunc("cbrt", 1)
ceil = ufunc("ceil", 1)
conjugate = ufunc("conjugate", 1)
copysign = ufunc("copysign", 2)
cos = ufunc("cos", 1)
cosh = ufunc("cosh", 1)
deg2rad = ufunc("deg2rad", 1)
degrees = ufunc("degrees", 1)
divide = ufunc("divide", 2)
divmod = ufunc("divmod", 2, nout=2)
equal = ufunc("equal", 2)
exp = ufunc("exp", 1)
exp2 = ufunc("exp2", 1)
expm1 = ufunc("expm1", 1)
fabs = ufunc("fabs", 1)
float_power = ufunc("float_power", 2)
floor = ufunc("floor", 1)
floor_divide = ufunc("floor_divide", 2)
fmax = ufunc("fmax", 2, reorderable=True)
fmin = ufunc("fmin", 2, reorderable=True)
fmod = ufunc("fmod", 2)
frexp = ufunc("frexp", 1, nout=2)
gcd = ufunc("gcd", 2, 0)
greater = ufunc("greater", 2)
greater_equal = ufunc("greater_equal", 2)
heaviside = ufunc("heaviside", 2)
hypot = ufunc("hypot", 2, 0)
invert = ufunc("invert", 1)
isfinite = ufunc("isfinite", 1)
isinf = ufunc("isinf", 1)
isnan = ufunc("isnan", 1)
isnat = ufunc("isnat", 1)
lcm = ufunc("lcm", 2)
ldexp = ufunc("ldexp", 2)
left_shift = ufunc("left_shift", 2)
less = ufunc("less", 2)
less_equal = ufunc("less_equal", 2)
log = ufunc("log", 1)
log10 = ufunc("log10", 1)
log1p = ufunc("log1p", 1)
log2 = ufunc("log2", 1)
logaddexp = ufunc("logaddexp", 2, -float("inf"))
logaddexp2 = ufunc("logaddexp2", 2, -float("inf"))
logical_and = ufunc("logical_and", 2, True)
logical_not = ufunc("logical_not", 1)
logical_or = ufunc("logical_or", 2, False)
logical_xor = ufunc("logical_xor", 2, False)
matmul = ufunc("matmul", 2)
matvec = ufunc("matvec", 2)
maximum = ufunc("maximum", 2, reorderable=True)
minimum = ufunc("minimum", 2, reorderable=True)
modf = ufunc("modf", 1, nout=2)
multiply = ufunc("multiply", 2, 1)
negative = ufunc("negative", 1)
nextafter = ufunc("nextafter", 2)
not_equal = ufunc("not_equal", 2)
positive = ufunc("positive", 1)
power = ufunc("power", 2)
rad2deg = ufunc("rad2deg", 1)
radians = ufunc("radians", 1)
reciprocal = ufunc("reciprocal", 1)
remainder = ufunc("remainder", 2)
right_shift = ufunc("right_shift", 2)
rint = ufunc("rint", 1)
sign = ufunc("sign", 1)
signbit = ufunc("signbit", 1)
sin = ufunc("sin", 1)
sinh = ufunc("sinh", 1)
spacing = ufunc("spacing", 1)
sqrt = ufunc("sqrt", 1)
square = ufunc("square", 1)
subtract = ufunc("subtract", 2)
tan = ufunc("tan", 1)
tanh = ufunc("tanh", 1)
trunc = ufunc("trunc", 1)
vecdot = ufunc("vecdot", 2)
vecmat = ufunc("vecmat", 2)

abs = absolute
acos = arccos
acosh = arccosh
asin = arcsin
asinh = arcsinh
atan = arctan
atan2 = arctan2
atanh = arctanh
bitwise_invert = invert
bitwise_not = invert
bitwise_left_shift = left_shift
bitwise_right_shift = right_shift
conj = conjugate
mod = remainder
pow = power
true_divide = divide


def add_docstring(obj, doc):
    from .lib import add_docstring

    return add_docstring(obj, doc)


def _add_newdoc_ufunc(func, text):
    from ._core.umath import _add_newdoc_ufunc

    return _add_newdoc_ufunc(func, text)
