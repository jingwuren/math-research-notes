"""Independent symbolic cross-checks for Sections 3 and 4. No asymptotic inference."""
import sympy as sp

if not __debug__:
    raise RuntimeError("Run with assertions enabled.")

D, a = sp.symbols("Delta a", real=True)
R = sp.Rational
p0, p = R(3, 4) + D, R(1, 12) - D / 3
t = p0 - p
z = 1 + a * D
y = (t - 2 * sp.sqrt(p0 * p) * z) / (2 * p)
u = (p0 + p) * z**2 + 2 * p * y**2
v = 2 * sp.sqrt(p0 * p) * z * y + p * (z**2 + y**2)
ell = t * z
eta = (sp.sqrt(p0*p)*y - p*z) / ell
w = (p0 + p)*z - 2*sp.sqrt(p0*p)*y
mu = (eta*(p0+p)-p) / (ell + eta*w)
kappa = p0 + p - mu*w

def at_zero(expr):
    return sp.simplify(expr.subs(D, 0))

assert at_zero(u - 1) == at_zero(v - t) == 0
gain, spin = (at_zero(sp.diff(e, D)) for e in (u - 1, v - t))
coeff, = sp.solve(spin - at_zero(eta)*gain, a)
lam = gain.subs(a, coeff)
assert (coeff, lam, at_zero(eta), at_zero(kappa), at_zero(mu)) == (
    R(40, 9), R(224, 27), R(1, 4), R(7, 9), R(1, 6))
assert at_zero(ell**2 / (4*kappa)) == R(1, 7)
print("Lift slope, gain and residual coefficient:", coeff, lam, R(1, 7))

# Match the two norm constraints in the rectangle lemma to degree two.
h, X, Y, U = sp.symbols("h X Y U", real=True)
t = R(2, 3) + R(4, 3)*h**2*X
z = sp.I*h*Y + h**2*U
k = R(1, 3) + R(16, 9)*h**2*X + z**2/3
A, B = R(28, 9), R(7, 6)
def abs2(b):
    return b * sp.conjugate(b)
for expr, factor in (
    ((1-t)**2-abs2(k-z), R(2, 3)),
    ((1-t)**2*(1+3*t)**2-abs2(k+2*z-3*t**2), 4),
):
    assert sp.expand(expr - factor*h**2*(U-A*X-B*Y**2)).series(h, 0, 4).removeO() == 0
print("Rectangle coefficients:", A, B)

C = 3*sp.sqrt(6)*sp.pi**2/56
for candidate in (sp.pi**2/sp.sqrt(7*lam), sp.pi**2/(4*sp.sqrt(A*B)),
                  sp.pi**2*sp.sqrt(R(9, 56)/R(28, 3)),
                  sp.pi**2*sp.sqrt(R(27, 1568))):
    assert sp.simplify(candidate-C) == 0
print("The four forms of C_* agree exactly:", C, "=", sp.N(C, 21))
