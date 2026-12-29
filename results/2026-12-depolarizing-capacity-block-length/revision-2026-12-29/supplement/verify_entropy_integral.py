"""One-node entropy identity in Section 3.2. Run with Python and SymPy."""
import sympy as s
from mpmath import mp

mp.dps = 55
x = s.Symbol("x", nonnegative=True)
q = s.Rational
I = s.eye(2)
h, r = q(1, 4), 4
rho = s.diag(3, 2)/5
U = s.Matrix([[3, 4], [-4, 3]])/5
sigma, Z = U.T*rho*U, rho*U
assert Z.T*rho.inv()*Z == sigma  # beta=u=L=1


def nonnegative(f):
    """Certify a rational lower bound for every x>=0 by coefficient signs."""
    n, d = s.cancel(f).as_numer_denom()
    assert min(s.Poly(n, x).all_coeffs()) >= 0
    assert min(s.Poly(d, x).all_coeffs()) >= 0 and d.subs(x, 0) > 0


def log_integral(ratio):
    correction = s.lambdify(x, s.cancel(ratio-1), "mpmath")
    return mp.quad(lambda v: mp.log1p(correction(v)), [0, 1, mp.inf])


def check(name, a, b):
    # Amplitude damping with loss b^2. Interchanging a,b gives the complement.
    def image(V):
        D = s.diag(1, a)
        return D*V*D + s.diag(b*b*V[1, 1], 0)

    T, S, D = map(image, (rho, sigma, Z))
    assert T*S != S*T
    def letter(t):
        return s.BlockMatrix([[T, 2*t*h*T, s.zeros(2)],
                              [2*t*h*T, r*T, 2*h*D],
                              [s.zeros(2), 2*h*D.T, S]]).as_explicit()
    mean, plus, minus = map(letter, (0, 1, -1))
    assert mean == (plus+minus)/2 and plus.is_positive_definite
    assert mean.trace() == plus.trace() == r+2
    det = lambda A: A.charpoly().as_expr().subs(A.charpoly().gen, -x)
    assert det(plus) == det(minus)  # all the matrices here have even size
    A0, B0 = T+x*I, S+x*I
    inv = r*(r*T+x*I).inv()
    A, B = A0-h**2*T*inv*T, B0-h**2*D.T*inv*D
    K = T*inv*D
    W = (h**4 * B.inv()*K.T*A.inv()*K).applyfunc(s.cancel)
    J = s.cancel((B0.inv()*K.T*A0.inv()*K).trace())
    f, g = s.cancel(A0.det()/A.det()), s.cancel((I-W).det())
    assert s.cancel(det(mean)/det(plus)-f/g) == 0  # (22)
    # W is similar to h^4 C_x^* C_x. Its spectrum is nonnegative.
    # tr W < 1 gives tr W <= -log det(I-W) <= tr W/(1-tr W).
    t = s.cancel(W.trace())
    nonnegative(t-h**4*J)
    nonnegative(q(1, 2)-t)
    nonnegative(h**4*J/(1-2*h**2)-t/(1-t))  # (23)

    def trace_xlogx(A):
        vals = mp.eigsy(mp.matrix(A.tolist()), eigvals_only=True)
        return mp.fsum(v*mp.log(v) for v in vals)

    zchi = trace_xlogx(plus) - trace_xlogx(mean)
    order2, order4 = log_integral(f), -log_integral(g)
    assert abs(zchi-order2-order4) < mp.mpf("1e-45")
    print(name, "Z*chi, integrated h^2 and h^4 terms (nats)",
          *(mp.nstr(v, 15) for v in (zchi, order2, order4)))
    return f.subs(x, 1), order2, zchi, order4


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions")
    bob = check("Bob", q(4, 5), q(3, 5))
    eve = check("Eve", q(3, 5), q(4, 5))
    assert bob[0] != eve[0] and abs(bob[1]-eve[1]) < mp.mpf("1e-45")
    assert abs((bob[2]-eve[2])-(bob[3]-eve[3])) < mp.mpf("1e-45")
    print("PASS one-node Schur complement bounds for x>=0 and integrated cancellation to 1e-45")
