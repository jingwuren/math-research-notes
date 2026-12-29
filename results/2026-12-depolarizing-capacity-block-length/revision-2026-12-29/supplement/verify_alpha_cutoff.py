"""Check the Gaussian cutoff in the finite-dimensional realization (Sec. 3.2).

Run with python -B verify_alpha_cutoff.py (SymPy and mpmath).
The symbolic checks are exact. The numerical checks use repeated quadrature
and high-precision interval arithmetic. The proof of the uniform statements
and limit interchanges is in Section 3.2 of the manuscript.
"""

from math import floor
from fractions import Fraction as Q

from mpmath import iv, mp
import sympy as s


def symbolic_checks():
    w, u, x, v, ell = s.symbols("w u x v ell", real=True)
    M, alpha, kappa = s.symbols("M alpha kappa", positive=True)
    i, pi = s.I, s.pi
    window = s.cos(pi * w / 2)
    assert all(window.subs(w, j) == 0 for j in (-1, 1))
    psi = pi * s.cos(u) / (pi**2 / 4 - u**2)
    cosine = s.integrate(window * s.cos(w * u), (w, -1, 1), conds="none")
    assert s.simplify(cosine - psi) == 0
    assert all(s.limit(psi, u, t) == 1 for t in (pi / 2, -pi / 2))
    assert psi.subs(u, 0) == 4 / pi
    mass, second = [2 * pi * s.integrate(f**2, (w, -1, 1))
                    for f in (window, window.diff(w))]
    assert mass == 2*pi and s.simplify(second / mass) == pi**2 / 4
    assert s.limit(s.exp(-alpha * M * (u/M)**2), M, s.oo) == 1
    a, b = s.symbols("a b", positive=True)
    main = (a * kappa**2 * mass - b * second) / 4
    assert s.simplify(main - pi/2 * (a*kappa**2 - b*pi**2/4)) == 0
    print("PASS Plancherel mass=2*pi, second/mass=pi^2/4, V9 main term")

    exponent = (-alpha*M*(x+i*v)**2).expand()
    assert exponent == -alpha*M*x**2 + alpha*M*v**2 - 2*i*alpha*M*x*v
    denom = 1 - s.exp(ell-x)
    assert denom.subs(x, ell) == 0 and denom.diff(x).subs(x, ell) == 1
    for sign in (-1, 1):
        assert s.simplify(denom.subs(x, x+sign*i*pi) - (1+s.exp(ell-x))) == 0
    # At step 1/M the nearest alias frequency is 2*pi*M. On the
    # shifted line the Gaussian must be controlled at height 3*pi/2.
    c = pi**2 - 3*pi/2 - alpha*(3*pi/2)**2
    assert s.simplify(c - ((1-9*alpha/4)*pi**2 - 3*pi/2)) == 0
    # At 0 < alpha <= 1/10 and pi > 3 this bound is increasing in pi.
    assert (1-s.Rational(9, 40))*9 - s.Rational(9, 2) > 2
    assert (1-s.Rational(9, 40))*6 - s.Rational(3, 2) > 0
    print("PASS Gaussian phase, residue and alias exponent c>2 for 0<alpha<=1/10")

    # In V13, h=Delta, Z=O(M), L=O(M exp(A M)), integral >= const/M.
    A = pi + alpha*pi**2
    h = (kappa/M)**2
    model = h**4 / (M * M * (M * s.exp(A*M))**2)
    assert s.simplify(model - kappa**8 * s.exp(-2*A*M) / M**12) == 0
    rate_exp = s.limit(kappa/M * s.expand_log(-s.log(model)), M, s.oo)
    assert s.simplify(rate_exp - 2*kappa*A) == 0
    # Positive slack in kappa tends to zero after M tends to infinity.
    eta, slack = s.symbols("eta slack", positive=True)
    critical = pi/2 * s.sqrt((s.Rational(9, 14)+eta) / (4*s.Rational(28, 3)))
    result = s.limit(rate_exp.subs(kappa, critical+slack), slack, 0, dir="+")
    result = s.limit(s.limit(result, alpha, 0, dir="+"), eta, 0, dir="+")
    assert s.simplify(result - 3*s.sqrt(6)*pi**2/56) == 0
    print(f"PASS rate prefactor M^-12, exponent 2*kappa*(pi+alpha*pi^2), C*={s.N(result, 14)}")


def check_v9():
    """Quadrature for the model D = a*Delta - b*ell^2, a=28/3, b=9/56.

    Compute I0/M and M*I2 after u=M*ell. The omitted Gaussian-weighted
    tails beyond U contribute less than exp(-80) by Plancherel.
    """
    mp.dps = 52
    alpha = mp.mpf("0.1")
    a, b, kappa = mp.mpf(28)/3, mp.mpf(9)/56, mp.mpf(1)/4
    target = mp.pi/2 * (a*kappa**2 - b*mp.pi**2/4)
    assert target > 0

    def rule(n):
        nodes, weights = mp.gauss_quadrature(n, "legendre")
        return [(mp.pi/2*(1+u), mp.pi*w) for u, w in zip(nodes, weights)]

    def integrate(M, quadrature):
        U = mp.sqrt(90 * M / (2*alpha))
        periods = int(mp.ceil(U/mp.pi))
        i0 = i2 = mp.mpf(0)
        for j in range(periods):
            for x, weight in quadrature:
                u = j*mp.pi + x
                psi = mp.pi * mp.cos(u) / ((mp.pi/2)**2 - u**2)
                w = 1/(4 * mp.cosh(u/(2*M))**2)
                term = weight * psi**2 * w * mp.exp(-2*alpha*u**2/M)
                i0 += term
                i2 += u**2 * term
        return i0, i2

    low, high = rule(14), rule(22)
    fmt = lambda x: mp.nstr(x, 11)
    print("V9 model (alpha=1/10, kappa=1/4)")
    print("M  I0/M  M^2*I2/I0  M*J")
    earlier = mp.inf
    for M in (8, 64, 512, 4096):
        i0, i2 = integrate(M, high)
        lo0, lo2 = integrate(M, low)
        assert max(abs(i0-lo0), abs(i2-lo2)) < mp.mpf("1e-21")
        j = a*kappa**2 * i0 - b*i2
        error = max(abs(j-target), abs(i0-mp.pi/2), abs(i2/i0-mp.pi**2/4))
        assert j > 0 and error < earlier
        earlier = error
        print(M, fmt(i0), fmt(i2/i0), fmt(j))
    assert earlier < mp.mpf("0.025")
    print("limit", fmt(mp.pi/2), fmt(mp.pi**2/4), fmt(target))


def check_mesh(alpha_q, R, probe, bandwidth):
    """Test Y(z)=(1,z)^T, rho=I_2, sigma=1. Both affine basis functions
    are tested independently without requiring a special spin-chain input.
    """
    pi = iv.pi
    alpha = iv.mpf(alpha_q.numerator)/alpha_q.denominator
    M = iv.mpf(bandwidth.numerator)/bandwidth.denominator
    growth = lambda v: v + alpha*v*v
    c = pi**2 - growth(3*pi/2)
    tail_rate = alpha*R**2 - growth(pi)
    assert c > 2 and tail_rate > 2 and probe > R

    def G(z):
        u = M*z
        value = iv.exp(-alpha*M*z**2) * M*pi*iv.cos(u) / ((pi/2)**2 - u**2)
        return value, z*value

    def g(z):
        lower = G(z-1j*pi)
        upper = G(z+1j*pi)
        return tuple((l-r)/(2j*pi) for l, r in zip(lower, upper))

    def envelope(x, v):
        return (4/pi)*M*(1+abs(x)+v)*iv.exp(M*(growth(v)-alpha*x**2))

    def tail(bound):
        # j=floor(bound*M)+1+n gives bound+n/M < x_j <= bound+(n+1)/M.
        r = iv.exp(-2*alpha*bound)
        return (8/pi**2 * iv.exp(-M*(alpha*bound**2-growth(pi)))
                * ((1+bound+pi)/(1-r) + 1/(M*(1-r)**2)))

    def norm(y):
        return iv.sqrt(sum(abs(z)**2 for z in y))

    for x in (iv.mpf(-2), iv.mpf(0), iv.mpf("0.375")):
        for v in (pi/3, pi, 3*pi/2):
            for sign in (-1, 1):
                assert norm(G(x+sign*1j*v)) < envelope(x, v)
        for sign in (-1, 1):
            z = x + sign*1j*pi/2
            for ell in (-2, 0, 1):
                # Use the exact line identity exp(-i*sign*pi/2)=-i*sign.
                den = 1-sign*1j*iv.exp(ell-x)
                assert abs(den) > 1
                H = tuple(e/den for e in g(z))
                assert norm(H) < envelope(x, 3*pi/2)/pi

    # Bound from integrating (4/pi^2) M (1+|x|+3*pi/2) exp(-alpha*M*x^2)
    # and summing both tails of the dual lattice with step 2*pi*M.
    const = 4/pi**2*((1+3*pi/2)*iv.sqrt(pi/alpha)+1/alpha)
    poisson = 2*const*M*iv.exp(-M*c)/(1-iv.exp(-M*pi**2))
    n, far = floor(R*bandwidth), floor(probe*bandwidth)
    count = 2*n+1
    assert 2*R*bandwidth-1 < count <= 2*R*bandwidth+1
    # Compute real-axis coefficients by conjugation symmetry, with
    # g(-x)=diag(-1,1)g(x) for this vector-valued Y.
    coeff = []
    for j in range(far+1):
        x = j/M
        row = tuple(-z.imag/(pi*M) for z in G(x+1j*pi))
        coeff.append(row)
    L = norm(coeff[0]) + 2*sum(norm(row) for row in coeff[1:n+1])
    Z = 3+2*sum(iv.exp(j/M) for j in range(-n, n+1))
    assert L > 0 and L < count * envelope(0, pi)*(1+R)/(pi*M)
    assert Z < 3+2*count*iv.exp(R)

    alias_samples, trunc_samples = [], []
    for ell in [iv.mpf(t) for t in ("-1.6", "0", "0.37", "2.3")]:
        near, outside = [iv.mpf(0)]*2, [iv.mpf(0)]*2
        for j, (c0,c1) in enumerate(coeff):
            x = j/M
            pos = 1/(1+iv.exp(ell-x))
            neg = 1/(1+iv.exp(ell+x)) if j else 0
            acc = near if j<=n else outside
            acc[0] += (pos-neg)*c0
            acc[1] += (pos+neg)*c1
        exact = G(ell)
        residual = norm([near[k]+outside[k]-exact[k] for k in (0,1)])
        alias_bound = residual + tail(probe)
        trunc_bound = norm(outside) + tail(probe)
        assert alias_bound < poisson and trunc_bound < tail(R)
        assert norm([near[k]-exact[k] for k in (0,1)]) < poisson + tail(R)
        alias_samples.append(mp.mpf(alias_bound.b))
        trunc_samples.append(mp.mpf(trunc_bound.b))
    fmt = lambda x: mp.nstr(x, 5)
    print(alpha_q, R, bandwidth, count, fmt(max(alias_samples)), fmt(mp.mpf(poisson.a)),
          fmt(max(trunc_samples)), fmt(mp.mpf(tail(R).a)))


def main():
    if not __debug__:
        raise RuntimeError("Enable assertions")
    symbolic_checks()
    check_v9()
    iv.dps = 180
    print("Mesh tests, entrywise affine basis combined in Euclidean norm")
    print("alpha R M nodes max_alias poisson_bound max_tail tail_bound")
    for alpha, R, probe in [(Q(1,10), 8, 16), (Q(1,40), 15, 30)]:
        for M in [Q(4), Q(42,5), Q(16)]:
            check_mesh(alpha, R, probe, M)
    print("PASS contour, Poisson summation, truncation, coefficient cost, trace and node count")


if __name__ == "__main__":
    main()
