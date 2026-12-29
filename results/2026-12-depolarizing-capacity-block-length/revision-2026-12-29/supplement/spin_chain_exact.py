"""Exact finite checks for the Q_ss calculation. Run with Python and SymPy.

Matrices use ordinary traces and row-major vectorization. Chain factors are
ordered (spin 1, sites 1,...,n, input A). No asymptotic step is inferred
from the two short chains.
"""
from math import prod

from sympy import (I, LeviCivita, Matrix, Rational as R, diag, eye,
                   kronecker_product as kron, sqrt, symbols, zeros)


def equal(lhs, rhs):
    if (lhs - rhs).expand() != zeros(*lhs.shape):
        raise AssertionError((lhs - rhs).expand())


def hs(a, b):
    return sum(x.conjugate() * y for x, y in zip(a, b)).expand()


def vec(a):
    return a.reshape(a.rows * a.cols, 1)


def spin_transpose(a):
    d = a.rows // 3
    return Matrix(a.rows, a.cols, lambda i, j:
                  a[d * (j // d) + i % d, d * (i // d) + j % d])


P = [eye(2), Matrix([[0, 1], [1, 0]]), Matrix([[0, -I], [I, 0]]), diag(1, -1)]
J = [Matrix(3, 3, lambda j, k: -I * LeviCivita(i, j, k)) for i in range(3)]
theta = symbols("theta", real=True)
S0 = sum((kron(j, p) for j, p in zip(J, P[1:])), zeros(6))
U0, M0 = (2*S0 + eye(6))/3, (2*S0 - eye(6))/3


def environment():
    # Columns of Q are the normalized Pauli vectors in the matrix-unit basis.
    Q = Matrix.hstack(*(vec(p) for p in P)) / sqrt(2)
    omega = diag(3, 1, 1, 1) / sqrt(6)
    equal(Q.H * Q, eye(4))
    for i in range(3):
        e = zeros(4)
        e[0, i+1] = 1
        T = Q.H * kron(P[i+1], eye(2)) * Q
        D = T - R(6, 7)*theta*(e - e.T)
        for sign, B, dB in [(1, U0, -U0/14 - 3*eye(6)/14),
                            (-1, -M0, -M0/14 + 3*eye(6)/14)]:
            A = (1 + sign*theta)*Q*(omega**sign)*D*(omega**(-sign))*Q.H
            for order, coeff, blocks in [(0, R(4, 3), B), (1, sign*R(16, 21), dB)]:
                expected = coeff*kron(P[i+1], eye(2))
                for j in range(3):
                    block = blocks[2*i:2*i+2, 2*j:2*j+2]
                    expected += kron(block, P[j+1].T)
                equal(A.diff(theta, order).subs(theta, 0), expected)
    print("Environment conjugations: both signs, orders 0 and 1 passed")


def chain(n):
    d = 6 * 2**n
    one = eye(d)
    S = sum((kron(j, eye(2**n), p) for j, p in zip(J, P[1:])), zeros(d))
    U, M = (2*S + one)/3, (2*S - one)/3
    c = R(3, 14)
    Mt, Ut = M - c*theta*one, U + c*theta*one
    L, F = [], []
    for site in range(n):
        local = [kron(eye(2**site), p, eye(2**(n-1-site))) for p in P[1:]]
        L.append(sum((kron(eye(3), x, p) for x, p in zip(local, P[1:])), zeros(d))/2)
        F.append(sum((kron(j, x, eye(2)) for j, x in zip(J, local)), zeros(d))/2)
    W = [l*f for l, f in zip(L, F)]
    if n == 1:
        l, f = L[0], F[0] - R(9, 56)*theta*one
        equal(f*Mt*l, l*Mt*f)
        equal(f*l*Ut, Ut*l*f)
        # Normalized partial trace over the middle qubit.
        for A, result in [(one, 3*eye(6)/8 - S0/8), (S, -eye(6)/4 - S0/16)]:
            D = W[0].H * A * W[0]
            ind = [[4*i+2*s+a for i in range(3) for a in range(2)] for s in range(2)]
            equal(sum((D.extract(idx, idx) for idx in ind), zeros(6))/2, result)
        print("Polynomial identities and both transfer images passed")

    def product(matrices):
        return prod(matrices, start=one)

    X, V = product(F), product(L)
    sigma, rho = V.H*V, V.H*M*U*V
    equal(V*X, product(W))
    equal(rho*X, X*M*sigma*U)
    a = (hs(X, rho*X) + hs(X, X*sigma))/2
    assert a == R(16, 3)*R(7, 8)**n
    ratio = R(-2, 7)
    assert hs(V*X, V*X) == a*(1 + ratio**n/8)
    equal(spin_transpose(X*M*V.H), (-1)**(n+1)*product(W[::-1])*U)
    dG = M*sigma*U/7 + c*(M*sigma - sigma*U)
    Z = U + one/3
    B = []
    for m in range(n+1):
        A, D = product(F[:m]), product(F[m:])
        H, K = A*V*D, A*V.H*D
        Y = -R(9, 56)*sum((product(F[:i] + F[i+1:]) for i in range(m, n)), zeros(d))
        equal(rho*Y - Y*M*sigma*U - X*dG, -rho*X/7 + c*(K*V*U - V.H*M*H))
        equal(H, U*product(W[:m])*U*product(W[m:]))
        equal(spin_transpose(K), (-1)**n*product(W[m:][::-1])*U*product(W[:m][::-1])*U)
        B.append(product(W[:m])*Z*product(W[m:]))
    for m in range(n+1):
        for k in range(m, n+1):
            expected = (R(8, 9)*ratio**(k-m) + R(2, 9)*(ratio**k + ratio**(n-m))
                        + ratio**(n-k+m)/9 + ratio**n/18)
            assert hs(B[m], B[k]) == a*expected
    avg = sum(B, zeros(d))/(n+1)
    print(f"Chain n={n}: split, transpose, Gram checks passed, "
          f"a_n={a}, squared mean insertion / a_n={hs(avg, avg)/a}")


def iyer():
    # Rebuild the two channels and their Delta derivatives from the Kraus basis.
    eta, xi = diag(3, 1, 1, 3)/8, zeros(4)
    xi[0, 3] = xi[3, 0] = 1
    K = [kron(eye(2), p) for p in P]
    prob = [R(3, 4)] + [R(1, 12)]*3
    dp = [R(1)] + [R(-1, 3)]*3

    def bob(Y, deriv):
        w = dp if deriv else prob
        return sum((a*k*Y*k for a, k in zip(w, K)), zeros(4))

    def eve(Y, deriv):
        out = zeros(8)
        for i in range(4):
            for j in range(4):
                w = sqrt(prob[i]*prob[j])
                if deriv:
                    w *= (dp[i]/prob[i] + dp[j]/prob[j])/2
                B = K[i]*Y*K[j]
                for r in range(2):
                    for s in range(2):
                        out[4*r+i, 4*s+j] = w*B[2*r:2*r+2, 2*s:2*s+2].trace()
        return out

    def coeffs(channel):
        tau, y = channel(eta, False), vec(channel(xi, False))
        dtau, dy = channel(eta, True), vec(channel(xi, True))
        one = eye(tau.rows)
        left, right = kron(tau, one), kron(one, tau.T)
        inv = ((left + right)/2).inv()
        dGamma = (kron(dtau, one) + kron(one, dtau.T))/2
        x = inv*y
        v = (right - left)*x
        return Matrix([hs(y, x), hs(dy, x) + hs(x, dy) - hs(x, dGamma*x),
                       -hs(x, v), hs(v, inv*v)])

    diff = coeffs(bob) - coeffs(eve)
    equal(diff, Matrix([0, R(56, 3), 0, -R(31, 6)]))
    print("Iyer coefficients [constant, Delta, t-1/2, (t-1/2)^2]:", list(diff))


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run without -O so all assertions are enabled.")
    environment()
    for length in (1, 2):
        chain(length)
    iyer()
