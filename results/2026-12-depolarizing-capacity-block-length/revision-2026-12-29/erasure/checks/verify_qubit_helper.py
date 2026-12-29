"""Exact Pauli compression and finite private-information check for qubit erasures.

This tests a mixed binary input. It does not assume that independent erasures
of two qubits co-erase their contents. Requires NumPy and SymPy.
"""
from itertools import product
import numpy as np
import sympy as sp

K = sp.kronecker_product
I = sp.eye(2)
X = sp.Matrix([[0, 1], [1, 0]])
Y = sp.Matrix([[0, -sp.I], [sp.I, 0]])
Z = sp.diag(1, -1)
Q = sp.Rational
L = [K(X, X, Z), K(X, Y, Y), -K(X, Y, X), K(Z, Z, Z)]


def trace_out(A, site):
    """Trace out one qubit, counting sites from the right."""
    def insert(i, b):
        div, rem = divmod(i, 2**site)
        return (2*div+b)*2**site+rem
    return sp.Matrix(A.rows//2, A.cols//2, lambda i, j:
                     sum(A[insert(i, b), insert(j, b)] for b in (0, 1)))


def entropy(A):
    eig = np.linalg.eigvalsh(np.asarray(A, dtype=complex))
    assert eig[0] > -1e-12 and abs(eig.sum()-1) < 1e-12
    x = eig[eig > 1e-14]
    return float(-x @ np.log2(x))


def gap(pair):
    # Amplitude damping with loss probability 9/25.
    def chi(kraus):
        r = sp.eye(pair[0].rows//2)
        ops = [K(a, r) for a in kraus]
        a, b = (sum((k*s*k.H for k in ops), sp.zeros(s.rows)) for s in pair)
        return entropy((a+b)/2)-(entropy(a)+entropy(b))/2
    def ad(t, s):
        return [sp.diag(1, Q(t, 5)), sp.Matrix([[0, Q(s, 5)], [0, 0]])]
    return chi(ad(4, 3))-chi(ad(3, 4))


def main():
    e = sp.eye(2)
    phi = [sp.Matrix([1, 0, 0, s])/sp.sqrt(2) for s in (1, -1)]
    V = sp.Matrix.hstack(*(K(phi[i], e[:, i]) for i in range(2)))
    assert V.H*V == I
    for p, a in zip((I, X, Y, Z), L):
        assert a.H == a and a*V == V*p
        for j in range(3):
            assert trace_out(a, j) == sp.zeros(4)
    print("Exact compression, invariance and 12 single-site traces passed.")

    # Full-rank inputs with a perturbation involving every Pauli on F.
    coeffs = (Z, X, -Y, Z)
    def combine(ops):
        return sum((K(a, b) for a, b in zip(coeffs, ops)),
                   sp.zeros(2*ops[0].rows))/24
    D, H = combine([I, X, Y, Z]), combine(L)
    sigma = sp.eye(4)/4
    prior = [sigma+s*D for s in (1, -1)]
    W = K(I, V)
    assert H*W == W*D and D.trace() == H.trace() == 0
    delta = Q(1, 256)
    rest = sp.eye(16)-W*W.H
    h = int(rest.trace())
    H0 = rest*H*rest
    assert h == 12 and H0.trace() == 0
    # Norm of H and D is at most 4/24 by the triangle inequality.
    assert Q(4, 24) < Q(1, 4) and delta*Q(4, 24) < (1-delta)/h
    other = [rest/h+s*delta/(1-delta)*H0 for s in (1, -1)]
    pair = [delta*W*p*W.H+(1-delta)*r for p, r in zip(prior, other)]
    assert pair[0]-pair[1] == 2*delta*H
    for p, r in zip(prior, pair):
        assert p.trace() == r.trace() == 1 and p.H == p and r.H == r

    g, g0 = gap(prior), gap(other)
    print(f"Original gap {g:.12f} bits, complement-block gap {g0:.12f} bits")
    print("Retained qubits     Holevo difference (bits)")
    values = []
    for mask in product((0, 1), repeat=3):
        states = pair[:]
        for j, keep in enumerate(mask):
            if not keep:
                states = [trace_out(s, 2-j) for s in states]
        if not all(mask):
            assert states[0] == states[1]
        values.append(gap(states))
        print("".join(map(str, mask)), f"{values[-1]: .12f}")
    assert abs(values[-1]-float(delta)*g-float(1-delta)*g0) < 1e-12
    bound = float(delta)*g-float(h*delta**2*(H0*H0).trace()/(1-delta))/np.log(2)
    assert values[-1]+1e-12 >= bound > 0
    assert abs(sum(values)-values[-1]) < 1e-12
    print(f"Average private information {sum(values)/8:.12f} bits")
    print(f"Average via the quadratic penalty bound {bound/8:.12f} bits")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable Python assertions.")
    main()
