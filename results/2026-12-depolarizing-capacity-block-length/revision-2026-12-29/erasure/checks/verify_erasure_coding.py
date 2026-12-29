"""Exhaustive half-erasure calculation for a=b=2. Run with Python 3, NumPy and SymPy.

Amplitudes are integers divided by one common square root. All partial traces,
characteristic polynomials and spectrum comparisons are exact. Only algebraic
root evaluation and base-two logarithms use numerical approximations.
"""
from functools import cache
from itertools import product

import numpy as np
import sympy as sp


# Axes before the Stinespring map are R,A,J1,J2,P1,P2. Afterward they are
# R,B,E,J1,J2,P1,P2. Each J_i is (F_i,S_i) and each P_i is (R,S_i).
R, B, E, J1, J2, P1, P2 = range(7)
BITS = tuple(product(range(2), repeat=2))
EMPTY, BOTH = BITS[0], BITS[-1]
TOL = 1e-12


def magnitude_squared(x):
    return int(x.ravel() @ x.ravel())


def reduced(psi, kept):
    """Unnormalized Gram matrix of the given axes, in the indicated order."""
    others = [i for i in range(psi.ndim) if i not in kept]
    M = psi.transpose(*kept, *others).reshape(
        int(np.prod([psi.shape[i] for i in kept])), -1
    )
    return M @ M.T  # all amplitudes in this example are real


@cache
def spectral_factors(size, raw):
    """Irreducible factors of the characteristic polynomial, omitting zero roots."""
    mat = np.frombuffer(raw, dtype=np.int64).reshape(size, size)
    # Removing identically zero rows and columns preserves the nonzero spectrum.
    use = np.diag(mat) != 0
    assert not mat[~use].any() and np.array_equal(mat, mat.T)
    polynomial = sp.Matrix(mat[np.ix_(use, use)].tolist()).charpoly().as_poly()
    return tuple(sorted((tuple(f.all_coeffs()), m)
                        for f, m in polynomial.factor_list()[1] if f.nth(0)))


@cache
def entropy_from_factors(factors, norm):
    """Evaluate each nonzero algebraic eigenvalue at 48 significant digits."""
    z = sp.Symbol("z")
    total = sp.S.Zero
    entropy = sp.S.Zero
    for coeffs, multiplicity in factors:
        p = sp.Poly.from_list(coeffs, gens=z)
        roots = p.real_roots(radicals=False)
        assert len(roots) == p.degree()
        for root in roots:
            w = (root / norm).evalf(48)
            assert w > 0
            total += multiplicity * w
            entropy -= multiplicity * w * sp.log(w)
    assert abs(total - 1) < 1e-40
    return float((entropy / sp.log(2)).evalf(40))


def spectrum(mat):
    return spectral_factors(len(mat), mat.tobytes()), int(np.trace(mat))


def entropy(mat):
    return entropy_from_factors(*spectrum(mat))


def selected(bits, pair):
    return tuple(i for i, flag in zip(pair, bits) if flag)


def flip(bits):
    return tuple(1 - i for i in bits)


def label(bits):
    return "".join(map(str, bits))


def verify(t):
    # p0 = 1/(1+t^2). The two pure AF states have overlap 1/3 and identical
    # A and F marginals. Their label is visible only in correlations.
    phi = np.array([[[1, 2, 3, 4], [3, -2, -1, 1]],
                    [[1, 2, 3, 4], [-3, 2, 1, -1]]], dtype=np.int64)
    assert np.array_equal(phi.reshape(2, 8) @ phi.reshape(2, 8).T,
                          [[45, 15], [15, 45]])
    for side in (0, 1):
        assert np.array_equal(*(reduced(v, (side,)) for v in phi))
    # V/5 is the amplitude damping isometry with loss probability 9/25.
    V = np.array([[[5, 0], [0, 3]], [[0, 4], [0, 0]]], dtype=np.int64)
    assert np.array_equal(V.reshape(4, 2).T @ V.reshape(4, 2),
                          25 * np.eye(2, dtype=np.int64))

    # Coherently purify both the label and the mask. For fixed r, each
    # string s has its own orthogonal purification label stored in P.
    psi = np.zeros((2, 2, 4, 4, 4, 4), dtype=np.int64)
    for x, weight in enumerate((1, t)):
        for i, j in BITS:
            r = x ^ i ^ j
            psi[r, :, i::2, j::2, 2*r+i, 2*r+j] = weight * phi[x].reshape(2, 2, 2)
    assert magnitude_squared(psi) == 4 * 45 * (1 + t*t)
    # Check product structure of R,A,J_S on the input for every proper S.
    for s in BITS[:-1]:
        aj = (1,) + selected(s, (2, 3))
        assert np.array_equal(2 * reduced(psi, (0,) + aj),
                              np.kron(np.eye(2, dtype=np.int64), reduced(psi, aj)))
    assert not np.array_equal(2 * reduced(psi, (0, 1, 2, 3)),
                              np.kron(np.eye(2, dtype=np.int64),
                                      reduced(psi, (1, 2, 3))))
    state = np.einsum("bea,raijkl->rbeijkl", V, psi)
    assert magnitude_squared(state) == 25 * magnitude_squared(psi) < 10**7

    # Independent Holevo calculation on the original ensemble, without masks.
    outputs = np.einsum("bea,xaf->xbef", V, phi)

    def holevo(side):
        x0, x1 = (reduced(v, (side, 2)) for v in outputs)
        return entropy(x0 + t*t*x1) - (entropy(x0) + t*t*entropy(x1)) / (1 + t*t)

    chi_b, chi_e = holevo(0), holevo(1)
    gap = chi_b - chi_e
    assert gap > 0
    print(f"p0=1/{1+t*t}  chi_BF={chi_b:.12f}  chi_EF={chi_e:.12f}  G={gap:.12f}")
    print(" S  T       S(Bob)         S(Eve)             diff")
    table = {}
    for s, u in product(BITS, repeat=2):
        bob = (B,) + selected(s, (J1, J2)) + selected(u, (P1, P2))
        eve = (E,) + selected(flip(s), (J1, J2)) + selected(flip(u), (P1, P2))
        bmat, emat = reduced(state, bob), reduced(state, eve)
        hb, he = entropy(bmat), entropy(emat)
        table[s, u] = hb - he
        if u not in (EMPTY, BOTH):
            assert spectrum(bmat) == spectrum(emat)
            assert abs(hb - he) < TOL
        print(f"{label(s)} {label(u)} {hb:14.12f} {he:14.12f} {hb-he:+16.12f}")

    def mutual_info(axes):
        return (entropy(reduced(state, (R,))) + entropy(reduced(state, axes))
                - entropy(reduced(state, (R,) + axes)))

    errors = []
    mask_information = 1 - entropy(np.diag(np.array([1, t*t], dtype=np.int64)))
    for s in BITS:
        js = selected(s, (J1, J2))
        ib, ie = mutual_info((B,) + js), mutual_info((E,) + js)
        mi = ib - ie
        pair = table[s, EMPTY] + table[flip(s), BOTH]
        expected = gap if s == BOTH else 0.0
        # H(R)=1 even for the biased label. Test each individual term.
        assert abs(table[s, EMPTY] - (ib - 1)) < TOL
        assert abs(table[flip(s), BOTH] - (1 - ie)) < TOL
        # For biased X, knowing all masks already reveals 1-H(X) bits of R.
        assert abs(ib - (mask_information + chi_b if s == BOTH else 0)) < TOL
        assert abs(ie - (mask_information + chi_e if s == BOTH else 0)) < TOL
        errors.extend([abs(pair - mi), abs(mi - expected), abs(pair - expected)])
        print(f"pair S={label(s)}  sum={pair:+.12f}  MI difference={mi:+.12f}")
    assert len(table) == 16 and max(errors) < TOL
    coherent = sum(table.values()) / 16
    assert abs(coherent - gap / 16) < TOL
    print(f"I_c={coherent:.12f}  G/16={gap/16:.12f}  PASS\n")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run with assertions enabled.")
    for ratio in (1, 10):
        verify(ratio)
