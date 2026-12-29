#!/usr/bin/env python3
"""Exact verification of the uniform two-copy path deficit 9/25.

Run with no arguments to check the fixed rational witnesses, including the
singular endpoint. Option --search independently searches for the 22
nonzero-field witnesses by SciPy, then checks them with exact arithmetic.
The near-zero certificate is always fixed. No numerical optimizer is involved
in the default proof verification.
"""

import argparse
import json
import math
from fractions import Fraction as F
from itertools import permutations, product
from pathlib import Path

import numpy as np

if not __debug__:
    raise RuntimeError("This certificate requires assertions. Do not use python -O.")

DELTA = F(16, 25)
R = F(8, 9)
# Lower and upper quadrature nodes (units 10^-10) and weights (10^-9).
NODES = ((885879595, 4094668644, 7876594617), (0, 3550510257, 8449489742))
WEIGHTS = ((200931813, 229241006, 69826879), (111111211, 330527307, 58361780))


def check_nodes():
    """Isolate the Gaussian and Radau nodes, then bound the exact weights."""
    # The small-field lower rule has two interior nodes between the
    # roots of t^2 - 4t/5 + 1/10, with mass 1/2 and first moment 1/6.
    lower = ((F(4, 25), F(23, 72)), (F(16, 25), F(13, 72)))
    assert all(t * t - 4 * t / 5 + F(1, 10) < 0 for t, _ in lower)
    assert sum(b for t, b in lower) == F(1, 2)
    assert sum(b * t for t, b in lower) == F(1, 6)
    for upper in (0, 1):
        nodes = [F(k, 10**10) for k in NODES[upper]]
        ends = [(x, x + F(1, 10**10)) if x else (x, x) for x in nodes]

        def poly(t):
            return 10 * t * t - 12 * t + 3 if upper else 35 * t**3 - 45 * t * t + 15 * t - 1

        for i, (x, y) in enumerate(ends):
            if x:
                assert poly(x) * poly(y) < 0
            j, k = (i + 1) % 3, (i + 2) % 3
            # Multi-affine numerator and fixed-sign denominator factors.
            numer = [F(1, 12) - (a + b) / 6 + a * b / 2 for a, b in product(ends[j], ends[k])]
            denom = [
                (s - a) * (t - b) for s, t, a, b in product(ends[i], ends[i], ends[j], ends[k])
            ]
            assert min(denom) * max(denom) > 0
            ratios = [n / d for n, d in product(numer, denom)]
            # For a positive affine denominator its ratio is extremal
            # at either basis vector. This covers the entire scalar interval.
            weights = [
                q
                for r in ratios
                for t in ends[i]
                for q in ([r * x / t, r * (1 - x) / (1 - t)] if t else [r])
            ]
            chosen = F(WEIGHTS[upper][i], 10**9)
            assert chosen >= max(weights) if upper else chosen <= min(weights)


def correction(f, tail=False):
    if tail or abs(f) <= F(1, 4096):
        return F(4, 25) + abs(f) / 2
    j = abs(f).denominator.bit_length() - 1
    assert abs(f) == F(1, 2**j)
    return F(4, 25) + F(3, 1000) * (1 + (11 - j) // 2)


def data(f, tail=False):
    """Return the positive and negative terms and the four test vertices."""
    pos, neg = [], []
    half = F(1, 2)
    x, z, w, e = np.eye(4, dtype=int).astype(object)
    mu = (half + f / 4) / (1 + f / 8)
    nu = (F(1, 4) + f / 2) / (1 + f / 8)
    omega = F(2, 5) * (1 + nu)

    def entropy(out, weight, m, v, p):
        upper = int(out is neg)
        for sign in (1, -1):
            if tail:
                rule = (
                    ((F(0), F(1, 4)), (F(2, 3), F(1, 4)))
                    if upper
                    else ((F(4, 25), F(23, 72)), (F(16, 25), F(13, 72)))
                )
            else:
                rule = [
                    (F(t, 10**10), F(b, 10**9)) for t, b in zip(NODES[upper], WEIGHTS[upper])
                ]
            for node, coeff in rule:
                out.append((weight * coeff / 2, v, (1 + sign * m) * p + sign * node * v))

    for sign in (1, -1):
        p = half * ((1 + sign * nu) * e + sign * z)
        l = F(2, 5) * (1 + sign)
        m = (sign * half + f) / (1 + sign * f / 2)
        vx = half * (x + sign * w - sign * l * z)
        vy = half * ((F(5, 2) - sign * m) * z - x + sign * w)
        entropy(pos, DELTA, l, vx, p)
        if abs(f) >= F(1, 4):
            coeff = DELTA if abs(f) == half else DELTA - F(1, 5)
            entropy(pos, coeff, m, vy, p)
        else:
            pos.append((correction(f, tail), vy, p - sign * R * vy))

    neg.append((correction(f / 4, tail), x, e - R * x))
    entropy(neg, 1 - DELTA, nu, z, e)

    def split(entries):
        a, v, q = (np.array(t, dtype=object) for t in zip(*entries))
        return a, v[:, :3], q

    vertices = np.array(
        [
            [i - mu, F(2, 5) * (i + j) - nu, F(2, 5) * (1 + i * j) - omega, 1]
            for i, j in product((1, -1), repeat=2)
        ],
        dtype=object,
    )
    return (*split(pos), *split(neg), vertices)


def projection(tensor):
    """Symmetrize the last two indices and remove the fully symmetric part."""
    h = (tensor + tensor.swapaxes(1, 2)) / 2
    return (2 * h - h.transpose(1, 2, 0) - h.transpose(2, 0, 1)) / 3


def find_witness(f, initial=None):
    """Optional floating point search, always followed by exact checks."""
    from scipy.optimize import minimize

    a, A, U, b, B, V, t = (np.asarray(r, float) for r in data(f))
    n = 3 + len(b)
    eye = np.eye(n)
    P, E = eye[:3], eye[3:]
    T = np.sqrt(a)[:, None] * (A @ P)
    den = t @ U.T
    neg = -P.T @ B.T @ (b[:, None] * E)
    neg = neg + neg.T + np.array([E.T @ np.diag(r * b) @ E for r in t @ V.T])

    def unpack(y):
        return y[:-27].reshape(T.shape), projection(y[-27:].reshape(3, 3, 3))

    def objective(y):
        L, J = unpack(y)
        matrices = neg + T.T @ L + L.T @ T - L.T @ (den[:, :, None] * L)
        matrices[:, :3, :3] += np.einsum("ij,jkl->ikl", t[:, :3], J)
        val, vec = np.linalg.eigh(matrices)
        val = np.minimum(0.0, val - 1.0e-5)
        grad = (vec * val[:, None, :]) @ vec.swapaxes(1, 2)
        lgrad = 2 * ((T - den[:, :, None] * L) @ grad).sum(axis=0)
        jgrad = projection(np.einsum("ij,ikl->jkl", t[:, :3], grad[:, :3, :3]))
        return (val**2).sum() / 2, np.r_[lgrad.ravel(), jgrad.ravel()]

    if initial is None:
        y = np.r_[T.ravel(), np.zeros(27)]
    else:
        y = np.r_[(initial[0] * np.sqrt(a)[:, None]).ravel(), initial[1].ravel()]
    result = minimize(
        objective,
        y,
        method="L-BFGS-B",
        jac=True,
        options=dict(ftol=1.0e-19, gtol=1.0e-13, maxiter=15000, maxcor=30),
    )
    L, J = unpack(result.x)
    return L / np.sqrt(a)[:, None], J


def rationalize(witness):
    convert = np.vectorize(lambda x: F(round(float(x) * 10**10), 10**10), otypes=[object])
    L, J = map(convert, witness)
    return L, projection(J)


def matrices(f, witness):
    L, J = witness
    assert np.all(J == J.swapaxes(1, 2))
    assert np.all(J + J.transpose(1, 2, 0) + J.transpose(2, 0, 1) == 0)
    a, A, U, b, B, V, t = data(f)
    eye = np.eye(3 + len(b), dtype=int).astype(object)
    P, E = eye[:3], eye[3:]
    W = P.T @ (A.T @ (a[:, None] * L) - B.T @ (b[:, None] * E))
    result = []
    for r in t:
        q, v = U @ r, V @ r
        assert min(q) >= 0 and min(v) >= 0
        H = W + W.T + E.T @ np.diag(b * v) @ E - L.T @ np.diag(a * q) @ L
        H[:3, :3] += sum(r[i] * J[i] for i in range(3))
        result.append(H)
    return np.array(result, dtype=object)


def check_pd(mats):
    """Positive integer leading minors by fraction-free elimination."""
    for mat in mats:
        assert np.all(mat == mat.T)
        assert all(isinstance(x, (F, int)) for x in mat.flat)
        scale = math.lcm(*(x.denominator for x in mat.flat))
        z = [[int(x * scale) for x in row] for row in mat]
        prev = 1
        for k in range(len(z)):
            p = z[k][k]
            assert p > 0
            for i in range(k + 1, len(z)):
                for j in range(k + 1, len(z)):
                    z[i][j], r = divmod(z[i][j] * p - z[i][k] * z[k][j], prev)
                    assert r == 0
            prev = p


# A fixed rounded numerical proposal, in units of 10^-6.
# Rows encode L (10*17), J (3*3*3), K (9*9) and D (9*17), in that order.
SEED = """
276276 -262434 386764 9201 -14549 149246 -42567 21949 -89734 -23458 36366 -10123 -38140 32698 -27467 60645 -245465
261329 -440921 396454 131097 -16053 234474 -55370 36354 -145529 -42201 -23601 2617 -43597 23983 -47867 96115 -299254
1687682 -210140 3533180 -818565 40095 207038 78438 -33422 -77417 -24229 -20202 -92769 -269899 -6784 299305 570497 -1026182
-271982 512601 -1891629 2205790 10063 -92134 28702 -109586 97363 17628 -353587 -68452 -165592 -46092 224955 224610 -167141
-47943 734758 377211 -137785 106899 8275 48769 149627 2250 -135385 127874 72193 53340 -158789 109767 152287 258523
885648 -171417 -425134 -38907 4253 164191 -2929 225082 54066 91849 121901 199183 150205 237277 134491 95384 -29439
1400722 347897 -963384 -333116 78522 -189843 55067 -119267 -6674 39657 261075 226772 204378 229166 264890 185793 -237650
480762 -399297 -150989 396648 -32220 168249 -28159 366267 -17258 47829 65592 123671 90817 204420 44152 48306 -52318
-129109 -521681 -377719 1670126 11079 39802 9382 16410 -80887 -64612 65568 53834 4892 132200 -129111 -94541 -124909
201468 777993 -1012990 -13740 116970 52208 134694 -20557 157286 65097 -155406 -20879 -4906 -264188 254092 180001 413887
0 43287 -106492
43287 -99702 337558
-106492 337558 -728263
-86574 49851 21073
49851 0 -108700
21073 -108700 490973
212984 -358631 364132
-358631 217400 -245486
364132 -245486 0
0 -5152 73653 5152 43351 -20627 -73653 44419 -91306
-5152 34839 -3225 43351 -99073 49850 44419 -62090 79111
73653 -3225 422019 -20627 49850 -167114 -91306 79111 15630
5152 43351 -20627 -208243 99073 -108852 -44360 35621 -10061
43351 -99073 49850 99073 0 23336 35621 -23336 56941
-20627 49850 -167114 -108852 23336 -140590 -10061 56941 -54172
-73653 44419 -91306 -44360 35621 -10061 -56794 29013 -15630
44419 -62090 79111 35621 -23336 56941 29013 -87172 54172
-91306 79111 15630 -10061 56941 -54172 -15630 54172 0
-3384 18578 -28815 -11021 2990 -827 10074 -9098 35272 -2110 -22501 -33377 -27176 14536 17285 4589 42126
9970 -17588 21663 2620 69 5534 -97 -3578 -18852 14598 -3874 19710 13287 -26623 3406 10923 -37585
42367 112574 -170721 -94165 -11519 6268 -10132 -289 -18260 -378 -39527 -1614 -14751 3019 -25351 -14764 -43024
-8481 -1359 -2041 -1602 3428 11429 -2504 2555 21729 -76472 26860 132800 -4310 67268 19116 -17416 12672
38009 -36292 8307 -7973 -3509 14125 -4555 1319 -34817 76331 -22712 -106295 34500 -57498 -30831 3419 -4842
-69809 74304 4084 2669 -2407 4948 -1216 -6447 16565 -20489 183009 37529 28202 123910 -2990 -20121 45706
-15853 -20328 30978 8688 15376 -1063 8211 -1988 51502 -42640 74191 29528 -11624 14833 61501 -18535 43418
-7244 -9449 -4853 -700 3914 -4522 7317 7002 -49086 50593 -90761 -22349 20189 -44838 -16567 68321 -50420
101473 -125144 84782 5988 -3269 17909 3813 -15232 54681 -40956 26602 -13409 -40829 849 4312 -20680 135040
"""


def tail_witness():
    raw = np.array([F(int(k), 10**6) for k in SEED.split()], dtype=object)
    L = raw[:170].reshape(10, 17)
    J = projection(raw[170:197].reshape(3, 3, 3))
    K = raw[197:278].reshape(3, 3, 3, 3)
    D = raw[278:].reshape(3, 3, 17)
    K = (K + K.swapaxes(0, 2)) / 2
    K = (K + K.swapaxes(1, 3)) / 2
    K -= sum(K.transpose(p) for p in permutations(range(4))) / 24
    assert np.all(K == K.swapaxes(0, 2))
    assert np.all(K == K.swapaxes(1, 3))
    assert np.all(sum(K.transpose(p) for p in permutations(range(4))) == 0)
    a, A, U, b, B, V, t = data(F(0), True)
    v = np.array([F(1), F(1), F(1, 4)], dtype=object)
    z = (A @ v) / U[:, 3]
    u = (B @ v) / V[:, 3]
    y = np.concatenate((v, u, [F(0)] * 9))
    # Project onto the affine equations fixing the common null vector.
    L = L + np.outer(z - L @ y, y) / (y @ y)
    h = U[:, :3].T @ (a * z * z) - V[:, :3].T @ (b * u * u)
    d = h - v @ J @ v
    assert v @ d == 0
    for i in range(3):
        J[i] += (d[i] * np.outer(v, v) - v[i] * (np.outer(d, v) + np.outer(v, d)) / 2) / (
            v @ v
        ) ** 2
        line = np.concatenate((J[i] @ v, b * V[:, i] * u, [F(0)] * 9))
        line -= L.T @ (a * U[:, i] * z)
        assert y @ line == 0
        D[i] -= np.outer(D[i] @ y, y) / (y @ y)
        D[i] += np.outer(v, line - v @ D[i]) / (v @ v)
    assert np.all(J == J.swapaxes(1, 2))
    assert np.all(J + J.transpose(1, 2, 0) + J.transpose(2, 0, 1) == 0)
    return L, J, K.reshape(9, 9), D.reshape(9, 17), y


def tail_matrices(f, witness):
    L, J, K, D, null = witness
    a, A, U, b, B, V, t = data(f, True)
    eye = np.eye(17, dtype=int).astype(object)
    P, E, R0 = eye[:3], eye[3:8], eye[8:]
    W = P.T @ (A.T @ (a[:, None] * L) - B.T @ (b[:, None] * E))
    result = []
    for r in t:
        q, v = U @ r, V @ r
        assert min(q) >= 0 and min(v) >= 0
        H = W + W.T + E.T @ np.diag(b * v) @ E - L.T @ np.diag(a * q) @ L
        H[:3, :3] += sum(r[i] * J[i] for i in range(3))
        H[8:, 8:] += K
        aug = (R0 - np.kron(r[:3, None], P)).T @ D
        H += aug + aug.T
        result.append(((1 + f / 8) * (1 - f * f / 4)) * H)
    return np.array(result, dtype=object)


def verify_tail():
    witness = tail_witness()
    t0 = tail_matrices(F(0), witness)
    assert np.all(t0 @ witness[-1] == 0)
    check_pd(t0[:, 1:, 1:])
    for sign in (1, -1):
        vals = [t0] + [tail_matrices(F(sign * i, 4096 * 4), witness) for i in range(1, 5)]
        a, b, c, d, e = vals
        # Exact conversion of values at 0, 1/4, 1/2, 3/4, 1 to Bernstein form.
        B1 = (-25 * a + 48 * b - 36 * c + 16 * d - 3 * e) / 3
        # B1 is the derivative at zero. Add a quarter of it to a.
        B1 = a + B1 / 4
        B3 = e + (-25 * e + 48 * d - 36 * c + 16 * b - 3 * a) / 12
        B2 = (16 * c - a - 4 * B1 - 4 * B3 - e) / 6
        # Verify all five points exactly.
        for i, ref in enumerate(vals):
            check = sum(
                math.comb(4, j) * i**j * (4 - i) ** (4 - j) * v
                for j, v in enumerate((a, B1, B2, B3, e))
            )
            assert np.all(check == 4**4 * ref)
        for block in (B1, B2, B3, e):
            check_pd(block)
    print("Both tail intervals passed", flush=True)


def saved_certificates():
    """Decode flat integer proposals. The field code +/-j denotes +/-2**(-j)."""
    path = Path(__file__).with_name("path_entropy_witnesses.json")
    data_file = json.loads(path.read_text(encoding="ascii"))
    scale = data_file["scale"]
    assert type(scale) is int and scale > 0
    convert = np.vectorize(lambda z: F(z, scale), otypes=[object])
    seen = set()
    for record in data_file["certificates"]:
        L = convert(np.array(record["L"], dtype=object))
        J = projection(convert(np.array(record["J"], dtype=object)).reshape(3, 3, 3))
        for field in record["fields"]:
            assert type(field) is int and 1 <= abs(field) <= 11 and field not in seen
            seen.add(field)
            yield F(1 if field > 0 else -1, 2 ** abs(field)), (L, J)
    assert seen == set(range(-11, 12)) - {0}


def search_certificates():
    for sign in (1, -1):
        previous = None
        for j in range(11, 0, -1):
            f = F(sign, 2**j)
            previous = find_witness(f, previous if j >= 3 else None)
            yield f, rationalize(previous)


def verify(search=False):
    check_nodes()
    verify_tail()
    fields = set()
    for f, witness in search_certificates() if search else saved_certificates():
        fields.add(f)
        m = matrices(f, witness)
        assert m.shape == (4, 10, 10)
        check_pd(m)
    assert fields == {F(s, 2**j) for s in (1, -1) for j in range(1, 12)}
    print("22 individual fields and both tail intervals verified.")
    print("124 rational positive-definiteness tests passed. Sharp deficit = 9/25.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--search",
        action="store_true",
        help="regenerate the 22 finite-field proposals using SciPy",
    )
    verify(parser.parse_args().search)
