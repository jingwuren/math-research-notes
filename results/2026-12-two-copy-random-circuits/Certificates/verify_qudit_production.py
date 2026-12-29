#!/usr/bin/env python3
"""Sharp sign entropy-production certificates on paths for q>=3.

Run with Python 3.10+ and NumPy. The fixed witnesses are in path_entropy_witnesses.json.
All checks use rational arithmetic.
"""

import json
import math
from fractions import Fraction as F
from functools import cache
from itertools import permutations, product
from math import gcd, lcm
from pathlib import Path

import numpy as np


@cache
def proposals():
    path = Path(__file__).with_name("path_entropy_witnesses.json")
    table = json.loads(path.read_text(encoding="ascii"))["qudit_production"]
    assert len(table) == 34
    return table


def projection(tensor):
    """Symmetrize the last two indices and remove the fully symmetric part."""
    h = (tensor + tensor.swapaxes(1, 2)) / 2
    return (2 * h - h.transpose(1, 2, 0) - h.transpose(2, 0, 1)) / 3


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


def projectK(M):
    k = M.reshape(3, 3, 3, 3)
    k = (k + k.swapaxes(0, 2)) / 2
    k = (k + k.swapaxes(1, 3)) / 2
    return (k - sum(k.transpose(p) for p in permutations(range(4))) / 24).reshape(9, 9)


def check_tensors(J, K):
    assert np.all(J == J.swapaxes(1, 2))
    assert np.all(J + J.transpose(1, 2, 0) + J.transpose(2, 0, 1) == 0)
    k = K.reshape(3, 3, 3, 3)
    assert np.all(k == k.swapaxes(0, 2))
    assert np.all(k == k.swapaxes(1, 3))
    assert np.all(sum(k.transpose(p) for p in permutations(range(4))) == 0)


def interpolate(values):
    n = len(values) - 1
    B = np.array(
        [
            [F(math.comb(n, j) * i**j * (n - i) ** (n - j), n**n) for j in range(n + 1)]
            for i in range(n + 1)
        ],
        dtype=object,
    )
    m = np.hstack((B, np.eye(n + 1, dtype=int).astype(object)))
    for k in range(n + 1):
        m[k] /= m[k, k]
        for i in range(n + 1):
            if i != k:
                m[i] -= m[i, k] * m[k]
    inv = m[:, n + 1 :]
    assert np.all(inv @ B == np.eye(n + 1, dtype=int))
    coeff = [sum(c * v for c, v in zip(row, values)) for row in inv]
    for row, ref in zip(B, values):
        assert np.all(sum(c * v for c, v in zip(row, coeff)) == ref)
    return coeff


def quadrature():
    # The relative-entropy upper rule extends the exact positive Radau nodes.
    c, d = F(355, 1000), F(845, 1000)
    e0 = (d * F(7, 18) - F(1, 6)) / (d - c)
    radau = lambda x: 10 * x * x - 12 * x + 3
    assert c < F(3, 5) < d and radau(c) > 0 and radau(d) > 0
    assert 0 < e0 < F(7, 18)
    # The Jeffreys lower rule contracts the uniform Gaussian nodes.
    assert F(387, 1000) ** 2 < F(3, 20)
    return (
        [(F(113, 1000), F(5, 18)), (F(1, 2), F(4, 9)), (F(887, 1000), F(5, 18))],
        [(F(0), F(1, 9)), (c, e0), (d, F(7, 18) - e0)],
    )


def data(t, f):
    lower, upper = quadrature()
    pos, neg = [], []
    s = t / (1 + t * t)
    rate = 2 * (1 - 2 * s)
    R = (1 + 3 * t) / (3 * (1 - t * t))
    C = t / ((1 + t * t) * (1 + t))
    half = F(1, 2)
    x, y, w, e = np.eye(4, dtype=int).astype(object)
    mu = t * (1 + f) / (1 + t * t * f)
    nu = (t * t + f) / (1 + t * t * f)
    for sign in (1, -1):
        p = half * ((1 + sign * nu) * e + sign * y)
        ell = s * (1 + sign)
        v = half * (x + sign * w - sign * ell * y)
        for eps in (1, -1):
            for a, c in lower:
                pos.append((c / 2, v, (1 + eps * ell) * p + eps * a * v))
        p = half * ((1 + sign * mu) * e + sign * x)
        ell = (sign * t + f) / (1 + sign * t * f)
        v = half * (y + sign * w - sign * ell * x)
        pos.append((C * (1 + abs(f)), v, p - sign * R * v))
    for eps in (1, -1):
        for a, c in upper:
            neg.append((rate * c / 2, x, (1 + eps * mu) * e + eps * a * x))
    neg.append((C * (1 + t * abs(f)), x, e - R * x))

    def split(entries):
        a, v, q = (np.array(t, dtype=object) for t in zip(*entries))
        return a, v[:, :3], q

    vertices = np.array(
        [[i - mu, k - nu, i * k - mu, 1] for i, k in product((1, -1), repeat=2)], dtype=object
    )
    return (*split(pos), *split(neg), vertices)


def tail_witness(q):
    T = F(1, q)
    source = proposals()[f"center/{q}"]
    raw = np.array([F(int(k), 10**8) for k in source], dtype=object)
    a, A, U, b, B, V, t = data(T, F(0))
    n = 3 + len(b) + 9
    cut = n * len(a)
    L = raw[:cut].reshape(len(a), n)
    J = projection(raw[cut : cut + 27].reshape(3, 3, 3))
    K = raw[cut + 27 : cut + 108].reshape(3, 3, 3, 3)
    D = raw[cut + 108 :].reshape(3, 3, n)
    K = (K + K.swapaxes(0, 2)) / 2
    K = (K + K.swapaxes(1, 3)) / 2
    K -= sum(K.transpose(p) for p in permutations(range(4))) / 24
    assert np.all(K == K.swapaxes(0, 2))
    assert np.all(K == K.swapaxes(1, 3))
    assert np.all(sum(K.transpose(p) for p in permutations(range(4))) == 0)
    v = np.array([F(1), 1 + T, T], dtype=object)
    z = (A @ v) / U[:, 3]
    u = (B @ v) / V[:, 3]
    y = np.concatenate((v, u, [F(0)] * 9))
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
    return L, J, K.reshape(9, 9), D.reshape(9, n), y


def tail_matrices(T, f, witness):
    L, J, K, D, null = witness
    check_tensors(J, K)
    a, A, U, b, B, V, t = data(T, f)
    n = 3 + len(b) + 9
    eye = np.eye(n, dtype=int).astype(object)
    P, E, R0 = eye[:3], eye[3:-9], eye[-9:]
    W = P.T @ (A.T @ (a[:, None] * L) - B.T @ (b[:, None] * E))
    result = []
    for r in t:
        q, v = U @ r, V @ r
        assert min(q) >= 0 and min(v) >= 0
        H = W + W.T + E.T @ np.diag(b * v) @ E - L.T @ np.diag(a * q) @ L
        H[:3, :3] += sum(r[i] * J[i] for i in range(3))
        H[-9:, -9:] += K
        aug = (R0 - np.kron(r[:3, None], P)).T @ D
        H += aug + aug.T
        result.append(((1 + T * T * f) * (1 - T * T * f * f)) * H)
    return np.array(result, dtype=object)


def verify_tail(q):
    T = F(1, q)
    wt = tail_witness(q)
    L, J, K, D, y = wt
    zero = tail_matrices(T, F(0), wt)
    assert y[0] == 1 and np.all(zero @ y == 0)
    check_pd(zero[:, 1:, 1:])
    for sign in (1, -1):
        s = np.array([F(k, 10**7) for k in proposals()[f"slope/{q}/{sign}"]], dtype=object)
        dl = np.outer(s, y) / (y @ y)
        vals = [zero]
        for k in range(1, 7):
            h = k * T**7 / 6
            vals.append(tail_matrices(T, sign * h, (L + h * dl, J, K, D, y)))
        coeff = interpolate(vals)
        for mat in coeff[1:]:
            check_pd(mat)


def verify_finite(q, sign, j):
    t = F(1, q)
    f = sign * t**j
    raw = np.array(
        [F(int(x), 10**9) for x in proposals()[f"field/{q}/{sign * j}"]], dtype=object
    )
    cut = 14 * 19
    L = raw[:cut].reshape(14, 19)
    J = projection(raw[cut : cut + 27].reshape(3, 3, 3))
    K = projectK(raw[cut + 27 : cut + 108])
    D = raw[cut + 108 :].reshape(9, 19)
    check_pd(tail_matrices(t, f, (L, J, K, D, None)))


def verify_boundary(q):
    lower, upper = quadrature()
    t = F(1, q)
    s = t / (1 + t * t)
    rate = 2 * (1 - 2 * s)
    r = (1 + 3 * t) / (3 * (1 - t * t))
    for ref in (F(0), 2 * s):

        def value(v):
            h = v - ref
            den = [1 - (ref + u * h) ** 2 for u, _ in lower + upper]
            assert min(den) > 0 and 1 - r * h > 0
            weights = [w for _, w in lower] + [-rate * w for _, w in upper]
            val = (1 - r * h) * sum(w / d for w, d in zip(weights, den)) - s
            return val * math.prod(den)

        assert min(interpolate([value(-1 + F(2 * i, 11)) for i in range(12)])) > 0


# For q>=5, interpolate and project the common field-zero witness.
def project(d, raw):
    a, A, U, b, B, V, t = data(d, F(0))
    v = np.array([F(1), 1 + d, d], dtype=object)
    z = (A @ v) / U[:, 3]
    u = (B @ v) / V[:, 3]
    y = np.concatenate((v, u, [F(0)] * 9))
    e = np.array([F(1, 2), F(1, 2), F(-1, 2)], dtype=object)
    h = (
        np.array(
            [F(1), F(1), F(-1)] + [1 + d] * 3 + [1 - d] * 3 + [F(1)] + [F(0)] * 9, dtype=object
        )
        / 9
    )
    assert e @ v == h @ y == 1
    L = raw[:266].reshape(14, 19)
    J = projection(raw[266:293].reshape(3, 3, 3))
    K = projectK(raw[293:374].reshape(9, 9))
    D = raw[374:].copy().reshape(3, 3, 19)
    L = L + np.outer(z - L @ y, h)
    w = U[:, :3].T @ (a * z * z) - V[:, :3].T @ (b * u * u)
    diff = w - v @ J @ v
    assert v @ diff == 0
    for i in range(3):
        J[i] += diff[i] * np.outer(e, e) - e[i] * (np.outer(diff, e) + np.outer(e, diff)) / 2
        line = np.concatenate((J[i] @ v, b * V[:, i] * u, [F(0)] * 9))
        line -= L.T @ (a * U[:, i] * z)
        assert y @ line == 0
        D[i] -= np.outer(D[i] @ y, h)
        D[i] += np.outer(e, line - v @ D[i])
    return L, J, K, D.reshape(9, 19), y


def read_parameters():
    def read(raw, scale):
        return np.array([F(int(k), scale) for k in raw], dtype=object)

    table = proposals()
    begin = read(table["BEGIN"], 857127600000000)
    end = read(table["END"], 10**8)
    shift = {}
    for sign, raw in ((1, table["PLUS"]), (-1, table["MINUS"])):
        data = read(raw, 10**8)
        L = data[:266].reshape(14, 19)
        J = projection(data[266:293].reshape(3, 3, 3))
        K = projectK(data[293:374].reshape(9, 9))
        D = data[374:].reshape(9, 19)
        check_tensors(J, K)
        shift[sign] = L, J, K, D
    return begin, end, shift


# Clear common denominators before forming matrix products. All arrays
# contain Python integers. The result represents an integer numerator
# matrix and a common positive denominator.
def scale_ints(parts):
    d = lcm(*(x.denominator for part in parts for x in part.flat))
    return d, tuple(
        np.array([x.numerator * (d // x.denominator) for x in part.flat], dtype=object).reshape(
            part.shape
        )
        for part in parts
    )


def evaluate(t, f, wt, n=40, direct=False):
    q = 1 / t
    L, J, K, D, y = wt
    check_tensors(J, K)
    S, (L, J, K, D) = scale_ints((L, J, K, D))
    U0, (a, A, U, b, B, V, vs) = scale_ints(data(t, f))
    Y0, (Y,) = scale_ints((y * q,))
    eye = np.eye(19, dtype=int).astype(object)
    P, E, R0 = eye[:3], eye[3:-9], eye[-9:]
    W = P.T @ (A.T @ (a[:, None] * L) - B.T @ (b[:, None] * E) * S) * (U0 * S)
    out = []
    for r in vs:
        q1, v = U @ r, V @ r
        assert min(q1) >= 0 and min(v) >= 0
        M = W + W.T + E.T @ np.diag(b * v) @ E * (S * S) - L.T @ np.diag(a * q1) @ L
        M[:3, :3] += sum(r[i] * J[i] for i in range(3)) * (S * U0 * U0)
        M[-9:, -9:] += K * (S * U0**3)
        aug = (R0 * U0 - np.kron(r[:3, None], P)).T @ D * (S * U0 * U0)
        M += aug + aug.T
        out.append(M)
    M = np.array(out, dtype=object)
    if direct:
        assert np.all(
            M
            == tail_matrices(t, f, wt)
            * F(S**2 * U0**3)
            / ((1 + t * t * f) * (1 - t * t * f * f))
        )
    T = eye * Y0
    T[:, 0] = Y
    M = T.T @ M @ T
    w = (
        (1 + t * t * f)
        * (1 - t * t * f * f)
        * (1 + t * t) ** 4
        * (1 - t * t) ** 6
        * q**n
        / (S**2 * U0**3 * Y0**2)
    )
    div = gcd(w.denominator, *M.flat)
    return M // div * w.numerator, w.denominator // div


def row(q, ep, upper=5, degree=40, direct=False):
    t = F(1, q)
    start, end, slopes = ep
    wt = project(t, start + upper * t * (end - start))
    vals = []
    for k in range(-6, 7):
        f = t * k / 6
        dx = slopes[1 if k >= 0 else -1]
        current = tuple(a + t * abs(f) * b for a, b in zip(wt, dx)) + (wt[-1],)
        vals.append(evaluate(t, f, current, degree, direct and k in (0, 3)))
    d = lcm(*(d0 for _, d0 in vals))
    return np.array([m * (d // d0) for m, d0 in vals], dtype=object), d


def interp6():
    B = interpolate(np.eye(7, dtype=int).astype(object))
    return scale_ints((np.array(B, dtype=object),))


def coefficients(vals):
    _, (U,) = interp6()
    w = np.asarray(vals, dtype=object)
    plus = U @ w[6:].reshape(7, -1)
    minus = U @ w[6::-1].reshape(7, -1)
    return np.concatenate((plus, minus[1:])).reshape(13, 4, 19, 19)


def differences():
    ep = read_parameters()
    # The scaled matrix has degree <=42 in q. Values at 5,...,47
    # determine it. Differences of orders 41 and 42 vanish.
    vals = [row(q, ep, direct=(q == 5)) for q in range(5, 48)]
    d = lcm(*(d0 for _, d0 in vals))
    table = np.array([M * (d // d0) for M, d0 in vals], dtype=object)
    diffs = []
    for h in range(41):
        diffs.append(table[0].copy())
        table = table[1:] - table[:-1]
    assert len(table) == 2 and np.all(table == 0)
    return diffs


def nullspace():
    # One-based indices in the paper. The pivot rows of the
    # nullspace are checked below, also in exact arithmetic.
    e = np.eye(19, dtype=int).astype(object)
    columns = [e[1], e[9], e[14], e[2] + e[11] + e[13], e[15], e[17], e[18]]
    W = np.array(columns, dtype=object).T
    pivots = [1, 9, 14, 2, 15, 17, 18]
    assert np.all(W[pivots] == np.eye(7, dtype=int))
    return W, pivots


def check_diff(diff):
    count = 0
    for h, row0 in enumerate(diff):
        M = coefficients(row0)
        assert np.all(M == M.swapaxes(2, 3))
        assert np.all(M[0, :, 0, :] == 0)
        skip = []
        if h == 40:
            W, skip = nullspace()
            assert np.all(M @ W == 0)
        for i, mats in enumerate(M):
            indices = [k for k in range(19) if k not in skip and (k or i)]
            reduced = mats[:, indices, :][:, :, indices]
            low = []
            for mat in reduced:
                height = max(abs(v) for v in mat.flat)
                base = mat * 10**18 // height
                base -= len(indices) * np.eye(len(indices), dtype=int).astype(object)
                low.append(base)
            check_pd(np.array(low, dtype=object))
            count += len(mats)
    assert count == 2132
    print("2132 matrix tests passed for q>=5.", flush=True)


def endpoint():
    lower, upper = quadrature()
    rows = []
    for q in range(5, 35):
        t = F(1, q)
        s = t / (1 + t * t)
        rate = 2 * (1 - 2 * s)
        r = (1 + 3 * t) / (3 * (1 - t * t))
        batch = []
        for m in (F(0), 2 * s):

            def val(z):
                h = z - m
                den = [1 - (m + u * h) ** 2 for u, _ in lower + upper]
                weights = [w for _, w in lower] + [-rate * w for _, w in upper]
                v = (1 - r * h) * sum(w / d for w, d in zip(weights, den)) - s
                return v * math.prod(den) * (1 + t * t) ** 13 * (1 - t * t) * q**28

            for sign in (1, -1):
                batch.append(interpolate([val(F(sign * i, 11)) for i in range(12)]))
        rows.append(batch)
    rows = np.array(rows, dtype=object)
    count = 0
    for h in range(29):
        assert min(rows[0].flat) >= 0
        count += rows[0].size
        rows = rows[1:] - rows[:-1]
    assert np.all(rows == 0)
    assert count == 1392
    print("1392 endpoint coefficient tests passed for q>=5.", flush=True)


def verify():
    if not __debug__:
        raise RuntimeError("Run without Python optimization (-O).")
    quadrature()
    for q in (3, 4):
        verify_boundary(q)
        verify_tail(q)
        for sign in (1, -1):
            for j in range(1, 7):
                verify_finite(q, sign, j)
        print(
            "Both boundary polynomials and all 100 matrix checks passed for q =", q, flush=True
        )
    endpoint()
    check_diff(differences())
    print("2332 matrix checks and 1440 scalar coefficient checks passed.")


if __name__ == "__main__":
    verify()
