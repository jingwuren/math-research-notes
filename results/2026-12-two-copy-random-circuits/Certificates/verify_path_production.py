#!/usr/bin/env python3
"""Verify the exact qubit continuous-time constant 1/5 in the unit-rate convention.

All fields and proposals use integer data. The matrix tests are rational.
"""

import json
import math
from fractions import Fraction as F
from itertools import permutations, product
from pathlib import Path

import numpy as np

from verify_path_entropy import NODES, WEIGHTS, check_nodes, check_pd, projection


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


FLOOR = F(4, 15)
SLOPE = F(1, 5)
RATE = F(2, 5)
R = F(10, 9)
ADJUST = {F(1, 2): F(1), F(1, 4): F(17, 25)}


def check_sharp_rules():
    # Contract the outer uniform Gaussian nodes toward 1/2.
    assert F(387, 1000) ** 2 < F(3, 20)
    # Expand the two nonzero Radau nodes, preserving their mass and mean.
    a, b = F(355, 1000), F(845, 1000)
    assert a < F(NODES[1][1], 10**10)
    assert b > F(NODES[1][2] + 1, 10**10)
    w = (b * F(7, 18) - F(1, 6)) / (b - a)
    assert 0 < w < F(7, 18)
    assert a * w + b * (F(7, 18) - w) == F(1, 6)


def correction(f):
    if abs(f) in ADJUST:
        return ADJUST[abs(f)]
    return FLOOR + SLOPE * abs(f)


def data(f, tail=False):
    assert tail == (abs(f) <= F(1, 8))
    pos, neg = [], []
    half = F(1, 2)
    x, y, w, e = np.eye(4, dtype=int).astype(object)
    mu = (half + f / 2) / (1 + f / 4)
    nu = (F(1, 4) + f) / (1 + f / 4)

    def entropy(out, weight, m, v, p, rev=False):
        upper = int(out is neg)
        if tail:
            assert upper and not rev
            c, d = F(355, 1000), F(845, 1000)
            e0 = (d * F(7, 18) - F(1, 6)) / (d - c)
            terms = [(F(0), F(1, 9)), (c, e0), (d, F(7, 18) - e0)]
        else:
            terms = [(F(a, 10**10), F(b, 10**9)) for a, b in zip(NODES[upper], WEIGHTS[upper])]
        for sign in (1, -1):
            for t, coeff in terms:
                if rev:
                    t = 1 - t
                out.append((weight * coeff / 2, v, (1 + sign * m) * p + sign * t * v))

    for sign in (1, -1):
        p = half * ((1 + sign * nu) * e + sign * y)
        ell = F(2, 5) * (1 + sign)
        v = half * (x + sign * w - sign * ell * y)
        if tail:
            terms = ((F(113, 1000), F(5, 18)), (half, F(4, 9)), (F(887, 1000), F(5, 18)))
            for eps in (1, -1):
                for t, coeff in terms:
                    pos.append((coeff / 2, v, (1 + eps * ell) * p + eps * t * v))
        else:
            entropy(pos, 1, ell, v, p)
            entropy(pos, 1, ell, v, p, True)
        p = half * ((1 + sign * mu) * e + sign * x)
        ell = (sign * half + f) / (1 + sign * f / 2)
        v = half * (y + sign * w - sign * ell * x)
        if abs(f) >= F(1, 4):
            entropy(pos, correction(f), ell, v, p)
        else:
            pos.append((correction(f), v, p - sign * R * v))
    if abs(f / 2) >= F(1, 4):
        entropy(neg, RATE + correction(f / 2), mu, x, e)
    else:
        entropy(neg, RATE, mu, x, e)
        neg.append((correction(f / 2), x, e - R * x))

    def split(entries):
        a, v, q = (np.array(t, dtype=object) for t in zip(*entries))
        return a, v[:, :3], q

    vertices = np.array(
        [[i - mu, k - nu, i * k - mu, 1] for i, k in product((1, -1), repeat=2)], dtype=object
    )
    return (*split(pos), *split(neg), vertices)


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


def tail_witness():
    source = CENTER
    raw = np.array([F(int(k), 10**8) for k in source.split()], dtype=object)
    a, A, U, b, B, V, t = data(F(0), True)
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
    v = np.array([F(1), F(3, 2), F(1, 2)], dtype=object)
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


def tail_matrices(f, witness):
    L, J, K, D, null = witness
    check_tensors(J, K)
    a, A, U, b, B, V, t = data(f, True)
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
        result.append(((1 + f / 4) * (1 - f * f / 4)) * H)
    return np.array(result, dtype=object)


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


def verify_tail():
    wt = tail_witness()
    L, J, K, D, y = wt
    zero = tail_matrices(F(0), wt)
    assert y[0] == 1 and np.all(zero @ y == 0)
    check_pd(zero[:, 1:, 1:])
    for sign in (1, -1):
        s = np.array([F(k, 10**7) for k in SLOPES[sign]], dtype=object)
        dl = np.outer(s, y) / (y @ y)
        vals = [zero]
        for k in range(1, 7):
            h = F(k, 6 * 2**16)
            vals.append(tail_matrices(sign * h, (L + h * dl, J, K, D, y)))
        coeff = interpolate(vals)
        for mat in coeff[1:]:
            check_pd(mat)
    print("Both tail intervals verified", flush=True)


def verify_finite(sign, j):
    f = F(sign, 2**j)
    augmented = j >= 3
    a, A, U, b, B, V, t = data(f, augmented)
    n = 3 + len(b) + (9 if augmented else 0)
    scale = 10 ** (9 if augmented else 10)
    raw = np.array([F(int(x), scale) for x in FIELDS[str(sign * j)]], dtype=object)
    cut = len(a) * n
    L = raw[:cut].reshape(len(a), n)
    J = projection(raw[cut : cut + 27].reshape(3, 3, 3))
    if augmented:
        K = projectK(raw[cut + 27 : cut + 108])
        D = raw[cut + 108 :].reshape(9, n)
        check_pd(tail_matrices(f, (L, J, K, D, None)))
    else:
        assert raw.size == cut + 27
        check_pd(matrices(f, (L, J)))


def verify():
    if not __debug__:
        raise RuntimeError("Run without Python optimization (-O).")
    check_nodes()
    check_sharp_rules()
    verify_tail()
    for sign in (1, -1):
        for j in range(1, 16):
            verify_finite(sign, j)
        print("Individual fields verified, sign", sign, flush=True)
    print("172 exact positive-definiteness tests passed.")
    print("Unit-rate complete constant at least", RATE / 2)


SLOPES = {
    1: [
        -220144,
        -220359,
        -220573,
        -1975663,
        -1958294,
        -1940926,
        -4057646,
        1230586,
        -836022,
        -2902629,
        2437442,
        4504049,
        6570656,
        2511568,
    ],
    -1: [
        205474,
        235103,
        264732,
        1070636,
        -1329329,
        -3729294,
        -1631542,
        -1716440,
        -1977594,
        -2238747,
        -1563932,
        -1302779,
        -1041626,
        -2943830,
    ],
}

# At zero field, a rational projection of this integer proposal fixes
# the common kernel. The four PSD tests below the projection are exact.
CENTER = """
60820428 -46954608 67275243 -237709 -2552801 -2350692 -1440482 663598 -267766 -5176036 5268832 20611477
-16555377 -37996349 2814478 -8931488 -4686461 -1519384 7939291 93045170 -70577841 72056525 -730775 -2755820
-3940669 231749 -1703366 -790220 -398155 -11309797 28502872 -6404265 -54125343 13792662 -4292328 -13911248
-2835173 1718440 171019461 -111168847 92187674 -5343908 -1703698 10059200 -5359734 -7983788 -2141262 -8064855
-81386668 21598390 64802795 -20272428 25919518 13772198 -23190962 8360339 -72045457 231689338 -152845417 460700528
8503950 -2878935 -2988396 2672567 -3034854 1770245 -117345140 138211839 36833063 -153452640 -57297246 -56316307
-43878408 17882660 -2098309 83029324 75131067 -16595858 194962391 -302021 -1798577 -463627 2190249 819665
-8041952 -15944914 73988429 -25362517 -47206704 47990975 -30750561 1353283 -14792008 14877936 54253814 119750126
-99407888 31564086 5266954 7396001 -1028624 4982414 12599437 8224160 74211419 65739019 -22932642 -32365641
-768763 2834390 -9479514 5234646 -7037034 50366978 64328697 -2910970 101013666 2634347 889770 -6431331
3282480 -660265 519931 -14815224 59766781 -23685901 -392119 8089587 -486949 -8717153 -12379460 4020741
33906959 126133941 -66228785 34216549 609340 3323267 1335556 1406191 3597109 -822660 10894239 997477
-29436549 -13496898 64460391 -15694335 10606306 30183801 -7597664 12348541 148091162 -67114384 26069805 1275643
5145228 1826829 245643 2621648 -808926 -3403018 4343398 -30590597 30522127 54876179 -8935312 2734880
15926764 1973967 -12040358 166935667 -63331823 45431706 -2392763 -248414 3816017 -1433533 -6755848 -1779060
-8833462 -46358192 -20161027 158964864 -3106248 40984151 -879122 -30277728 7029939 -70116667 110619506 -64551251
37297142 -92508 2150099 916190 1073654 4371072 -916958 23187409 -4154933 -25590516 -30382797 62489025
-17323658 14390149 33586128 -10137097 21474524 65836071 -54228388 23908391 407178 1286240 -140507 2598760
6519246 -251027 51449752 -8554945 -14912937 -49900263 48215784 -18784776 17719879 30158716 -7673773 26720008
-101398593 58899959 -154454140 1792653 3615226 261796 281999 11808653 16266827 96447651 6635359 -7429479
-1520918 -14540113 14913932 -5880610 -7686074 438406 2073874 -28750465 56965495 -54413099 -1532915 -3675395
317901 -2122433 4217558 5775478 58027837 -4757551 8871811 -4324637 9802787 -16700413 -765050 1349406
5819583 -11319740 0 24857239 29832106 24857239 -4634331 -50220419 29832106 -50220419 20231017 -49714478
2317165 42040692 2317165 -0 -2052352 42040692 -2052352 15203271 -59664211 8179727 -10115509 8179727
4104704 -7601635 -10115509 -7601635 -0 -0 12485260 41442845 -12485260 2968990 22567347 -41442845
20894795 -64785266 12485260 32898223 -73100973 2968990 -26012948 12146158 20894795 -12616299 31423401 41442845
-73100973 230226478 22567347 12146158 -44909749 -64785266 31423401 -29863095 -12485260 2968990 22567347 -44774183
26012948 -22489166 -13823311 5406574 -2602970 2968990 -26012948 12146158 26012948 -0 -118790 5406574
118790 -1603509 22567347 12146158 -44909749 -22489166 -118790 490888 -2602970 -1603509 9110591 -41442845
20894795 -64785266 -13823311 5406574 -2602970 28914586 -12731113 29863095 20894795 -12616299 31423401 5406574
118790 -1603509 -12731113 5923149 -9110591 -64785266 31423401 -29863095 -2602970 -1603509 9110591 29863095
-9110591 -0 -3309760 13816570 -38477044 1966059 3197403 23878 1823495 1082971 380415 -8208561
27991141 -4961129 -43084695 7784084 -12330893 -2753150 11806284 -3811662 30888183 3933434 5099177 -26598231
-1328990 -941219 956463 -1325154 -1244774 163138 7406327 -16498504 3109499 28511155 -2602162 5481086
1171126 -7083880 3110003 -20576779 60088083 -38308301 41580188 -404095 -1443432 384139 -435292 -1903153
-1270566 -15222111 -6229511 9448011 -35213768 -2083659 -6772492 3839122 6014481 -1431321 7473691 -13732363
-4913791 28060836 709870 1514652 -194764 1074232 1328246 -259505 1433513 4195135 -19630188 -8580226
38087865 -9542330 5760035 15389819 -2307259 9349635 7633405 -3135130 9234249 -190078 -405356 -142648
-307528 -1088296 -1072 -4261989 990445 8755788 10261408 -22706894 8016330 -4027686 -10961080 1448157
-4497267 -9237819 5359747 -5970707 -389158 846166 63118 -170947 39497 27124 4045455 -23385502
-7563899 14553856 15899537 3882986 6452733 9154068 -3273158 -12003411 -24135043 704552 20998330 993954
1654147 -670333 894565 1895741 139909 5400106 13128514 -14120125 29195542 11522560 1263067 -4618853
320960 208002 -1492542 10883759 -543240 -6028187 -755224 -1318450 234979 -752169 -1168217 -90014
-1808208 -10074213 8307959 -14377885 -4848664 -1617841 2872577 252127 297345 -1899498 -22681604 9480519
19162 1329664 675992 -1105732 1665925 1015414 557411 1373795 40601554 -10218532 -12244353 4675775
-5255047 -5119654 -7876516 3701945 23865301
"""

# Keys are the signed exponents sign(f)*j, where |f|=2**(-j).
# Row-major entries of L,J and, when |f|<=1/8, also K,D.

FIELDS = json.loads(
    Path(__file__).with_name("path_entropy_witnesses.json").read_text(encoding="ascii")
)["continuous"]

if __name__ == "__main__":
    verify()
