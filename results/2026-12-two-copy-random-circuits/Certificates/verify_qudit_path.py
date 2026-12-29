#!/usr/bin/env python3
"""Verify the sharp discrete two-copy path inequality for every integer q >= 3.

The 22 individual fields use fixed integer witnesses. The remaining matrices
are controlled on intervals by Bernstein coefficients and for every q >= 8
by finite differences in q. Run with NumPy and Python assertions enabled.
"""

import json
import math
from fractions import Fraction as F
from itertools import permutations, product
from pathlib import Path

import numpy as np

from verify_path_entropy import check_pd, projection

if not __debug__:
    raise RuntimeError("Exact proof checks require assertions. Do not run with -O.")


def data(t, f, add=None, terminal=0):
    pos = []
    neg = []
    half = F(1, 2)
    x, y, w, e = np.eye(4, dtype=int).astype(object)
    s = t / (1 + t * t)
    r = 4 * t / (3 * (1 - t * t))
    mu = (t + t * t * f) / (1 + t**3 * f)
    nu = (t * t + t * f) / (1 + t**3 * f)
    y0 = (t**3 + f) / (1 + t**3 * f)
    w0 = s * (1 + nu)
    if add is None:
        add = abs(f)

    def entropy(out, weight, m, v, p):
        upper = int(out is neg)
        for sign in (1, -1):
            rule = (
                ((F(0), F(1, 4)), (F(2, 3), F(1, 4)))
                if upper
                else ((F(4, 25), F(23, 72)), (F(16, 25), F(13, 72)))
            )
            for node, coeff in rule:
                out.append((weight * coeff / 2, v, (1 + sign * m) * p + sign * node * v))

    for sign in (1, -1):
        p = half * ((1 + sign * nu) * e + sign * s * (x + y))
        m = (sign * t + f) / (1 + sign * t * f)
        vy = half * (y + sign * w - sign * m * s * (x + y))
        if terminal:
            entropy(pos, 4 if terminal == 1 else 3 - t * t, m, vy, p)
        else:
            pos.append((1 + add, vy, p - sign * r * vy))
    neg.append((1 + add * t * t, x, e - r * x))
    for sign in (1, -1):
        p = half * ((1 + sign * nu) * e + sign * s * (x + y))
        l = s * (1 + sign)
        vx = half * (x + sign * w - sign * l * s * (x + y))
        entropy(pos, 4, l, vx, p)
    for sign in (1, -1):
        for node, coeff in [(F(0), F(1, 4)), (F(2, 3), F(1, 4))]:
            neg.append(
                (
                    (1 - 4 * s * s) * coeff / 2,
                    x + y,
                    (1 + sign * nu) * e + sign * node * s * (x + y),
                )
            )

    def split(entries):
        a, v, q = (np.array(t, dtype=object) for t in zip(*entries))
        return a, v[:, :3], q

    vertices = np.array(
        [[i - mu, j - y0, s * (1 + i * j) - w0, 1] for i, j in product([1, -1], repeat=2)],
        dtype=object,
    )
    return (*split(pos), *split(neg), vertices)


def tail_witness(t, raw):
    raw = raw.copy()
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
    a, A, U, b, B, V, tt = data(t, F(0))
    v = np.array([F(1), 1 + 2 * t * t, t * t], dtype=object)
    z = (A @ v) / U[:, 3]
    u = (B @ v) / V[:, 3]
    y = np.concatenate((v, u, [F(0)] * 9))
    # Project onto the affine equations fixing the common null vector.
    e3 = np.array([F(1, 2) - t * t, F(1, 2), F(0)])
    e17 = (
        np.array(
            [
                1 - 2 * t * t,
                F(1),
                F(0),
                F(1),
                F(2),
                F(2),
                2 * (1 - t * t) / (1 + t * t),
                2 * (1 - t * t) / (1 + t * t),
            ]
            + [F(0)] * 9
        )
        / 19
    )
    L = L + np.outer(z - L @ y, e17)
    h = U[:, :3].T @ (a * z * z) - V[:, :3].T @ (b * u * u)
    d = h - v @ J @ v
    assert v @ d == 0
    for i in range(3):
        J[i] += d[i] * np.outer(e3, e3) - e3[i] * (np.outer(d, e3) + np.outer(e3, d)) / 2
        line = np.concatenate((J[i] @ v, b * V[:, i] * u, [F(0)] * 9))
        line -= L.T @ (a * U[:, i] * z)
        assert y @ line == 0
        D[i] -= np.outer(D[i] @ y, e17)
        D[i] += np.outer(e3, line - v @ D[i])
    assert np.all(J == J.swapaxes(1, 2))
    assert np.all(J + J.transpose(1, 2, 0) + J.transpose(2, 0, 1) == 0)
    return L, J, K.reshape(9, 9), D.reshape(9, 17), y


def integer_arrays(arrays):
    """Scale a tuple of rational arrays by their common positive denominator."""
    n = math.lcm(*(x.denominator for a in arrays for x in a.flat))
    return n, [
        np.array([x.numerator * (n // x.denominator) for x in a.flat], dtype=object).reshape(
            a.shape
        )
        for a in arrays
    ]


def integer_tail(t, f, scaled_witness):
    """Integer numerator of F*M, and one common denominator for all four vertices."""
    nw, (L, J, K, D) = scaled_witness
    nx, (a, A, U, b, B, V, vertices) = integer_arrays(data(t, f))
    eye = np.eye(17, dtype=int).astype(object)
    P, E, R0 = eye[:3], eye[3:8], eye[8:]
    W = (nw * nx) * P.T @ (A.T @ (a[:, None] * L) - nw * B.T @ (b[:, None] * E))
    result = []
    for r in vertices:
        q, v = U @ r, V @ r
        assert min(q) >= 0 and min(v) >= 0
        H = W + W.T + nw**2 * (E.T @ np.diag(b * v) @ E) - L.T @ ((a * q)[:, None] * L)
        H[:3, :3] += (nw * nx**2) * sum(r[i] * J[i] for i in range(3))
        H[8:, 8:] += nw * nx**3 * K
        aug = (nx * R0 - np.kron(r[:3, None], P)).T @ D
        H += nw * nx**2 * (aug + aug.T)
        result.append(H)
    factor = ((1 + t**3 * f) * (1 - t * t * f * f)) / (nw**2 * nx**3)
    return factor.numerator * np.array(result, dtype=object), factor.denominator


# The four rows are rounded witness seeds, not positivity assertions.
SEED_VALUES = """
-2725 4957 448 -1924 1211 1211 1211 1212 42 -33 4 -32 32 10 5
13 0 -2711 4943 -424 -1907 1209 1210 1209 1209 -41 29 3 28 -26
8 5 13 0 1373 -1630 392 6172 508 508 508 508 -894 -214 -48
-116 -106 -57 -26 -23 0 6065 4873 353 -585 -45 -47 -45 -50 -3257
-1016 -212 -871 -821 -201 -106 -115 -3 1365 -1647 460 6218 511 509 511
511 957 156 59 45 165 45 30 33 0 6032 4901 389 -564 -45
-45 -45 -40 3343 952 222 799 881 231 107 87 -3 1385 -1664 -484
6223 507 508 507 506 -956 -157 56 -52 -164 47 24 24 0 6029
4865 -555 -532 -44 -44 -44 -50 -3320 -963 229 -796 -878 243 106 95
-3 1393 -1656 -419 6216 506 506 506 506 874 220 -52 110 112 -68
-24 -21 0 6080 4886 -511 -568 -51 -50 -51 -47 3238 1018 -215 862
826 -214 -107 -122 -3 0 0 -260 0 0 184 -260 184 29 0
0 311 0 0 -221 311 -221 140 519 -495 -14 -495 442 -70 -14
-70 0 0 -784 -50 784 -740 37 50 -76 1164 -784 1317 2 -740
-400 4 -76 90 -1595 -50 2 777 37 4 141 1164 -1595 20756 784
-740 37 1641 400 70 76 -84 4512 -740 -400 4 400 0 -80 -84
80 -5023 37 4 141 70 -80 791 4512 -5023 16110 50 -76 1164 76
-84 4512 -5432 -5974 -20756 -76 90 -1595 -84 80 -5023 -5974 19299 -16110 1164
-1595 20756 4512 -5023 16110 -20756 -16110 0 5 4 -260 -10 0 1 0
0 988 278 1 219 237 0 3 2 0 0 2 199 -2 0
1 0 0 721 217 -2 182 185 -3 -3 -3 0 -18 -10 34
9 3 2 3 2 51 1 -4 -27 -13 10 180 164 -1 10
1 216 -6 -1 1 -1 -1 -950 415 -9 203 -935 -34 -2 2
0 -10 -1 -127 6 1 1 1 -1 950 -415 9 -203 935 34
2 -2 0 19 -27 43 -55 8 7 8 8 -27 2 -17 -32
48 -17 208 189 -2 10 -18 -36 -3 1 1 1 1 -59 81
-1339 -76 81 -4723 3135 9276 1324 4 -27 -49 11 2 2 2 1
65 -83 1451 78 -81 4837 -3081 -9223 -1324 2 0 2 0 0 0
0 0 -1163 1595 -20756 -4511 5022 -16108 19432 17435 309

-1784 3956 2135 -1499 1189 802 1177 1338 334 -1078 635 -819 1146 526 351
831 73 -2971 5797 -780 -1924 1119 1023 1107 1145 -746 1038 299 418 -525
809 776 1566 12 1907 -1301 1152 3942 432 355 430 268 -948 -976 206
-843 352 -423 96 226 79 3684 2415 3408 -134 17 348 30 316 -2082
-2363 -296 -976 -37 8 -154 -465 93 3134 -3564 1657 8299 789 415 766
333 676 -482 407 -1802 694 -686 552 739 111 8663 -1121 5460 4812 -337
825 -365 -81 3775 820 926 -2595 1789 1279 1591 892 263 1219 -836 -2137
5976 699 299 672 154 -1481 597 154 793 -405 -328 47 300 -3 4931
1212 55 1796 324 291 300 84 -3979 -335 556 -508 -864 448 624 182
-56 1172 207 -1192 5624 580 55 568 275 1032 553 -199 1110 -534 -271
-23 158 -7 3767 5002 1780 567 -422 395 -401 660 3167 777 -416 1491
558 955 526 254 58 0 -118 -972 -118 260 1547 -972 1547 269 237
-130 3537 -130 0 -2468 3537 -2468 2256 1944 -5084 -135 -5084 4935 -1128 -135
-1128 0 0 -403 -1474 403 -106 -1552 1474 445 -5177 -403 167 546 -106
-616 971 445 -2772 3287 -1474 546 2710 -1552 971 -880 -5177 3287 -3013 403
-106 -1552 258 616 -2328 1669 1579 -2534 -106 -616 971 616 0 2561 1579
-2561 2526 -1552 971 -880 -2328 2561 -925 -2534 2526 -3132 1474 445 -5177 1669
1579 -2534 18000 -626 3013 445 -2772 3287 1579 -2561 2526 -626 -9180 3132 -5177
3287 -3013 -2534 2526 -3132 3013 3132 0 399 139 -1288 -471 -117 207 -116
4 1239 -30 724 -98 56 954 -695 -639 76 120 371 2077 -399 13
70 12 -158 341 732 -712 316 157 -681 911 843 -48 -531 -433 -398
647 31 90 29 18 950 -209 -258 366 -112 54 353 37 56 262
427 2650 -558 20 30 18 -156 -346 -114 991 873 -984 1211 -1004 -925
7 -264 -331 -1898 479 -10 125 -7 -29 270 203 -1018 -619 886 -1192
939 868 -21 359 -783 147 -82 69 177 64 -46 370 -677 1650 1185
-1337 1836 -573 -566 50 -938 136 -704 268 76 90 78 23 -614 -1449
4051 -270 -2129 2700 -7574 -5784 50 -1527 -350 -168 662 189 160 173 83
339 1650 -3599 -409 2282 -2465 7764 6053 -28 -121 -127 -156 81 17 46
20 3 5124 -3287 2974 2509 -2465 3178 -3049 -3119 421

-784 4760 8203 -170 359 702 449 859 -819 -299 814 -674 253 -74 -77
361 286 -1915 8553 -9237 -632 186 305 196 916 -20 682 -1040 205 -45
-496 1663 3214 -932 1564 -1176 5015 619 513 498 548 378 -1226 -526 485
-257 -514 -131 375 476 -146 4098 2291 -2288 637 -1382 1071 -1394 840 -1853
-488 1813 -540 -473 2426 -83 360 -1026 4413 -2243 18357 7681 286 159 234
1133 -2355 -1037 -1364 -1387 -1261 -3925 3130 2196 745 4642 -3952 12499 9876 1275
-383 1145 -233 1277 352 121 -2962 1557 -1695 2997 1806 1460 1549 2828 -6678
3609 153 -67 188 653 309 10 -312 1362 106 -282 85 771 -935 4444
-1117 -8466 3126 948 225 755 70 -1370 -492 1849 -27 -61 1188 -495 1296
-2076 1887 329 -4167 4519 -42 645 -10 1015 1415 219 1128 1529 101 924
-560 17 -296 3827 -6009 6776 7128 500 833 568 630 1843 163 2719 849
-239 3730 105 1939 -474 0 -160 -916 -160 537 1637 -916 1637 -4231 321
-269 1945 -269 0 6 1945 6 10131 1832 -3583 2116 -3583 -13 -5065 2116
-5065 0 0 -97 -1555 97 -278 -1734 1555 -1790 -2075 -97 804 1732 -278
-463 1294 -1790 -124 2471 -1555 1732 -251 -1734 1294 -6425 -2075 2471 -9810 97
-278 -1734 306 463 -182 5317 -1141 -296 -278 -463 1294 463 0 -14 -1141
14 2536 -1734 1294 -6425 -182 -14 -4213 -296 2536 -2751 1555 -1790 -2075 5317
-1141 -296 8550 2074 9810 -1790 -124 2471 -1141 14 2536 2074 -5931 2751 -2075
2471 -9810 -296 2536 -2751 9810 2751 0 18 -654 427 -504 160 262 184
-28 1127 90 1312 -213 97 1054 -550 284 -220 322 343 422 -475 39
19 23 -188 -52 244 -1441 352 128 -1017 1057 438 302 -1760 -749 -927
1637 214 -196 161 274 90 -481 4885 -25 -637 3431 -1212 -291 350 -211
530 586 147 -80 80 -74 -176 32 -107 1507 708 -651 9 -2278 -598
-246 261 -669 -86 -175 86 275 89 -111 229 162 -1241 -219 658 237
1635 407 33 -105 971 -282 682 -247 -354 -207 9 450 -441 3957 336
-429 4747 -1329 -1298 -353 270 -488 -1340 128 95 -149 19 132 -1759 668
1690 -2740 117 672 -1287 -4128 166 -1777 -1139 -661 1285 330 82 369 68
1110 -432 -2430 1722 274 -1802 2493 4734 -229 1039 -531 -1040 -407 8 -47
-76 124 1916 -2784 9976 674 -2484 2732 -8511 -2568 2084

-238 2729 4532 182 1172 176 1015 394 -428 -597 1683 -417 122 -26 607
1482 740 -337 6506 -5840 -1045 3 683 -130 1213 100 435 -513 89 -204
-1171 1092 1045 -61 1731 -1066 205 1584 -274 859 -299 617 -786 -390 -133
-3 -723 185 601 785 -72 1796 -647 -1608 1516 -783 1552 -779 826 -1379
-474 -385 -142 -522 24 228 4 140 6089 -5973 12643 7409 1034 378 1088
1142 -1170 -1264 -2 -458 -2953 -328 2600 4873 -371 942 2154 6388 12909 767
-1677 680 -429 710 -142 -2089 -2204 870 -2755 2079 2078 1391 1335 3392 -5665
2555 111 368 90 564 57 369 -1137 1257 981 -1135 160 387 -110 2322
1492 -6450 2617 819 436 665 -87 -1492 -257 -346 509 1008 -363 1728 3836
-1891 1145 727 -1815 4858 257 504 239 477 767 360 -141 1280 577 148
-540 -238 -66 2754 -7796 10922 10037 309 1015 345 806 1305 -452 3237 494
-582 4769 63 1307 -735 0 234 235 234 217 521 235 521 -7168 -467
-108 2657 -108 0 142 2657 142 8343 -470 -3178 3584 -3178 -284 -4171 3584
-4171 0 0 307 -392 -307 -44 -1080 392 -1151 -420 307 449 1041 -44
-346 735 -1151 665 1057 -392 1041 -2026 -1080 735 -4372 -420 1057 -3539 -307
-44 -1080 -275 346 -310 3421 -912 999 -44 -346 735 346 0 178 -912
-178 1061 -1080 735 -4372 -310 178 -2175 999 1061 -1042 392 -1151 -420 3421
-912 999 3705 260 3539 -1151 665 1057 -912 -178 1061 260 -2071 1042 -420
1057 -3539 999 1061 -1042 3539 1042 0 89 -81 163 -635 46 123 86
30 1075 -229 358 52 -68 867 -46 653 -326 556 499 702 -786 -52
116 -73 -162 -286 404 -628 69 172 -782 181 -437 239 -385 -1070 -996
626 283 61 231 -35 301 -310 2871 -1 -465 3162 -573 -153 245 -652
354 1267 269 6 161 16 -226 46 76 729 879 -382 376 -1324 -440
-368 199 -238 1196 -351 78 210 63 -169 47 33 -485 -371 661 -193
819 224 194 -449 12 -290 675 -97 189 -107 -49 429 -190 2003 198
-71 2609 -286 -589 -311 -246 -295 -1077 -170 183 -25 159 73 -487 686
215 -1831 226 -696 -223 -1075 -169 -2842 -163 -478 1594 350 -166 288 166
57 -534 -902 1110 43 -787 1411 2421 266 1196 -136 -889 -711 24 5
-31 -80 825 -1351 3145 -413 -1231 1431 -2465 -1461 895
"""
SEEDS = np.array([F(int(u), 10000) for u in SEED_VALUES.split()], dtype=object).reshape(4, 431)


def seed(t):
    if t == F(1, 3):
        return SEEDS[3]
    i = 0 if t <= F(1, 8) else 1
    b = 8 * t - i
    return (1 - b) * SEEDS[i] + b * SEEDS[i + 1]


def matrices(t, f, witness, terminal=0):
    L, J = witness
    assert np.all(J == J.swapaxes(1, 2))
    assert np.all(J + J.transpose(1, 2, 0) + J.transpose(2, 0, 1) == 0)
    a, A, U, b, B, V, t = data(t, f, terminal=terminal)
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


def fast_check(mat):
    """A conservative integer lower matrix followed by exact elimination."""
    n = len(mat)
    assert np.all(mat == mat.T)
    assert all(type(x) in (F, int) for x in mat.flat)
    scale = 10**18
    z = [[int((x * scale) // 1) for x in row] for row in mat]
    for i in range(n):
        z[i][i] -= n
    prev = 1
    for k in range(n):
        p = z[k][k]
        assert p > 0, ("pivot", k, p)
        for i in range(k + 1, n):
            for j in range(i, n):
                z[i][j], r = divmod(z[i][j] * p - z[i][k] * z[k][j], prev)
                assert r == 0
                z[j][i] = z[i][j]
        prev = p


def tail_blocks(t, large=False):
    # Arithmetic here is integer-only after scaling each set of data.
    W = tail_witness(t, seed(t))
    h = t ** (4 if t == F(1, 3) else 3)
    fixed = integer_arrays(W[:4])
    ny, (y,) = integer_arrays(W[4:])
    vals = [integer_tail(t, h * k / 4, fixed) for k in range(-4, 5)]
    den = math.lcm(*(d for _, d in vals))
    values = [(den // d) * mat for mat, d in vals]
    zero = values[4]
    assert np.all(zero @ y == 0)
    out = [72 * zero]
    for sign in (1, -1):
        a, b, c, d, e = [values[4 + sign * i] for i in range(5)]
        # Bernstein coefficients multiplied by 72.
        B1 = 12 * a + (-25 * a + 48 * b - 36 * c + 16 * d - 3 * e)
        B3 = 12 * e + (-25 * e + 48 * d - 36 * c + 16 * b - 3 * a)
        B2 = 12 * (16 * c - a - e) - 4 * (B1 + B3)
        coeff = [72 * a, 6 * B1, B2, 6 * B3, 72 * e]
        for i, ref in enumerate((a, b, c, d, e)):
            check = sum(
                math.comb(4, j) * i**j * (4 - i) ** (4 - j) * v for j, v in enumerate(coeff)
            )
            assert np.all(check == 4**4 * 72 * ref)
        out += coeff[1:]
    # Congruence replacing the first basis vector by the null vector at f=0.
    out = np.array(out, dtype=object)
    out[:, :, :, 0] = out @ y
    out[:, :, :, 1:] *= ny
    out[:, :, 0, :] = y @ out
    out[:, :, 1:, :] *= ny
    assert np.all(out[0, :, 0, :] == 0)
    denominator = 72 * den * ny**2
    if large:
        # Clear the q-dependent factors and a harmless fixed rational denominator.
        factor = (
            F(225625 * t.denominator**80, denominator) * (1 + t * t) ** 10 * (1 - t * t) ** 8
        )
        out = factor.numerator * out
        assert np.all(out % factor.denominator == 0)
        return out // factor.denominator
    return F(1, denominator) * out


def finite():
    path = Path(__file__).with_name("path_entropy_witnesses.json")
    wdata = json.loads(path.read_text(encoding="ascii"))["qudits"]
    cv = np.vectorize(lambda z: F(int(z), 10**10), otypes=[object])
    for q in range(3, 8):
        t = F(1, q)
        for sg in (1, -1):
            for j in range(1, 4 if q == 3 else 3):
                terminal = j if j <= 2 else 0
                f = sg * t**j
                ll, jj = wdata[f"{q}/{sg * j}"]
                w = cv(ll), projection(cv(jj))
                check_pd(matrices(t, f, w, terminal))
        for i, block in enumerate(tail_blocks(t)):
            for mat in block:
                assert np.all(mat == mat.T)
                fast_check(mat if i else mat[1:, 1:])
        print("Checked", q, flush=True)


def end_blocks(t):
    out = []
    for sg in (1, -1):
        for j in (1, 2):
            z = F(1, 12)
            a, A, U, b, B, V, v = data(z, sg * z**j, terminal=j)
            L = np.pad(A / U[:, 3:], ((0, 0), (0, len(b))))
            J = np.full((3, 3, 3), F(0), dtype=object)
            f = sg * t**j
            out.append((1 + t**3 * f) * (1 - t * t * f * f) * matrices(t, f, (L, J), j))
    return np.array(out, dtype=object)


def differences(generator, degree=80):
    """Forward differences in q after clearing denominators."""
    assert degree == 80
    prev = []
    for j in range(degree + 2):
        q = j + 8
        t = F(1, q)
        scale = q**degree * (1 + t * t) ** 10 * (1 - t * t) ** 8
        block = generator(t, large=True) if generator is tail_blocks else scale * generator(t)
        for i in range(j):
            last = prev[i]
            prev[i] = block
            block = block - last
        prev.append(block)
        if j > degree:
            assert np.all(block == 0)
            continue
        for k, mat in enumerate(block.reshape(-1, block.shape[-1], block.shape[-1])):
            assert np.all(mat == mat.T)
            if np.all(mat[0] == 0):
                mat = mat[1:, 1:]
            try:
                fast_check(mat)
            except AssertionError:
                print("Failure", generator.__name__, j, k, flush=True)
                raise
        if j % 10 == 0:
            print(generator.__name__, j, flush=True)


if __name__ == "__main__":
    finite()
    differences(end_blocks)
    differences(tail_blocks)
    print("4480 rational matrix tests passed.")
