"""Certify the order-one PPT/separable gap for the partial reset."""

from decimal import Decimal, ROUND_CEILING, ROUND_FLOOR, localcontext
from fractions import Fraction


def atanh_log_interval(value):
    """Enclose log(value) for 1 <= value <= 2 by its atanh series."""
    assert 1 <= value <= 2
    z = (value - 1) / (value + 1)
    terms = 48
    partial_sum = sum(
        2 * z ** (2 * index + 1) / (2 * index + 1)
        for index in range(terms)
    )
    tail = 2 * z ** (2 * terms + 1) / ((2 * terms + 1) * (1 - z * z))
    return partial_sum, partial_sum + tail


def log_interval(value):
    """Reduce a positive rational to the interval [1, 2]."""
    assert value > 0
    if value < 1:
        low, high = log_interval(1 / value)
        return -high, -low

    exponent = 0
    while value > 2:
        value /= 2
        exponent += 1
    low, high = atanh_log_interval(value)
    log_two_low, log_two_high = atanh_log_interval(Fraction(2))
    return low + exponent * log_two_low, high + exponent * log_two_high


def scalar_f_interval(value):
    """Enclose x log(x) - x + 1."""
    low, high = log_interval(value)
    return value * low - value + 1, value * high - value + 1


def positive_ratio(numerator, denominator):
    assert numerator[0] >= 0 and denominator[0] > 0
    return numerator[0] / denominator[1], numerator[1] / denominator[0]


def decimal_interval(bounds):
    with localcontext() as context:
        context.prec = 24
        endpoints = []
        for value, rounding in zip(bounds, (ROUND_FLOOR, ROUND_CEILING)):
            context.rounding = rounding
            endpoints.append(Decimal(value.numerator) / Decimal(value.denominator))
        return tuple(endpoints)


def main():
    m, n = 2, 5
    p = Fraction(1, 20)
    weight = Fraction(1, 16)
    active_dimension = n * n
    padding = (1 - weight) / ((m * m - 1) * active_dimension)
    sectors = [(1, 1), (1, -1), (-1, 1), (-1, -1)]
    ppt_eigenvalues = tuple(
        weight * Fraction(s * t, m * n) + padding * (1 - Fraction(s, m))
        for s, t in sectors
    )
    assert ppt_eigenvalues == (Fraction(1, 80), 0, Fraction(1, 80), Fraction(1, 40))
    m_multiplicity = {s: m * (m + s) // 2 for s in (-1, 1)}
    n_multiplicity = {t: n * (n + t) // 2 for t in (-1, 1)}
    assert sum(
        eig * m_multiplicity[s] * n_multiplicity[t]
        for eig, (s, t) in zip(ppt_eigenvalues, sectors)
    ) == 1

    a = 1 - p
    b = a + p * active_dimension
    assert b + (active_dimension - 1) * a == active_dimension
    log_a, log_b = log_interval(a), log_interval(b)
    output = tuple(
        b * log_b[index] + (active_dimension - 1) * a * log_a[index]
        for index in (0, 1)
    )
    input_value = tuple(
        active_dimension * endpoint for endpoint in log_interval(Fraction(active_dimension))
    )
    ppt_ratio = positive_ratio(output, input_value)

    sep_cap = Fraction(m * n)
    separable_upper = positive_ratio(
        scalar_f_interval(a + p * sep_cap), scalar_f_interval(sep_cap)
    )
    assert Fraction("0.0070225645413") < ppt_ratio[0]
    assert ppt_ratio[1] < Fraction("0.0070225645414")
    assert Fraction("0.0063288250581") < separable_upper[0]
    assert separable_upper[1] < Fraction("0.0063288250582")
    assert separable_upper[1] < ppt_ratio[0]
    print("PPT partial-transpose eigenvalues:", ppt_eigenvalues)
    print("PPT witness ratio:", decimal_interval(ppt_ratio))
    print("Separable upper bound:", decimal_interval(separable_upper))


if __name__ == "__main__":
    main()
