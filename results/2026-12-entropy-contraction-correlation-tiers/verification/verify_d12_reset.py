"""Exact partial transpose and integer-power certificates for PPT reset separation."""

from decimal import Decimal, localcontext
from fractions import Fraction
from itertools import product


def endpoint_output(cap, order, retention):
    floor = 1 - retention
    return ((floor + retention * cap) ** order + (cap - 1) * floor**order) / cap


def reset_moments(retained_dim, noisy_dim, order, retention):
    signal_weight = Fraction(1, 1 + (retained_dim + 1) * noisy_dim)
    cap = noisy_dim**2
    sep_cap = noisy_dim * min(retained_dim, noisy_dim)
    ppt_in = 1 + signal_weight * (cap ** (order - 1) - 1)
    ppt_out = 1 + signal_weight * (endpoint_output(cap, order, retention) - 1)
    sep_in = Fraction(sep_cap ** (order - 1))
    sep_out = endpoint_output(sep_cap, order, retention)
    return ppt_in, ppt_out, sep_in, sep_out


def log_ratio(numerator, denominator):
    with localcontext() as context:
        context.prec = 65
        numerator = Decimal(numerator.numerator) / Decimal(numerator.denominator)
        denominator = Decimal(denominator.numerator) / Decimal(denominator.denominator)
        return numerator.ln() / denominator.ln()


def partial_transpose_eigenvalues(retained_dim, noisy_dim):
    signal_weight = Fraction(1, 1 + (retained_dim + 1) * noisy_dim)
    shield_weight = signal_weight / (noisy_dim * (retained_dim - 1))
    assert signal_weight + shield_weight * (retained_dim**2 - 1) * noisy_dim**2 == 1
    return {
        (s, t): signal_weight * Fraction(s * t, retained_dim * noisy_dim)
        + shield_weight * (1 - Fraction(s, retained_dim))
        for s, t in product((1, -1), repeat=2)
    }


def main():
    retained_dim, noisy_dim = 2, 3
    retention = Fraction(1, 2)
    eigenvalues = partial_transpose_eigenvalues(retained_dim, noisy_dim)
    assert min(eigenvalues.values()) == 0
    assert all(eigenvalue >= 0 for eigenvalue in eigenvalues.values())
    print("Exact partial-transpose eigenvalues by swap sign", eigenvalues)

    certificates = (
        (3, 17, retention, Fraction(18, 25)),
        (4, 7, retention, Fraction(137, 200)),
        (11, 3, retention, Fraction(67, 100)),
        (16, 3, retention, Fraction(69, 100)),
        (16, 5, Fraction(1, 20), Fraction(3, 25)),
    )
    for order, certificate_noisy_dim, certificate_retention, separator in certificates:
        eigenvalues = partial_transpose_eigenvalues(retained_dim, certificate_noisy_dim)
        assert min(eigenvalues.values()) == 0
        ppt_in, ppt_out, sep_in, sep_out = reset_moments(
            retained_dim, certificate_noisy_dim, order, certificate_retention
        )
        assert ppt_in > 1 and sep_in > 1
        assert ppt_out**separator.denominator > ppt_in**separator.numerator
        assert sep_out**separator.denominator < sep_in**separator.numerator
        print(
            f"Alpha={order}, noisy dimension {certificate_noisy_dim}, p={certificate_retention}: "
            f"exact PPT ratio > {separator} > sep."
        )

    print("alpha | PPT witness ratio | exact separable coefficient")
    for order in (2, 3, 4, 5, 8, 10, 11, 12, 16, 20, 24, 32):
        ppt_in, ppt_out, sep_in, sep_out = reset_moments(
            retained_dim, noisy_dim, order, retention
        )
        print(f"{order:5} {log_ratio(ppt_out, ppt_in):.12f} {log_ratio(sep_out, sep_in):.12f}")


if __name__ == "__main__":
    main()
