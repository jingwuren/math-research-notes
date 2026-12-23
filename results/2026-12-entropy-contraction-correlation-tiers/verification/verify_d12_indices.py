"""Verify exact primal and dual PPT-index certificates using rational arithmetic."""

from math import log
from sympy import Matrix, Rational, eye, kronecker_product, zeros


def outer(vector):
    return vector * vector.T


def maximize_identity_vector(dimension):
    vector = zeros(dimension**2, 1)
    for level in range(dimension):
        vector[level * dimension + level] = 1
    return vector


def input_transpose(matrix, dimension):
    result = zeros(dimension**2)
    for (row, col), value in matrix.todok().items():
        out_row, in_row = divmod(row, dimension)
        out_col, in_col = divmod(col, dimension)
        result[out_row * dimension + in_col, out_col * dimension + in_row] = value
    return result


def positive_semidefinite(matrix):
    """Test by exact Schur complements, discarding zero rows when necessary."""
    assert matrix == matrix.T
    entries = matrix.tolist()
    size = len(entries)
    for pivot_index in range(size):
        pivot = entries[pivot_index][pivot_index]
        if pivot < 0:
            return False
        active = [
            index for index in range(pivot_index + 1, size)
            if entries[index][pivot_index] != 0
        ]
        if pivot == 0:
            if active:
                return False
            continue
        for row in active:
            for col in active:
                entries[row][col] -= (
                    entries[row][pivot_index] * entries[pivot_index][col] / pivot
                )
    return True


def embed_local(matrix, sector, dimension):
    result = zeros(dimension**2)
    pairs = [out * dimension + incoming for out in sector for incoming in sector]
    for (row, col), value in matrix.todok().items():
        result[pairs[row], pairs[col]] = value
    return result


def index_certificate(blocks):
    sizes = [memory * len(weights) for memory, weights in blocks]
    dimension = sum(sizes)
    slices = []
    start = 0
    for size in sizes:
        slices.append(range(start, start + size))
        start += size

    fixed = zeros(dimension**2)
    core = zeros(dimension**2, 1)
    all_omega = maximize_identity_vector(dimension)
    shield = zeros(dimension**2)
    primal_locals = []
    separable_index = complete_index = ppt_index = 0

    for index, ((memory, weights), sector) in enumerate(zip(blocks, slices)):
        assert all(weight > 0 for weight in weights) and sum(weights) == 1
        assert sorted(weights) == list(weights)
        noise = len(weights)
        local_dim = memory * noise
        reciprocals = [1 / weight for weight in weights]
        separable_index += sum(reciprocals[:min(memory, noise)])
        complete_index += sum(reciprocals)
        cap = reciprocals[0] if memory == 1 else sum(reciprocals)
        ppt_index += cap

        local_choi = zeros(local_dim**2)
        local_shield = zeros(local_dim**2)
        for out_memory in range(memory):
            for in_memory in range(memory):
                for out_noise in range(noise):
                    for in_noise in range(noise):
                        outgoing = out_memory * noise + out_noise
                        incoming = in_memory * noise + in_noise
                        row = outgoing * local_dim + incoming
                        if memory > 1:
                            local_shield[row, row] = 1
                        if out_memory != in_memory:
                            continue
                        for memory_col in range(memory):
                            col = (
                                (memory_col * noise + out_noise) * local_dim
                                + memory_col * noise + in_noise
                            )
                            local_choi[row, col] = weights[out_noise]
                            if memory > 1:
                                local_shield[row, col] -= Rational(1, memory)
        embedded = embed_local(local_choi, sector, dimension)
        fixed += embedded
        shield += embed_local(local_shield, sector, dimension)
        local_omega = zeros(dimension**2, 1)
        for sub_memory in range(memory):
            for noisy_level in range(noise):
                coordinate = sector[sub_memory * noise + noisy_level]
                flat = coordinate * dimension + coordinate
                local_omega[flat] = 1
                if memory > 1 or noisy_level == 0:
                    core[flat] = reciprocals[noisy_level] / memory
        primal_locals.append((memory, cap, embedded, outer(local_omega)))

        for other_index, other_sector in enumerate(slices):
            if other_index == index:
                continue
            for outgoing in sector:
                for incoming in other_sector:
                    flat = outgoing * dimension + incoming
                    shield[flat, flat] = 1

    identity_choi = outer(all_omega)
    cp = -identity_choi
    cocp_positive = zeros(dimension**2)
    for memory, cap, embedded, omega in primal_locals:
        cp += (ppt_index / cap) * omega
        local = ppt_index * embedded - (ppt_index / cap) * omega
        if memory == 1:
            cocp_positive += input_transpose(local, dimension)
        else:
            cp += local
    assert cp + input_transpose(cocp_positive, dimension) == ppt_index * fixed - identity_choi
    assert positive_semidefinite(cp)
    assert positive_semidefinite(cocp_positive)
    assert positive_semidefinite(complete_index * fixed - identity_choi)

    assert fixed * shield == zeros(dimension**2)
    assert identity_choi * shield == zeros(dimension**2)
    dual = outer(core) / (2 * (core.T * core)[0]) + shield
    assert positive_semidefinite(dual)
    assert positive_semidefinite(input_transpose(dual, dimension))
    dual_cost = (fixed * dual).trace()
    dual_value = (identity_choi * dual).trace()
    assert dual_cost > 0
    assert dual_value / dual_cost == ppt_index
    return separable_index, ppt_index, complete_index


def uniform_minimal_witness():
    # Regrouped order is memory output/input, noise output/input.
    memory, noise = 2, 3
    p_memory = outer(maximize_identity_vector(memory)) / memory
    p_noise = outer(maximize_identity_vector(noise)) / noise
    signal = kronecker_product(p_memory, p_noise)
    reference_signal = kronecker_product(p_memory, eye(noise**2)) / noise**2
    buffer = kronecker_product(eye(memory**2) - p_memory, eye(noise**2)) / 3
    unnormalized = signal + buffer
    expected = reference_signal + buffer
    matched_pairs = [
        ((out_m * noise + out_n) * memory * noise + in_m * noise + in_n)
        for out_m in range(memory) for in_m in range(memory)
        for out_n in range(noise) for in_n in range(noise)
    ]
    restored_system_reference = zeros((memory * noise)**2)
    for (row, col), value in unnormalized.todok().items():
        restored_system_reference[matched_pairs[row], matched_pairs[col]] = value
    assert positive_semidefinite(unnormalized)
    assert positive_semidefinite(input_transpose(restored_system_reference, memory * noise))
    assert unnormalized.trace() == expected.trace() == 10
    assert signal * unnormalized == signal
    assert signal * expected == signal / 9
    complete_primal = 6 * kronecker_product(p_memory, eye(noise**2) - p_noise)
    assert positive_semidefinite(complete_primal)
    assert (complete_primal * unnormalized).trace() == 0

    for order, comparator in [(11, Rational(67, 100)), (12, Rational(27, 40))]:
        q_in = Rational(9 + 9**(order - 1), 10)
        q_out = (81 + 5**order + Rational(8, 2**order)) / 90
        q_sep = Rational(7**order + 5, 6 * 2**order)
        numerator, denominator = int(comparator.p), int(comparator.q)
        assert q_out**denominator > q_in**numerator
        assert q_sep**denominator < 6**(numerator * (order - 1))
        print(f"order {order}: PPT {log(q_out)/log(q_in):.12f}, "
              f"separable {log(q_sep)/((order-1)*log(6)):.12f}; "
              f"exact separator {comparator}")


def main():
    uniform = ((2, (Rational(1, 3),) * 3),)
    weighted = ((2, (Rational(1, 6), Rational(1, 3), Rational(1, 2))),)
    mixed = weighted + ((1, (Rational(1, 3), Rational(2, 3))),)
    cases = [
        ("M6 uniform", uniform, (6, 9, 9)),
        ("M6 weighted", weighted, (9, 11, 11)),
        ("mixed direct sum", mixed, (12, 14, Rational(31, 2))),
    ]
    for name, blocks, expected in cases:
        certified = index_certificate(blocks)
        assert certified == expected
        print(f"{name}: K_sep, K_PPT, K_cb = {certified}")
    uniform_minimal_witness()


if __name__ == "__main__":
    main()
