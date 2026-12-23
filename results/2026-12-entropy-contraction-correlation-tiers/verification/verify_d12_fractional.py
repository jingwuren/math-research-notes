"""Verify the exact order-11/10 PPT/separable gap of the partial reset."""

from fractions import Fraction as F
from math import log


def tenth_root_bounds(value):
    scale = 10**14
    scaled_power = value * scale**10
    low, high = 0, (1 + int(value))*scale
    while high-low > 1:
        mid = (low+high)//2
        if mid**10 <= scaled_power:
            low = mid
        else:
            high = mid
    assert low**10 <= scaled_power < high**10
    return F(low, scale), F(high, scale)


def power_bounds(value):
    return tuple(value*root for root in tenth_root_bounds(value))


if __name__ == '__main__':
    order = F(11, 10)
    retention = F(1, 20)
    cap = F(10)
    cap_output = 1+retention*(cap-1)
    cap_moment = tenth_root_bounds(cap)
    power_factor_upper = ((power_bounds(cap_output)[1]-1-order*(cap_output-1))
                          /(power_bounds(cap)[0]-1-order*(cap-1)))
    sep_output_upper = 1+power_factor_upper*(cap_moment[1]-1)
    ppt_input_upper = F(15, 16)+tenth_root_bounds(F(25))[1]/16
    ppt_output_lower = F(15, 16)+(power_bounds(F(11, 5))[0]
                                  +24*power_bounds(F(19, 20))[0])/400
    assert sep_output_upper**10000 < cap_moment[0]**67
    assert ppt_output_lower**10000 > ppt_input_upper**67
    print('Exact order-11/10 comparisons: separable < 67/10000 < PPT')
    print(f'Enclosed separable bound approximately {log(float(sep_output_upper))/log(float(cap_moment[0])):.12f}')
    print(f'PPT witness ratio lower bound approximately {log(float(ppt_output_lower))/log(float(ppt_input_upper)):.12f}')
