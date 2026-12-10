"""Expected duration for two renewal factories with independent time slices."""

import numpy as np
from numba import njit


@njit(cache=True)
def advance(values, left, right, elapsed, period, mass, fail_left, fail_right):
    count_left = 0 if left == 0 or elapsed < left else 1+(elapsed-left)//period
    count_right = 0 if right == 0 or elapsed < right else 1+(elapsed-right)//period
    residual_left = 0 if left == 0 else 1+(left-elapsed-1)%period
    residual_right = 0 if right == 0 else 1+(right-elapsed-1)%period
    miss_left = fail_left**count_left if left else 0.
    miss_right = fail_right**count_right if right else 0.
    both = mass[0]**count_left if left == right and left > 0 else miss_left*miss_right
    return (both*values[residual_left,residual_right] + (miss_left-both)*values[residual_left,0]
            + (miss_right-both)*values[0,residual_right] + (1-miss_left-miss_right+both)*values[0,0])


@njit(cache=True)
def mean_time(gaps, rules, mass, period):
    count = len(rules)
    if not count:
        return float(gaps[0])
    success_left, success_right = mass[1]+mass[3],mass[2]+mass[3]
    fail_left, fail_right = 1-success_left,1-success_right
    if min(success_left, success_right) <= 0:
        raise ValueError('positive factory yields required')
    ring = np.zeros((3,period+1,period+1))
    for pos in range(count-1,-1,-1):
        values = ring[pos%3]
        for state in range(1+2*period):
            left = state if state<=period else 0
            right = state-period if state>period else 0
            mask = int(left==0)+2*int(right==0)
            action = rules[pos,mask-1]
            if action < 0:
                if state == 0:
                    raise ValueError('jointly unreachable request')
                residual = left+right
                success = success_left if left else success_right
                values[left,right] = residual+period*(1-success)/success+values[0,0]
            else:
                size = 1+int(action>=2)
                elapsed = 2+gaps[pos+size]
                after_left = period if action != 1 else left
                after_right = period if action != 0 else right
                values[left,right] = elapsed+advance(ring[(pos+size)%3],after_left,after_right,
                                                       elapsed,period,mass,fail_left,fail_right)
        aligned = (mass[0]*period+mass[1]*values[0,period]+mass[2]*values[period,0]
                   +mass[3]*values[0,0])/(1-mass[0])
        for left in range(1,period+1):
            values[left,left] = left+aligned
        for difference in range(1,period):
            denom = 1-fail_left*fail_right
            left_first = (fail_left*difference+fail_left*fail_right*(period-difference)
                          +success_left*values[0,difference]+fail_left*success_right*values[period-difference,0])/denom
            right_first = (fail_right*difference+fail_left*fail_right*(period-difference)
                           +success_right*values[difference,0]+fail_right*success_left*values[0,period-difference])/denom
            for lower in range(1,period-difference+1):
                values[lower,lower+difference] = lower+left_first
                values[lower+difference,lower] = lower+right_first
    return gaps[0]+advance(ring[0],period,period,gaps[0],period,mass,fail_left,fail_right)


def analytic_checks():
    for rho in (0.,.5,1.,-1.):
        mass = np.array([1+rho,1-rho,1-rho,1+rho])/4
        first = 11/(1-mass[0]); singles = (mass[1]+mass[2])/(1-mass[0]); parallel = first*(1+singles)+2
        for actions, reference in [([[0,1,0]],first+2), ([[0,1,2],[0,1,0]],parallel),
                                   ([[0,1,0],[0,1,0]],parallel+2*mass[3]/(1-mass[0]))]:
            actual=mean_time(np.zeros(len(actions)+1,np.int64),np.array(actions,np.int8),mass,11)
            assert abs(actual-reference)<1.e-10
    assert mean_time(np.array([13,0,0,0]),np.array([[0,-1,0]]*3,np.int8),np.array([0.,0.,0.,1.]),11)==37


if __name__=='__main__':
    analytic_checks(); print('analytic cases passed')
