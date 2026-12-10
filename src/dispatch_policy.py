"""Finite-horizon injection decisions on the compiler clock."""

import numpy as np
from numba import njit

from latency_expectation import advance


@njit(cache=True)
def service(future, gaps, position, action, left, right, period, mass, fail_left, fail_right):
    following = position + 1 + int(action >= 2)
    elapsed = 2 + gaps[following]
    return elapsed + advance(future[following % 3], period if action != 1 else left,
                             period if action != 0 else right, elapsed, period, mass, fail_left, fail_right)


@njit(cache=True)
def solve(gaps, rules, mass, period, mode, policy):
    """mode 0: optimize; 1: evaluate a supplied policy; 2: mimic the ordered greedy rule."""
    fail_left, fail_right = mass[0]+mass[2], mass[0]+mass[1]
    if max(fail_left, fail_right) >= 1 or mode not in (0, 1, 2):
        raise ValueError('invalid controller inputs')
    future = np.zeros((3, period+1, period+1))
    choices = policy.copy()
    for position in range(len(rules)-1, -1, -1):
        values = future[position % 3]
        greedy = rules[position, 2]
        if greedy < 0:
            raise ValueError('unreachable request')
        action = choices[position, 0] if mode == 1 else greedy
        best = service(future, gaps, position, action, 0, 0, period, mass, fail_left, fail_right)
        if mode == 0:
            for lane in range(2):
                if rules[position,lane] >= 0:
                    candidate = service(future, gaps, position, lane, 0, 0, period, mass, fail_left, fail_right)
                    if candidate < best-1.e-10:
                        best, action = candidate, lane
        values[0,0], choices[position,0] = best, action
        for pending in range(2):
            failure = fail_left if pending == 0 else fail_right
            offered = rules[position, 1-pending]
            restart_value = period/(1-failure)+values[0,0]
            offers = np.full(period+1, np.inf)
            for remaining in range(period,0,-1):
                left = remaining if pending == 0 else 0
                right = remaining if pending == 1 else 0
                if offered < 0:
                    continue
                offers[remaining] = service(future, gaps, position, offered, left, right, period, mass, fail_left, fail_right)
                if mode == 0:
                    restart_value = min(restart_value, period-remaining+offers[remaining])
                elif mode == 1 and choices[position,remaining+pending*period] >= 0:
                    restart_value = period-remaining+offers[remaining]
                    break
                elif mode == 2:
                    restart_value = offers[remaining]
                    break
            idle = 1+(1-failure)*values[0,0]+failure*restart_value
            for remaining in range(1,period+1):
                left = remaining if pending == 0 else 0
                right = remaining if pending == 1 else 0
                state = remaining + pending*period
                use = offers[remaining]
                if offered >= 0 and not np.isfinite(use):
                    use = service(future, gaps, position, offered, left, right, period, mass, fail_left, fail_right)
                if mode == 1:
                    action = choices[position,state]
                    if action >= 0 and action != offered:
                        raise ValueError('unavailable action in supplied policy')
                elif mode == 2:
                    action = offered
                elif offered < 0 or idle < use-1.e-11:
                    action = -1
                else:
                    action = offered
                choices[position,state] = action
                values[left,right] = idle if action < 0 else use
                idle = 1+values[left,right]
        aligned = (mass[0]*period+mass[1]*values[0,period]+mass[2]*values[period,0]+mass[3]*values[0,0])/(1-mass[0])
        for left in range(1,period+1):
            values[left,left] = left+aligned
        for offset in range(1,period):
            denom = 1-fail_left*fail_right
            first_left = (fail_left*offset+fail_left*fail_right*(period-offset)+(1-fail_left)*values[0,offset]+fail_left*(1-fail_right)*values[period-offset,0])/denom
            first_right = (fail_right*offset+fail_left*fail_right*(period-offset)+(1-fail_right)*values[offset,0]+fail_right*(1-fail_left)*values[0,period-offset])/denom
            for smaller in range(1,period-offset+1):
                values[smaller,smaller+offset] = smaller+first_left
                values[smaller+offset,smaller] = smaller+first_right
    duration = gaps[0]+advance(future[0],period,period,gaps[0],period,mass,fail_left,fail_right)
    return duration, choices


def controller(gaps, rules, mass, period, mode=0, policy=None):
    actions = np.full((len(rules), 1+2*period), -1, np.int8) if policy is None else policy
    return solve(gaps, rules, mass, period, mode, actions)


@njit(cache=True)
def execute(gaps, actions, ready, first, second, period):
    sites = (first,second)
    restarts = np.zeros(2,np.int64)
    stamps = np.empty((len(actions),4),np.int64)
    position = finish = batches = waiting = 0
    while position < len(actions):
        release = finish+gaps[position]
        left, right = ready[restarts[0],first], ready[restarts[1],second]
        if min(left,right) < 0:
            raise ValueError('extend the attempt stream')
        decision = max(release,min(left,right))
        while True:
            idle = 0
            if max(left,right) > decision:
                pending = int(right > decision)
                remaining = period-(decision-restarts[pending])%period
                idle = remaining+pending*period
            action = actions[position,idle]
            if action >= 0:
                break
            if idle == 0:
                raise ValueError('invalid wait with two outputs')
            decision += 1
        amount = 1+int(action >= 2)
        for offset in range(amount):
            lane = (action+offset)%2
            stored = left if lane == 0 else right
            assert stored <= decision
            stamps[position+offset] = np.array([decision,sites[lane],stored,action])
            restarts[lane] = decision
        finish = decision+2
        waiting += decision-release
        batches += 1
        position += amount
    return finish+gaps[-1],waiting,batches,stamps


def audit(bits, pair, gaps, rules, actions, stamps, finish, period):
    due, stored = [period,period], [None,None]
    position = clock = 0
    while position < len(stamps):
        release = clock+gaps[position]
        while True:
            tick = min((when for when in due if when is not None),default=None)
            if tick is not None and tick <= release:
                for lane,site in enumerate(pair):
                    if due[lane] == tick:
                        if bits[tick-period,site]:
                            stored[lane],due[lane] = tick,None
                        else:
                            due[lane] += period
                continue
            if all(when is not None for when in stored):
                action = int(actions[position,0])
            elif any(when is not None for when in stored):
                pending = stored.index(None)
                action = int(actions[position,due[pending]-release+pending*period])
            else:
                action = -1
            if action >= 0:
                break
            assert tick is not None
            release = min(release+1,tick) if any(when is not None for when in stored) else tick
        amount = 1+int(action >= 2)
        assert (rules[position,2] == action and gaps[position+1] == 0) if amount == 2 else rules[position,action] == action
        for offset in range(amount):
            lane = (action+offset)%2
            assert list(stamps[position+offset]) == [release,pair[lane],stored[lane],action]
            assert stored[lane] is not None
            stored[lane],due[lane] = None,release+period
        clock = release+2
        position += amount
    assert clock+gaps[-1] == finish
