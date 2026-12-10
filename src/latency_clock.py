"""One stored output per factory; failed and consumed outputs restart immediately."""

from itertools import combinations

import numpy as np
from numba import njit


PAIRS = list(combinations(range(4), 2))
MATCHINGS = (((0, 1), (2, 3)), ((0, 2), (1, 3)), ((0, 3), (1, 2)))
PERIOD = 11


def successors(bits):
    """Return the next successful absolute epoch for each source."""
    epochs, width = bits.shape
    ticks = np.arange(epochs)[:, None]
    result = np.full((epochs + 1, width), epochs, dtype=np.int32)
    result[:-1] = np.minimum.accumulate(np.where(bits, ticks, epochs)[::-1], axis=0)[::-1]
    return np.ascontiguousarray(result)


@njit(cache=True)
def dispatch(gaps, rules, clock, first, second, period=PERIOD):
    stamps = np.zeros((len(rules), 4), np.int64)
    sites = (first, second)
    now, index, waits, batches = 0, 0, 0, 0
    eligible = np.zeros(2, dtype=np.int64)
    while index < len(rules):
        release = now + gaps[index]
        available = np.empty(2, dtype=np.int64)
        for lane in range(2):
            epoch = int(clock[eligible[lane], sites[lane]])
            if epoch >= len(clock)-1:
                raise ValueError('extend the potential-outcome stream')
            available[lane] = period * (epoch + 1)
        now = max(release, min(available))
        mask = int(available[0] <= now) + 2 * int(available[1] <= now)
        action = int(rules[index, mask - 1])
        if action < 0:
            now = max(available)
            action = int(rules[index, 2])
        if action < 0:
            raise ValueError('no accessible factory')
        amount = 1 + int(action >= 2)
        if amount == 2 and (index + 1 >= len(rules) or gaps[index + 1] != 0):
            raise ValueError('invalid parallel batch')
        for offset in range(amount):
            lane = (action + offset) % 2
            stamps[index + offset] = np.array((now, sites[lane], available[lane], action))
            eligible[lane] = (now + period - 1) // period
        waits += now - release
        now += 2
        batches += 1
        index += amount
    return now + gaps[-1], waits, batches, stamps


def empty_check(bits, pair, stamps, gaps, rules, expected, period=PERIOD):
    """Independent inventory replay, reading the actual start bit of every attempt."""
    due = dict.fromkeys(pair, period)
    stored = dict.fromkeys(pair, None)
    position = finish = 0
    while position < len(rules):
        earliest = finish + int(gaps[position])
        while True:
            boundary = min((value for value in due.values() if value is not None), default=None)
            if boundary is not None and boundary <= earliest:
                for site in pair:
                    if due[site] == boundary:
                        assert stored[site] is None and boundary >= period
                        if bits[boundary-period,site]:
                            stored[site],due[site] = boundary,None
                        else:
                            due[site] = boundary + period
                continue
            mask = int(stored[pair[0]] is not None) + 2*int(stored[pair[1]] is not None)
            action = int(rules[position,mask-1]) if mask else -1
            if action >= 0:
                break
            assert boundary is not None
            earliest = boundary
        amount = 1 + int(action >= 2)
        for offset in range(amount):
            start, site, ready, code = stamps[position+offset]
            assert start == earliest and site == pair[(action+offset)%2] and code == action
            assert stored[site] == ready and ready <= start and due[site] is None
            stored[site], due[site] = None, int(start) + period
        position += amount
        finish = earliest + 2
    assert finish + gaps[-1] == expected


def _start(sites, time, trials, joint, rng, attempts, period):
    sites = tuple(sorted(set(sites)))
    if not sites:
        return
    if len(sites) == 2:
        outcome = int(rng.choice(4, p=joint))
        for lane, site in enumerate(sites):
            success = bool(outcome & (1 << lane))
            trials[site] = (time + period, success)
            attempts.append((site, time, time + period, success))
        return
    site = sites[0]
    probability = float(joint[1] + joint[3]) if site == 0 else float(joint[2] + joint[3])
    success = bool(rng.random() < probability)
    trials[site] = (time + period, success)
    attempts.append((site, time, time + period, success))


def _finish(time, trials, tokens, token_ready):
    failed = []
    for site, trial in enumerate(trials):
        if trial is not None and trial[0] == time:
            trials[site] = None
            if trial[1]:
                tokens[site] = True
                token_ready[site] = time
            else:
                failed.append(site)
    return failed


def renewal_dispatch(gaps, rules, joint, seed, period=PERIOD):
    """Run a complete circuit with completion-triggered factory attempts.

    A source holds one accepted output. A failed attempt restarts when it
    finishes, and a consumed output restarts at the consumption time. Attempts
    that start together use one four-outcome joint draw; lone attempts use the
    corresponding marginal draw.
    """
    gaps = np.asarray(gaps, dtype=np.int64)
    rules = np.asarray(rules, dtype=np.int8).reshape(-1, 3)
    joint = np.asarray(joint, dtype=float)
    if joint.shape != (4,) or np.any(joint < 0) or not np.isclose(joint.sum(), 1):
        raise ValueError('joint probabilities must form a distribution')
    if not (joint[1]+joint[3] > 0 and joint[2]+joint[3] > 0):
        raise ValueError('both factory marginals must be positive')
    rng = np.random.default_rng(seed)
    trials = [None, None]
    tokens = [False, False]
    token_ready = [None, None]
    attempts = []
    _start((0, 1), 0, trials, joint, rng, attempts, period)
    index = now = batches = 0
    stamps = []
    while index < len(rules):
        release = now + int(gaps[index])
        time = release
        while True:
            next_finish = min((trial[0] for trial in trials if trial is not None), default=None)
            if next_finish is not None and next_finish < time:
                failed = _finish(next_finish, trials, tokens, token_ready)
                _start(failed, next_finish, trials, joint, rng, attempts, period)
                continue
            failed = _finish(time, trials, tokens, token_ready)
            mask = int(tokens[0]) + 2*int(tokens[1])
            action = int(rules[index, mask-1]) if mask else -1
            if action >= 0:
                amount = 1 + int(action >= 2)
                if amount == 2 and (index+1 >= len(rules) or int(gaps[index+1]) != 0):
                    raise ValueError('parallel action spans a nonzero gap')
                used = []
                for offset in range(amount):
                    site = (action + offset) % 2
                    if not tokens[site]:
                        raise AssertionError('empty source consumed')
                    stamps.append((time, site, token_ready[site], action))
                    tokens[site] = False
                    token_ready[site] = None
                    used.append(site)
                _start(sorted(set(failed + used)), time, trials, joint, rng, attempts, period)
                index += amount
                batches += 1
                now = time + 2
                break
            _start(failed, time, trials, joint, rng, attempts, period)
            next_finish = min((trial[0] for trial in trials if trial is not None), default=None)
            if next_finish is None or next_finish <= time:
                raise ValueError('supply law cannot reach the pending injection')
            time = next_finish
    finish = now + int(gaps[-1])
    waits = finish - int(gaps.sum()) - 2*batches
    return finish, waits, batches, np.asarray(stamps, dtype=np.int64), attempts


def renewal_check(gaps, rules, joint, seed, result, period=PERIOD):
    """Check conservation and token chronology of one renewal replay."""
    finish, waits, batches, stamps, attempts = result
    assert finish == int(np.sum(gaps)) + 2*batches + waits
    assert len(stamps) == len(rules)
    for site in (0, 1):
        site_attempts = [row for row in attempts if row[0] == site]
        site_consumptions = [row for row in stamps if row[1] == site]
        for index, attempt in enumerate(site_attempts):
            _, start, ready, success = attempt
            assert ready-start == period
            if index+1 >= len(site_attempts):
                continue
            next_start = site_attempts[index+1][1]
            if success:
                matching = [row[0] for row in site_consumptions if row[2] == ready and row[0] >= ready]
                assert matching and next_start == matching[0]
            else:
                assert next_start == ready
    for start, site, ready, _ in stamps:
        assert ready <= start
    return True


def unit_checks():
    from renewal_replay import ready_times, replay
    pair = (0,1)
    bits = np.ones((600,2), dtype=bool)
    def check(gaps, rules, expected, starts):
        gaps = np.array(gaps,np.int64); rules = np.array(rules,np.int8).reshape(-1,3)
        end, wait, batches, trace = replay(gaps,rules,ready_times(bits,PERIOD),*pair)
        assert list(trace[:,0]) == starts and end == expected and end == gaps.sum()+2*batches+wait
        empty_check(bits,pair,trace,gaps,rules,end)
    check([37],[],37,[])
    check([13,0,0,0],[[0,-1,0]]*3,37,[13,24,35])
    check([33,0,0],[[0,1,2],[0,1,0]],35,[33,33])
    bits[0,0] = False; bits[11,0] = False
    check([0,0,4],[[0,-1,0]]*2,50,[33,44])
    rng = np.random.default_rng(834203)
    for _ in range(80):
        flags = rng.random((800,4)) < .48
        rules = np.array([[0,1,0],[0,-1,0],[-1,1,1],[0,1,2],[0,1,0]],np.int8)
        gaps = np.array([*rng.integers(0,32,4),0,5],np.int64)
        for sites in PAIRS:
            end,wait,batches,stamps=replay(gaps,rules,ready_times(flags,PERIOD),*sites)
            empty_check(flags,sites,stamps,gaps,rules,end)
            assert end == sum(gaps)+wait+2*batches
