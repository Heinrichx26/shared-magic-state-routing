"""Paired, release-once circuit replay with an independently drained reference."""

import numpy as np
from numba import njit

from allocation import weight


POLICIES = ('gate', 'aggregate', 'priority', 'deadline')
BUFFERED = 4
LOOKAHEAD = 5
FIFO = 6
FIRST = 7
EXACT = 8


@njit(cache=True)
def lost_pair_in_use(candidate, blocked, pending_ports, finished, ended, forced, masks, offsets, children, remaining, marks):
    if blocked & pending_ports:
        return True
    if not blocked:
        return False
    for operation in range(ended+len(forced)+1):
        if operation < ended:
            node = finished[operation]
        elif operation == ended:
            node = candidate
        else:
            node = forced[operation-ended-1]
        for position in range(offsets[node],offsets[node+1]):
            child = children[position]
            if masks[child]<0 and (-masks[child]) & blocked:
                marks[child] += 1
    unsafe = False
    for operation in range(ended+len(forced)+1):
        if operation < ended:
            node = finished[operation]
        elif operation == ended:
            node = candidate
        else:
            node = forced[operation-ended-1]
        for position in range(offsets[node],offsets[node+1]):
            child = children[position]
            if marks[child]:
                unsafe |= marks[child]==remaining[child]
                marks[child] = 0
    return unsafe


@njit(cache=True)
def replay(masks, degrees, offsets, children, width, capacity, installed,
           supply, links, survival, intact, policy, lifetime=1, gate_order=None):
    size = len(masks)
    remaining = degrees.copy()
    active = np.empty(width, np.int32)
    finished = np.empty(width, np.int32)
    ranked = np.empty(width, np.int32)
    release = np.full(size, -1, np.int32)
    departure = np.full(size, -1, np.int32)
    dedicated = np.full(size, -1, np.int32)
    queue = np.empty(size, np.int32)
    ages = np.zeros(survival.shape[1], np.int32)
    shadow_pairs = 0
    buffered = policy >= BUFFERED
    guarded = policy in (3,BUFFERED,LOOKAHEAD,EXACT)
    marks = np.zeros(size,np.int32)
    must = np.empty(width,np.int32)
    picked = np.full(len(ages),-1,np.int32)
    if buffered:
        assert lifetime == 1
    count = pending = tick = actual = reference = legacy = credit = 0
    complete = elapsed = sent_total = base_total = credited = 0
    for index in range(size):
        if remaining[index] == 0:
            active[count] = index
            count += 1
    while complete < size or pending:
        if tick >= len(supply):
            raise ValueError('Insufficient input stream including reference drain')
        fresh = supply[tick]
        old = survival[tick, actual-1] if actual else 0
        other = survival[tick, reference-1] if reference else 0
        shadow = survival[tick, legacy-1] if legacy else 0
        ready = links[tick]
        stored = 0
        for port in range(len(ages)):
            if ages[port] and (intact[tick] >> port) & 1:
                stored |= 1 << port
        ready |= stored
        requests = 0
        for position in range(count):
            index = active[position]
            if release[index] < 0:
                release[index] = tick
                if masks[index] < 0:
                    queue[pending] = index
                    pending += 1
            if masks[index] < 0:
                requests |= -masks[index]
        queued_ports = 0
        surviving_pairs = shadow_pairs & intact[tick]
        available = links[tick] | surviving_pairs
        claimed = 0
        remaining_ref = due = grants = 0
        for position in range(pending):
            index = queue[position]
            bit = -masks[index]
            if available & bit and grants < fresh+other:
                available ^= bit
                claimed |= bit
                grants += 1
                assert dedicated[index] < 0
                dedicated[index] = tick
                if departure[index] < 0:
                    due |= bit
                else:
                    credited += 1
            else:
                queued_ports |= bit
                queue[remaining_ref] = index
                remaining_ref += 1
        pending = remaining_ref
        base_total += grants
        reference = min(capacity, fresh, fresh+other-grants)
        offered = min(fresh+shadow, weight(links[tick] & requests))
        legacy = min(capacity, fresh, fresh+shadow-offered)
        reserve = 0
        required = 0
        limit = fresh+old
        locked = 0
        forced = 0
        spent = 0
        at_risk = 0
        if buffered:
            shadow_pairs = installed & links[tick] & (surviving_pairs | ~claimed)
            if policy == LOOKAHEAD:
                possible = queued_ports
                for position in range(count):
                    source = active[position]
                    for offset in range(offsets[source],offsets[source+1]):
                        child = children[offset]
                        if masks[child]<0:
                            possible |= -masks[child]
                shadow_pairs &= possible
            if guarded:
                locked = shadow_pairs & ~stored
                assert not due & locked
            if policy==EXACT:
                at_risk = locked
                locked &= queued_ports
                for position in range(count):
                    node = active[position]
                    if masks[node]==0 or dedicated[node]==tick:
                        must[forced] = node
                        forced += 1
        if guarded:
            reserve = due
            limit -= reference
            assert due & ~requests == 0 and due & ~ready == 0 and limit >= weight(due)
            if policy==EXACT:
                limit = weight(due)
        elif policy==FIRST:
            picked.fill(-1)
            for position in range(count):
                node = active[position]
                if masks[node]>=0 or not ready & (-masks[node]):
                    continue
                port = 0
                while 1<<port != -masks[node]:
                    port += 1
                previous = picked[port]
                if previous<0 or (release[node],node)<(release[previous],previous):
                    picked[port] = node
            while weight(reserve)<limit:
                choice = -1
                for node in picked:
                    if node>=0 and not reserve & (-masks[node]):
                        if choice<0 or (release[node],node)<(release[choice],choice):
                            choice = node
                if choice<0:
                    break
                reserve |= -masks[choice]
            limit = weight(reserve)
        elif policy == 2 or policy == FIFO:
            required = min(limit, weight(ready & requests))
        elif policy == 1:
            required = max(0, offered-credit)
        margin = weight(ready & requests)-required
        free = ready
        ended = left = 0
        if gate_order is not None:
            for position in range(count):
                index = active[position]
                point = position
                while point and gate_order[ranked[point-1]] > gate_order[index]:
                    ranked[point] = ranked[point-1]
                    point -= 1
                ranked[point] = index
        for position in range(count):
            index = active[position] if gate_order is None else ranked[position]
            need = masks[index]
            fits = need > 0 and free & need == need and not need & (reserve | locked) and weight(need & requests) <= margin
            if fits and policy==EXACT:
                fits = not lost_pair_in_use(index,(spent | need) & at_risk,queued_ports,finished,ended,
                                             must[:forced],masks,offsets,children,remaining,marks)
            if need == 0 and policy==EXACT:
                continue
            if need == 0 or fits:
                spent |= need
                margin -= weight(need & requests)
                free ^= need
                finished[ended] = index
                ended += 1
            else:
                active[left] = index
                left += 1
        if policy==EXACT:
            shadow_pairs &= ~(spent & at_risk)
            for position in range(forced):
                if masks[must[position]]==0:
                    finished[ended] = must[position]
                    ended += 1
        sent = reserve
        free ^= reserve
        eligible = requests & free & ~locked
        while eligible and weight(sent) < limit:
            bit = eligible & -eligible
            sent |= bit
            eligible ^= bit
            free ^= bit
        delivery = weight(sent)
        assert required <= delivery <= limit
        sent_total += delivery
        credit += delivery-offered
        actual = min(capacity, fresh, fresh+old-delivery)
        if guarded:
            assert actual >= reference
        if policy == 1:
            assert credit >= 0
        count = 0
        for position in range(left):
            index = active[position]
            bit = -masks[index]
            if bit > 0 and bit & sent and (not guarded or not bit & due or dedicated[index] == tick):
                if (guarded and not bit & due) or policy in (FIFO,FIRST):
                    for candidate in range(left):
                        alternate = active[candidate]
                        if masks[alternate] == -bit and (release[alternate], alternate) < (release[index], index):
                            index = alternate
                sent ^= bit
                finished[ended] = index
                ended += 1
        assert sent == 0
        for position in range(ended):
            index = finished[position]
            assert departure[index] == -1 and release[index] >= 0
            departure[index] = tick
        for position in range(left):
            index = active[position]
            if departure[index] < 0:
                point = count
                if gate_order is not None:
                    while point and active[point-1] > index:
                        active[point] = active[point-1]
                        point -= 1
                active[point] = index
                count += 1
        for port in range(len(ages)):
            bit = 1 << port
            if not installed & bit:
                continue
            if links[tick] & bit and (free | stored) & bit:
                ages[port] = lifetime
            elif free & stored & bit:
                ages[port] -= 1
            else:
                ages[port] = 0
            if buffered and guarded and shadow_pairs & bit:
                assert ages[port] == 1
        for position in range(ended):
            index = finished[position]
            for offset in range(offsets[index], offsets[index+1]):
                child = children[offset]
                remaining[child] -= 1
                if remaining[child] == 0:
                    point = count
                    assert count < width
                    while point and active[point-1] > child:
                        active[point] = active[point-1]
                        point -= 1
                    active[point] = child
                    count += 1
        complete += ended
        tick += 1
        if complete == size and elapsed == 0:
            elapsed = tick
    assert sent_total == base_total == np.sum(masks < 0)
    assert np.all(departure >= release) and np.all(release >= 0)
    assert np.all(dedicated[masks < 0] >= release[masks < 0])
    if guarded:
        assert np.all(departure[masks < 0] <= dedicated[masks < 0])
    return elapsed, release, departure, dedicated, credited


def measure(graph, capacity, installed, inputs, policy, lifetime=1):
    elapsed, released, completed, reference, early = replay(*graph, capacity, installed, *inputs,
                                                           POLICIES.index(policy), lifetime)
    indices = np.flatnonzero(graph[0] < 0)
    ports = np.array([int(-graph[0][index]).bit_length()-1 for index in indices])
    waits = completed[indices]-released[indices]+1
    targets = reference[indices]-released[indices]+1
    late = waits > targets
    assert early == np.sum(waits < targets)
    chain = int(completed.argmax())
    work = blocking = 0
    parents = np.full(len(released), -1, dtype=int)
    for node, start in enumerate(graph[2][:-1]):
        for child in graph[3][start:graph[2][node+1]]:
            assert completed[node] < released[child]
            if completed[node]+1 == released[child]:
                parents[child] = node
    while chain >= 0:
        work += 1
        blocking += int(completed[chain]-released[chain])
        chain = parents[chain]
    assert work+blocking == elapsed
    return dict(slots=int(elapsed), depth=work, blocking=blocking, requests=len(indices),
                late=int(late.sum()), early=int(early), over8=int((waits>8).sum()),
                wait=np.bincount(waits).tolist(), target=np.bincount(targets).tolist(),
                lag=np.bincount(np.maximum(0, waits-targets)).tolist(),
                modules=[[int(port), int((ports==port).sum()), int(late[ports==port].sum()),
                          int(waits[ports==port].sum())] for port in np.unique(ports)])
