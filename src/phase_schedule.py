"""Replace injection dispatch only. Reuse the pinned MiniFlash physical scheduler for all other events."""

from collections import defaultdict, deque
from copy import deepcopy

from phase_routes import OrientedFabric


def replay(program, policy):
    from miniflash import physical

    class Scheduler(physical._Scheduler):
        def inject(self, channel, events):
            if policy == 'author':
                return super().inject(channel, events)
            if not events:
                return
            queues = defaultdict(deque)
            for event, qubit, dagger in sorted(events):
                queues[qubit].append((event, dagger))
            sources = {site['id']: tuple(site['buffer']) for site in self.sites if site['enabled']}
            if not sources:
                raise physical.LayoutInfeasible('No enabled source')
            fabric = OrientedFabric(self.width, self.height, self.blocked, self.pos, sources)
            while queues:
                earliest = min(self.ready[factory] for factory in sources)
                if self.time < earliest:
                    self.wait += earliest - self.time
                    self.time = earliest
                available = {factory for factory in sources if self.ready[factory] <= self.time}
                weights = {qubit: len(items) if policy == 'rank_queue' else 1 for qubit, items in queues.items()}
                batch = fabric.batch(available, weights)
                if not batch:
                    future = [self.ready[factory] for factory in sources if self.ready[factory] > self.time]
                    if not future:
                        raise physical.LayoutInfeasible(f'No injection route at channel {channel}')
                    self.wait += min(future) - self.time
                    self.time = min(future)
                    continue
                self.max_parallel = max(self.max_parallel, len(batch))
                for factory, qubit, path in batch:
                    event, dagger = queues[qubit].popleft()
                    self.injections.append([event, qubit, channel, int(dagger), factory, self.intern(path), self.time,
                                            self.production_start[factory], self.ready[factory], self.bits[qubit]])
                    self.production_start[factory] = self.time
                    self.ready[factory] = self.time + self.period
                    if not queues[qubit]:
                        del queues[qubit]
                self.time += 2

    if policy not in ('author', 'rank', 'rank_queue'):
        raise ValueError(policy)
    target = deepcopy(program)
    layout = target.physical_layout
    groups = defaultdict(list)
    for event, qubit, channel, dagger, *_ in sorted(layout['injections']):
        groups[channel].append((event, qubit, bool(dagger)))
    target.physical_layout = Scheduler(layout, program.num_qubits, program.factory.interval_k if program.factory else 0).run(groups)
    errors = physical.check(target)
    if errors:
        raise ValueError(errors[:4])
    return target
