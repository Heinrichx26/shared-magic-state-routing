"""Compile all physical route choices once, and independently validate timed plans."""

import copy
import gzip
import hashlib
import json
import sys
from collections import defaultdict
from functools import lru_cache
from pathlib import Path

import numpy as np

from latency_clock import PAIRS, PERIOD
from phase_routes import OrientedFabric


ROOT = Path(__file__).resolve().parents[1]


def write_gz(path, obj):
    raw = json.dumps(obj, separators=(',', ':'), sort_keys=True).encode()
    path.write_bytes(gzip.compress(raw, compresslevel=6, mtime=0))


def load_gz(path):
    return json.loads(gzip.decompress(path.read_bytes()))


def source_program(name, checkout, output, cache):
    sys.path[:0] = [str(checkout), str(checkout/'.external')]
    import main as mini
    source = ROOT/'data/physical_inputs/ftcb-adder-10q-normalized.qasm' if name == 'arithmetic/ftcb-adder-10q' else checkout/'benchmarks'/(name+'.qasm')
    if name.startswith('search/'):
        from grover_inputs import verify
        from miniflash import parse
        source=ROOT/'data/search_inputs'/(name.split('/')[1]+'.qasm')
        width=int(source.stem.removeprefix('grover'));theta=np.arcsin(2**(-width/2))
        verify(parse(source),width,np.sin((2*int(np.pi/(4*theta))+1)*theta)**2)
    if name.startswith('spin/'):
        from spin_inputs import verify
        from miniflash import parse
        source=ROOT/'data/spin_inputs'/(name.split('/')[1]+'.qasm')
        width,depth=map(int,source.stem.split('_')[1:]); verify(parse(source),width,depth)
    program = mini.compile(source, cache_dir=cache, factories=4, factory_mode='in_place', factory='15-to-1', use_sat=False)
    write_gz(output,program.to_dict())
    return program, hashlib.sha256(source.read_bytes()).hexdigest()


def load_program(file):
    from miniflash import Program
    payload = load_gz(file)
    layout = payload['physical_layout']
    layout['parking'] = [{int(key):value for key,value in row.items()} for row in layout['parking']]
    return Program.from_dict(payload)


def event_groups(layout):
    groups = defaultdict(list)
    for event, qubit, channel, dagger, *_ in sorted(layout['injections']):
        groups[channel].append((event, qubit, dagger))
    return groups


def catalogue(program):
    from miniflash import physical
    layout = copy.deepcopy(program.physical_layout)
    groups = event_groups(layout)
    events, idle, positions = [], [], {}
    class Geometry(physical._Scheduler):
        def inject(self, channel, items):
            if items:
                positions[channel] = dict(self.pos)
            for event, qubit, dagger in items:
                idle.append(self.time)
                events.append((event, qubit, channel, dagger))
    model = Geometry(layout, program.num_qubits, PERIOD)
    model.run(groups)
    gaps = np.diff(np.array([0,*idle,model.time],dtype=np.int64)).tolist()
    assert sum(gaps)==model.time
    sources = {site['id']:tuple(site['buffer']) for site in model.sites}
    route_ids, paths = {}, []
    def intern(path):
        line = tuple(physical._turn_points(path))
        if line not in route_ids:
            route_ids[line] = len(paths)
            paths.append(line)
        return route_ids[line]
    @lru_cache(maxsize=8)
    def fabric(channel):
        return OrientedFabric(model.width,model.height,model.blocked,positions[channel],sources)
    @lru_cache(maxsize=100000)
    def route(channel, available, requested):
        batch = fabric(channel).batch(available,dict.fromkeys(requested,1))
        return {qubit:(site,intern(path)) for site,qubit,path in batch}
    rules, routes = [], []
    for pair in PAIRS:
        pair_rules, pair_routes = [], []
        for index, (_, qubit, channel, _) in enumerate(events):
            single = [route(channel,(site,),(qubit,)).get(qubit,(-1,-1))[1] for site in pair]
            codes = [lane if single[lane]>=0 else -1 for lane in range(2)]
            both = 0 if single[0]>=0 else 1 if single[1]>=0 else -1
            doubles = [-1,-1]
            if index+1 < len(events) and events[index+1][2]==channel and events[index+1][1]!=qubit:
                second = events[index+1][1]
                batch = route(channel,pair,(qubit,second))
                if len(batch)==2:
                    both = 2 + pair.index(batch[qubit][0])
                    doubles = [batch[qubit][1],batch[second][1]]
            if both<0:
                raise ValueError(f'unreachable event {index} with pair {pair}')
            pair_rules.append([*codes,both]); pair_routes.append([*single,*doubles])
        rules.append(pair_rules); routes.append(pair_routes)
    return dict(events=events,gaps=gaps,rules=rules,routes=routes,paths=paths,area=model.width*model.height,
                t_count=len(events),algorithm_steps=sum(gaps),reserved=len(sources))


def physical_audit(program, spec, pair_index, stamps, end, waits):
    from miniflash import physical
    pair = PAIRS[pair_index]
    target = copy.copy(program)
    layout = copy.copy(program.physical_layout)
    groups = event_groups(layout)
    layout['sites'] = [dict(site,enabled=site['id'] in pair) for site in layout['sites']]
    selected = spec['routes'][pair_index]
    class Audit(physical._Scheduler):
        cursor = 0
        def inject(self, channel, items):
            seen_before = self.time
            offset = 0
            while offset < len(items):
                start, _, _, code = stamps[self.cursor]
                start, code = int(start), int(code)
                size = 1 + int(code>=2)
                assert self.time<=start
                self.wait += start-self.time
                self.max_parallel = max(self.max_parallel,size)
                for order in range(size):
                    index = self.cursor+order
                    event, qubit, dagger = items[offset+order]
                    assert list(spec['events'][index])==[event,qubit,channel,dagger]
                    observed, site, actual_ready, _ = map(int,stamps[index])
                    assert observed == start and self.ready[site] <= actual_ready <= start
                    rid = selected[self.cursor][(2+order) if size==2 else code]
                    assert rid>=0
                    full_path = physical._expand_route(spec['paths'][rid])
                    self.injections.append([event,qubit,channel,int(dagger),site,self.intern(full_path),start,
                                            self.production_start[site],self.ready[site],self.bits[qubit]])
                    self.production_start[site], self.ready[site] = start,start+PERIOD
                self.time=start+2
                self.cursor+=size; offset+=size
            assert self.time>=seen_before
    scheduler = Audit(layout,program.num_qubits,PERIOD)
    target.physical_layout = scheduler.run(groups)
    assert scheduler.time==end and scheduler.wait==waits and scheduler.cursor==spec['t_count']
    errors = physical.check(target)
    if errors:
        raise ValueError(errors[:5])
