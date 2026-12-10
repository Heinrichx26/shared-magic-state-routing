"""Time independent measurement shots sharing one injection interface per port."""

import argparse
import json

import numpy as np
from numba import njit

from batch_completion import complete, deadline_bound
from gradient_task import run as single_patch_run
from routing import route
from telemetry_study import ROOT, costs_for, instance


def verify_two_patch_interfaces(fabric, patterns, reference):
    import networkx as nx

    boundary = max(row for _, row in fabric.tiles)
    assert all(row == boundary for _, row in fabric.program_tiles)
    trunks, data_sites = [], []
    for (column, row), length, side in zip(fabric.program_tiles, (1, 3, 1, 2, 3, 1), (-1, -1, 1, -1, 1, 1), strict=True):
        trunks.append([(column, row + step) for step in range(1, length + 1)])
        data_sites.extend(((column + side, row + length), (column, row + length + 1)))
    access = [tile for trunk in trunks for tile in trunk]
    assert len(set(access)) == len(access) and set(access).isdisjoint(fabric.tiles)
    assert len(set(data_sites)) == 2 * len(trunks) and set(data_sites).isdisjoint(set(access) | set(fabric.tiles))
    graph = nx.DiGraph()
    for tile in [*fabric.tiles, *access, *data_sites]:
        graph.add_edge((tile, 0), (tile, 1), capacity=1)
    for tile in fabric.tiles:
        for delta in ((0, 1), (0, -1), (1, 0), (-1, 0)):
            neighbor = (tile[0] + delta[0], tile[1] + delta[1])
            if neighbor in fabric.tiles:
                graph.add_edge((tile, 1), (neighbor, 0), capacity=1)
    for port, trunk in enumerate(trunks):
        for start, end in zip([fabric.program_tiles[port], *trunk[:-1]], trunk, strict=True):
            graph.add_edge((start, 1), (end, 0), capacity=1)
        endpoint = trunk[-1]
        for site in data_sites[2 * port:2 * port + 2]:
            assert sum(abs(a - b) for a, b in zip(endpoint, site)) == 1
            graph.add_edge((endpoint, 1), (site, 0), capacity=1)
            graph.add_edge((site, 1), ('port', port), capacity=1)
    checks = 0
    for pattern_index in (0, 5, 21, 42, 53, 63):
        for site, ready in zip(fabric.factory_tiles, patterns[pattern_index], strict=True):
            graph.add_edge('source', (site, 0), capacity=int(ready))
        for group in range(1, len(reference)):
            for port in range(len(trunks)):
                graph.add_edge(('port', port), 'sink', capacity=(group >> port) & 1)
            assert nx.maximum_flow_value(graph, 'source', 'sink') == reference[group, pattern_index]
            checks += 1
    return dict(access_tiles=access, data_sites=data_sites, maxflow_checks=checks)


@njit(cache=True)
def schedule(rank, stream, shots, gaps, patches, readout, period, injection, reset, audit_length):
    ports = len(shots)
    goals = 3 * shots
    progress = np.zeros(ports, np.int64)
    release = np.zeros((ports, patches), np.int64)
    for port in range(ports):
        release[port, :] = reset + gaps[port, 0]
    ends = np.zeros_like(release)
    weights = np.zeros(ports)
    order = np.arange(ports)
    masks = np.zeros(audit_length, np.int64)
    priority = np.zeros((audit_length, ports), np.int64)
    demand = shots / shots.min()
    slopes = (4 / np.sqrt(3 * shots.min())) / demand
    intercept = np.log(-np.expm1(-slopes))
    for epoch, pattern in enumerate(stream):
        now = (epoch + 1) * period
        for port in range(ports):
            weights[port] = intercept[port] - slopes[port] * progress[port]
            index = port
            while index and weights[order[index - 1]] < weights[port]:
                order[index] = order[index - 1]
                index -= 1
            order[index] = port
        prefix = 0
        for index, port in enumerate(order):
            patch = progress[port] % patches
            if progress[port] == goals[port] or release[port, patch] > now:
                continue
            enlarged = prefix | (1 << port)
            if epoch < audit_length:
                priority[epoch, port] = ports - index
            if rank[enlarged, pattern] > rank[prefix, pattern]:
                if epoch < audit_length:
                    masks[epoch] |= 1 << port
                stage = (progress[port] // patches) % 3
                progress[port] += 1
                release[port, patch] = now + injection + gaps[port, stage + 1]
                if stage == 2:
                    ends[port, patch] = release[port, patch] + readout
                    release[port, patch] = ends[port, patch] + reset + gaps[port, 0]
            prefix = enlarged
        if np.all(progress == goals):
            return ends.max(), epoch + 1, ends.sum(), masks, priority
    raise ValueError('Insufficient supply stream for the requested shot counts')


def run(scale):
    full = scale == 'full'
    base = ROOT / 'results/assessment'
    if full:
        assert json.loads((base / 'smoke/interleaved_shots.json').read_bytes())['complete']
    reference = json.loads((base / 'full/gradient_task.json').read_bytes())
    supply = json.loads((base / 'full/decision_queues.json').read_bytes())
    plan = json.loads((ROOT / 'data/gradient_design.json').read_bytes())
    fabric, split, demand = instance('two1')
    cost, patterns = costs_for(fabric, split)
    interface = verify_two_patch_interfaces(fabric, patterns, cost.reshape(len(cost), -1))
    index = {tuple(bits): number for number, bits in enumerate(patterns)}
    ranks, enabled = [], []
    for name in ('certified', 'product_tie'):
        chosen = np.isin(np.arange(6), supply['sites'][name])
        enabled.append(chosen)
        ranks.append(np.ascontiguousarray(cost.reshape(len(cost), -1)[:, [index[tuple(bits * chosen)] for bits in patterns]]))
    gaps = np.array([row['local_cliffords'] for row in reference['circuits']], dtype=np.int64) * plan['clifford']
    period, injection, reset = (plan[key] for key in ('attempt', 'injection', 'reset'))
    demand = np.array(demand, dtype=np.int64)
    records, flow_checks, invariance_checks = [], 0, 0
    replications = 64 if full else 3
    for size in ([256, 8192] if full else [32]):
        shots = size * demand
        for mixture in (0., .5, 1.):
            separate, limiting = [np.asarray(supply['coupling_weights'][name]) for name in ('independent', 'bottleneck')]
            probabilities = (1 - mixture) * separate / separate.sum() + mixture * limiting / limiting.sum()
            cells = {(readout, patches): [] for readout in (1, 11, 33) for patches in (1, 2, 4)}
            for replication in range(replications):
                generator = np.random.default_rng([192667211, int(full), size, int(2 * mixture), replication])
                stream = np.searchsorted(probabilities.cumsum(), generator.random(40 * size + 1200), side='right')
                for design, rank in enumerate(ranks):
                    cold_reference = None
                    for (readout, patches), rows in cells.items():
                        assert np.all(shots % patches == 0)
                        checks = 32 if replication == 0 and size == (256 if full else 32) else 0
                        elapsed, epochs, exposure, masks, priority = schedule(rank, stream, shots, gaps, patches, readout, period, injection, reset, checks)
                        rows.append([int(elapsed), int(epochs), int(exposure)])
                        for step in range(checks):
                            selection, _ = route(*fabric.arguments(), patterns[stream[step]] * enabled[design], priority[step])
                            assert sum(int(hit) << port for port, hit in enumerate(selection)) == masks[step]
                            flow_checks += 1
                        if patches == 1 and replication == 0:
                            previous = single_patch_run(rank, stream, shots, gaps, readout, reset, period, injection, 0)[0]
                            assert elapsed == previous
                        cooldown = max(injection + int(gaps[:, 1:-1].max()),
                                       injection + int((gaps[:, -1] + gaps[:, 0]).max()) + readout + reset)
                        if patches * period >= cooldown:
                            if cold_reference is None:
                                cold_reference = epochs
                            assert epochs == cold_reference
                            if replication == 0:
                                batch, _ = complete(rank, stream, demand, 3 * size, 4 / np.sqrt(3 * size), retire=True)
                                assert batch == epochs
                            assert epochs * period <= elapsed <= epochs * period + injection + gaps[:, -1].max() + readout
                            invariance_checks += 1
            for (readout, patches), rows in cells.items():
                measured = np.array(rows).reshape(replications, 2, 3)
                durations = measured[:, :, 0]
                draw = np.random.default_rng([508171, size, int(2 * mixture)]).integers(replications, size=(10000, replications))
                pooled = durations[draw].sum(axis=1)
                records.append(dict(shots_per_weight=size, mixture=mixture, readout=readout, patches_per_port=patches,
                                    runs=measured.tolist(), reduction_pct=100 * (1 - durations[:, 0].mean() / durations[:, 1].mean()),
                                    interval=np.quantile(100 * (1 - pooled[:, 0] / pooled[:, 1]), [.025, .975]).tolist()))
        print(scale, size, 'completed', flush=True)
    multiple = 3 * 8192
    horizon = 5 * multiple
    tail = int(injection + gaps[:, -1].max() + 11)
    opportunities = horizon + tail // period
    cutoff = 9 * multiple / opportunities
    result = dict(complete=True, labels=['A', 'B'], run_columns=['last_readout_step', 'last_injection_epoch', 'data_patch_steps'],
                  replications=replications, flow_checks=flow_checks, saturation_checks=invariance_checks,
                  two_patch_interface=interface, records=records,
                  deadline=dict(steps=horizon * period + tail, a_failure=deadline_bound(horizon, 5/24, demand, multiple, 4/np.sqrt(multiple)),
                                b_success=float(np.exp(-2 * opportunities * (cutoff - 7/4)**2 / 9))))
    (base / scale / 'interleaved_shots.json').write_text(json.dumps(result, separators=(',', ':')) + '\n', encoding='utf-8')
    for row in records[-9:]:
        print(row['readout'], row['patches_per_port'], round(row['reduction_pct'], 3), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('scale', choices=('smoke', 'full'))
    run(parser.parse_args().scale)
