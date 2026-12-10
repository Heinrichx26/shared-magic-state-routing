"""Project public ASCII surface-code layouts into a tile-routing graph."""

import argparse
from collections import deque
from fractions import Fraction
import json
from pathlib import Path

import numpy as np

from capacity import cut_boundary
from dependence import product_supply
from placement import add_factory, exact_single_placement
from routing import Fabric, GraphBuilder, route
from summarize import ROOT


LAYOUTS = ('core4by4layout.txt', 'minimal_layout.txt', 'pandora_layout_fh2.txt')
ROUTING = 'r'
FACTORY_CODES = set('0123456789')
PATCH_CODES = {'Q'}


def connected_regions(rows):
    height, width = len(rows), len(rows[0])
    remaining = {(column, row) for row in range(height) for column in range(width)
                 if rows[row][column] in FACTORY_CODES}
    regions = []
    while remaining:
        start = min(remaining, key=lambda tile: (tile[1], tile[0]))
        code = rows[start[1]][start[0]]
        component = {start}
        remaining.remove(start)
        frontier = deque([start])
        while frontier:
            column, row = frontier.popleft()
            for neighbor in ((column - 1, row), (column + 1, row), (column, row - 1), (column, row + 1)):
                if neighbor in remaining and rows[neighbor[1]][neighbor[0]] == code:
                    remaining.remove(neighbor)
                    component.add(neighbor)
                    frontier.append(neighbor)
        regions.append((code, tuple(sorted(component, key=lambda tile: (tile[1], tile[0])))))
    return regions


def parse_layout(path):
    rows = path.read_text(encoding='utf-8').splitlines()
    if not rows or not rows[0] or any(len(row) != len(rows[0]) for row in rows):
        raise ValueError(f'Layout must be a nonempty rectangle: {path.name}')
    allowed = set('rQTDAMXY0123456789')
    unknown = set(''.join(rows)) - allowed
    if unknown:
        raise ValueError(f'Unsupported layout cells in {path.name}: {sorted(unknown)}')
    tiles = {(column, row) for row, line in enumerate(rows) for column, value in enumerate(line)
             if value == ROUTING}
    programs = tuple((column, row) for row, line in enumerate(rows) for column, value in enumerate(line)
                     if value in PATCH_CODES)
    regions = connected_regions(rows)
    return rows, tiles, programs, regions


def adjacent_tiles(tiles, location):
    column, row = location
    return tuple(sorted((neighbor for neighbor in ((column - 1, row), (column + 1, row),
                                                   (column, row - 1), (column, row + 1))
                        if neighbor in tiles), key=lambda tile: (tile[1], tile[0])))


def projected_fabric(tiles, programs, regions):
    ordered_tiles = tuple(sorted(tiles, key=lambda tile: (tile[1], tile[0])))
    ordered_programs = tuple(programs)
    isolated = [program for program in ordered_programs if not adjacent_tiles(tiles, program)]
    if not regions or not ordered_programs:
        raise ValueError('The projection needs at least one factory region and one Q patch.')

    factory_nodes = tuple(range(1, 1 + len(regions)))
    tile_start = 1 + len(factory_nodes)
    tile_in = {tile: tile_start + 2 * index for index, tile in enumerate(ordered_tiles)}
    terminal_start = tile_start + 2 * len(ordered_tiles)
    terminals = np.arange(terminal_start, terminal_start + len(ordered_programs), dtype=np.int32)
    builder = GraphBuilder(terminal_start + len(terminals))
    tile_arcs = np.asarray([builder.add(tile_in[tile], tile_in[tile] + 1) for tile in ordered_tiles], dtype=np.int32)
    for tile, tail in tile_in.items():
        column, row = tile
        for neighbor in ((column - 1, row), (column + 1, row), (column, row - 1), (column, row + 1)):
            if neighbor in tile_in:
                builder.add(tail + 1, tile_in[neighbor])

    source_arcs = []
    for factory_node, (_, cells) in zip(factory_nodes, regions):
        source_arcs.append(builder.add(0, factory_node))
        reachable = {tile for cell in cells for tile in adjacent_tiles(tiles, cell)}
        if not reachable:
            raise ValueError('A distillation region has no adjacent routing ancilla.')
        for tile in sorted(reachable, key=lambda item: (item[1], item[0])):
            builder.add(factory_node, tile_in[tile])

    for program, terminal in zip(ordered_programs, terminals):
        for tile in adjacent_tiles(tiles, program):
            builder.add(tile_in[tile] + 1, int(terminal))

    fabric = Fabric(ordered_tiles, (), ordered_programs, tuple(0 for _ in ordered_programs), builder.build(),
                    np.asarray(source_arcs, dtype=np.int32), tile_arcs, terminals)
    return fabric, isolated


def evaluate(path, optimize=False, shortlist_size=None, validate_all=False):
    rows, tiles, programs, regions = parse_layout(path)
    fabric, isolated = projected_fabric(tiles, programs, regions)
    yields = [Fraction(1, 2)] * len(regions)
    states, masses = product_supply(yields)
    demand = [1] * len(programs)
    baseline = cut_boundary(fabric, states, masses, demand)['scale']
    all_ready_rank, _ = route(*fabric.arguments(), np.ones(len(regions), dtype=np.int64),
                              np.ones(len(programs), dtype=np.int64))
    record = dict(layout=path.name, grid=[len(rows[0]), len(rows)], routing_ancilla_tiles=len(tiles),
                  logical_patch_count=len(programs), projected_demand_ports=len(programs),
                  distillation_regions=len(regions),
                  region_labels=[label for label, _ in regions], isolated_logical_patches=[list(tile) for tile in isolated],
                  deterministic_all_ready_rank=int(all_ready_rank.sum()),
                  equal_independent_yields=[str(value) for value in yields], baseline_rate=str(baseline),
                  interpretation='ASCII-cell routing projection; one output attempt per distillation region per epoch.')
    if not optimize:
        return record

    output_sites = set(fabric.tiles) - set(fabric.factory_tiles)
    candidates = sorted(output_sites, key=lambda tile: (tile[1], tile[0]))
    if shortlist_size is not None:
        candidates = candidates[:shortlist_size]
    if not candidates:
        raise ValueError('No unused routing-ancilla output sites remain.')
    result = exact_single_placement(fabric, candidates, states, masses, demand)
    chosen = candidates.index(tuple(result['tile']))
    record.update(candidate_sites=len(candidates), search_scope='all candidate sites' if validate_all else 'smoke subset',
                  best_site=list(candidates[chosen]),
                  best_rate=str(result['scale']),
                  rate_gain=str(result['scale'] - baseline),
                  cut_refinements=len(result['attempts']))
    if validate_all:
        extended, extended_masses = product_supply([*yields, Fraction(1, 2)])
        values = []
        for site in candidates:
            augmented = add_factory(fabric, site)
            values.append(cut_boundary(augmented, extended, extended_masses, demand)['scale'])
        brute_best = max(values)
        if brute_best != result['scale']:
            raise AssertionError(f'Placement certificate {result["scale"]} differs from direct scan {brute_best}.')
        record['direct_scan_best_rate'] = str(brute_best)
        record['direct_site_bound_checks'] = len(values)
    return record


def run(scale):
    source = ROOT / 'data' / 'compiler_layouts'
    names = LAYOUTS if scale == 'full' else ('core4by4layout.txt',)
    records = []
    for name in names:
        path = source / name
        records.append(evaluate(path, optimize=name == 'core4by4layout.txt',
                                shortlist_size=None if scale == 'full' else 8,
                                validate_all=scale == 'full'))
    return dict(scale=scale, source='liblsqecc ASCII layout examples at the commit in provenance.json',
                source_grid_rules='At the pinned liblsqecc revision init_cache adds standard Q cells to core_patches and adjacent r cells to each digit region output queue. The projection uses one hypothetical demand port per Q, all adjacent r faces, one simultaneous output per digit region and one route per r tile. T/D cells carry orientation/allocation labels and contribute no static core port at this revision.',
                yield_assumption='Each distillation region has independent readiness probability 1/2 per epoch.',
                records=records)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('scale', choices=('smoke', 'full'))
    options = parser.parse_args()
    target = ROOT / 'results' / options.scale / 'compiler_layout_projection.json'
    target.parent.mkdir(exist_ok=True, parents=True)
    outcome = run(options.scale)
    target.write_text(json.dumps(outcome, indent=2) + '\n', encoding='utf-8')
    for result in outcome['records']:
        print(result['layout'], result['projected_demand_ports'], 'projected ports,', result['distillation_regions'],
              'factory regions, capacity', result['baseline_rate'], 'best', result.get('best_rate'))
