from dataclasses import dataclass

import numpy as np
from numba import njit


@dataclass
class ResidualGraph:
    size: int
    first: np.ndarray
    following: np.ndarray
    head: np.ndarray
    capacity: np.ndarray
    links: tuple


class GraphBuilder:
    def __init__(self, size):
        self.size = size
        self.links = []

    def add(self, tail, head, capacity=1):
        self.links.append((tail, head, capacity))
        return 2 * (len(self.links) - 1)

    def build(self):
        first = np.full(self.size, -1, dtype=np.int32)
        following = np.empty(2 * len(self.links), dtype=np.int32)
        head = np.empty_like(following)
        capacity = np.zeros(len(following), dtype=np.int64)
        for index, (tail, target, weight) in enumerate(self.links):
            forward = 2 * index
            backward = forward ^ 1
            head[forward], head[backward] = target, tail
            capacity[forward] = weight
            following[forward], following[backward] = first[tail], first[target]
            first[tail], first[target] = forward, backward
        return ResidualGraph(self.size, first, following, head, capacity, tuple(self.links))


@dataclass
class Fabric:
    tiles: tuple
    factory_tiles: tuple
    program_tiles: tuple
    banks: tuple
    graph: ResidualGraph
    source_arcs: np.ndarray
    tile_arcs: np.ndarray
    terminals: np.ndarray
    bridge_tiles: tuple = ()
    disabled_tiles: tuple = ()

    def arguments(self):
        return (
            self.graph.first, self.graph.following, self.graph.head,
            self.graph.capacity, self.source_arcs, self.tile_arcs, self.terminals,
        )


def grid_fabric(tiles, factories, programs, banks, bridge_tiles=(), disabled_tiles=()):
    tiles = tuple(sorted(tiles, key=lambda tile: (tile[1], tile[0])))
    index = {tile: number for number, tile in enumerate(tiles)}
    if len(index) != len(tiles) or any(tile not in index for tile in (*factories, *programs)):
        raise ValueError('Factory and program ports must attach to routing tiles.')
    if len(banks) != len(programs) or len(set(programs)) != len(programs):
        raise ValueError('Each program needs a distinct terminal tile and a bank label.')
    terminals = np.arange(1 + 2 * len(tiles), 1 + 2 * len(tiles) + len(programs), dtype=np.int32)
    builder = GraphBuilder(1 + 2 * len(tiles) + len(programs))
    tile_in = {tile: 1 + 2 * number for tile, number in index.items()}
    tile_arcs = np.array([builder.add(tile_in[tile], tile_in[tile] + 1) for tile in tiles], dtype=np.int32)
    for (column, row), tail in tile_in.items():
        for neighbor in ((column - 1, row), (column + 1, row), (column, row - 1), (column, row + 1)):
            if neighbor in tile_in:
                builder.add(tail + 1, tile_in[neighbor])
    for tile, terminal in zip(programs, terminals):
        builder.add(tile_in[tile] + 1, int(terminal))
    source_arcs = np.array([builder.add(0, tile_in[tile]) for tile in factories], dtype=np.int32)
    return Fabric(tiles, tuple(factories), tuple(programs), tuple(banks), builder.build(),
                  source_arcs, tile_arcs, terminals, tuple(bridge_tiles), tuple(disabled_tiles))


def bank_fabric(programs_per_bank=4, left_factories=6, right_factories=2, bridges=2,
                place_in_bridge=0, height=None):
    max_bank_supply = max(left_factories, right_factories - place_in_bridge)
    minimum_height = max(7, max_bank_supply + 1, bridges)
    height = minimum_height if height is None else height
    if height < minimum_height:
        raise ValueError('Specified height cannot accommodate all ports.')
    middle = programs_per_bank + 1
    right_edge = 2 * middle
    row_order = tuple(range(1, height, 2)) + tuple(range(0, height, 2))
    bridge_rows = row_order[:bridges]
    if not 0 <= place_in_bridge <= min(bridges, right_factories):
        raise ValueError('Bridge conversions require both an existing crossing and a factory.')
    converted = bridge_rows[bridges - place_in_bridge:]
    surviving = bridge_rows[:bridges - place_in_bridge]
    tiles = {(column, row) for row in range(height) for column in range(right_edge + 1)
             if column != middle or row in surviving}
    left = [(0, row) for row in range(left_factories)]
    right = [(right_edge, row) for row in range(right_factories - place_in_bridge)]
    right += [(middle + 1, row) for row in converted]
    programs = [(column, height - 1) for column in range(1, middle)]
    programs += [(column, height - 1) for column in range(middle + 1, right_edge)]
    return grid_fabric(tiles, left + right, programs, [0] * programs_per_bank + [1] * programs_per_bank,
                       [(middle, row) for row in surviving], [(middle, row) for row in converted])


@njit(cache=True, nogil=True)
def route_counted(first, following, head, capacity, source_arcs, tile_arcs, terminals,
                  ready, weights, augment=True, closed=None, priority=None, reuse=True):
    if len(ready) != len(source_arcs) or len(weights) != len(terminals):
        raise ValueError('A readiness indicator is required for each factory and a weight for each port.')
    remaining = capacity.copy()
    for factory, arc in enumerate(source_arcs):
        remaining[arc] = ready[factory]
    if closed is not None:
        for index, arc in enumerate(tile_arcs):
            if closed[index]:
                remaining[arc] = 0
    order = np.argsort(-weights if priority is None else -priority, kind='mergesort')
    selected = np.zeros(len(terminals), dtype=np.uint8)
    agenda = np.empty(len(first), dtype=np.int32)
    successor = np.empty(len(first), dtype=np.int32)
    stamp = np.zeros(len(first), dtype=np.int32)
    excluded = np.zeros(len(first), dtype=np.uint8)
    edge_scans = 0
    search = 0
    free = 0
    for item in ready:
        free += item
    for program in order:
        if free == 0:
            break
        if weights[program] <= 0:
            continue
        search += 1
        terminal = terminals[program]
        if excluded[terminal]:
            continue
        stamp[terminal] = search
        agenda[0] = terminal
        read, write = 0, 1
        while read < write and stamp[0] != search:
            target = agenda[read]
            read += 1
            arc = first[target]
            while arc != -1:
                edge_scans += 1
                forward = arc ^ 1
                predecessor = head[arc]
                if (remaining[forward] > 0 and stamp[predecessor] != search and not excluded[predecessor]
                        and (augment or forward % 2 == 0)):
                    successor[predecessor] = forward
                    stamp[predecessor] = search
                    agenda[write] = predecessor
                    write += 1
                    if predecessor == 0:
                        break
                arc = following[arc]
        if stamp[0] == search:
            position = 0
            while position != terminal:
                arc = successor[position]
                remaining[arc] -= 1
                remaining[arc ^ 1] += 1
                position = head[arc]
            selected[program] = 1
            free -= 1
        elif reuse:
            for index in range(write):
                excluded[agenda[index]] = 1
    return selected, remaining, edge_scans


@njit(cache=True, nogil=True)
def route(first, following, head, capacity, source_arcs, tile_arcs, terminals,
          ready, weights, augment=True, closed=None, priority=None):
    selected, remaining, _ = route_counted(first, following, head, capacity, source_arcs, tile_arcs,
                                           terminals, ready, weights, augment, closed, priority, True)
    return selected, remaining


def paths_from_flow(fabric, residual):
    outgoing = [[] for _ in range(fabric.graph.size)]
    for link, (tail, target, _) in enumerate(fabric.graph.links):
        if residual[2 * link + 1]:
            outgoing[tail].append((2 * link, target))
    terminal_index = {terminal: program for program, terminal in enumerate(fabric.terminals)}
    factory_index = {arc: index for index, arc in enumerate(fabric.source_arcs)}
    paths = {}
    for arc, vertex in outgoing[0]:
        positions = []
        visited = set()
        while vertex not in terminal_index:
            if vertex in visited or len(outgoing[vertex]) != 1:
                raise ValueError('Source flow does not specify a simple unit route.')
            visited.add(vertex)
            if vertex % 2 == 1:
                positions.append(fabric.tiles[(vertex - 1) // 2])
            _, vertex = outgoing[vertex][0]
        paths[terminal_index[vertex]] = (factory_index[arc], tuple(positions))
    return paths


@njit(cache=True, nogil=True)
def cut_levels(first, following, head, remaining, sink, level, agenda):
    level.fill(-1)
    level[0] = 0
    agenda[0] = 0
    read, write = 0, 1
    while read < write:
        tail = agenda[read]
        read += 1
        arc = first[tail]
        while arc != -1:
            target = head[arc]
            if level[target] < 0 and remaining[arc] > 0:
                level[target] = level[tail] + 1
                agenda[write] = target
                write += 1
            arc = following[arc]
    return level[sink] >= 0


@njit(cache=True, nogil=True)
def cut_push(sink, following, head, remaining, level, current, path):
    depth = 0
    vertex = 0
    while True:
        if vertex == sink:
            amount = np.int64(1 << 62)
            for index in range(depth):
                amount = min(amount, remaining[path[index]])
            for index in range(depth):
                arc = path[index]
                remaining[arc] -= amount
                remaining[arc ^ 1] += amount
            return amount
        arc = current[vertex]
        while arc != -1 and (remaining[arc] == 0 or level[head[arc]] != level[vertex] + 1):
            arc = following[arc]
        current[vertex] = arc
        if arc == -1:
            if depth == 0:
                return 0
            depth -= 1
            back = path[depth]
            vertex = head[back ^ 1]
            current[vertex] = following[back]
        else:
            path[depth] = arc
            depth += 1
            vertex = head[arc]


@njit(cache=True, nogil=True)
def minimum_cut(first, following, head, capacity, sink):
    remaining = capacity.copy()
    level = np.empty(len(first), dtype=np.int32)
    agenda = np.empty_like(level)
    path = np.empty_like(level)
    value = np.int64(0)
    while cut_levels(first, following, head, remaining, sink, level, agenda):
        current = first.copy()
        while True:
            amount = cut_push(sink, following, head, remaining, level, current, path)
            if amount == 0:
                break
            value += amount
    return value, level >= 0
