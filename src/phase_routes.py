"""Physical injection routes with oriented target boundaries and single-use output buffers."""

import numpy as np

from routing import GraphBuilder, route


class OrientedFabric:
    def __init__(self, width, height, fixed, positions, sources, exclusive_buffers=True):
        buffers = set(sources.values())
        occupied = set(positions.values())
        excluded = (fixed | occupied) - buffers
        self.tiles = tuple((column, row) for row in range(height) for column in range(width)
                           if (column, row) not in excluded)
        index = {tile: number for number, tile in enumerate(self.tiles)}
        self.sources = tuple(sorted(sources))
        self.targets = tuple(sorted(positions))
        self.terminals = np.arange(1 + 2 * len(index), 1 + 2 * len(index) + len(positions), dtype=np.int32)
        builder = GraphBuilder(1 + 2 * len(index) + len(positions))
        self.tile_arcs = np.asarray([builder.add(1 + 2 * number, 2 + 2 * number)
                                     for number in range(len(index))], dtype=np.int32)
        for (column, row), number in index.items():
            for neighbor in ((column-1, row), (column+1, row), (column, row-1), (column, row+1)):
                if neighbor in index and (not exclusive_buffers or neighbor not in buffers):
                    builder.add(2 + 2 * number, 1 + 2 * index[neighbor])
        for qubit, terminal in zip(self.targets, self.terminals):
            column, row = positions[qubit]
            for goal in ((column, row-1), (column, row+1)):
                if goal in index:
                    builder.add(2 + 2 * index[goal], int(terminal))
        self.source_arcs = np.asarray([builder.add(0, 1 + 2 * index[sources[factory]]) for factory in self.sources],
                                      dtype=np.int32)
        self.graph = builder.build()
        self.terminal_ids = dict(zip(self.terminals.tolist(), self.targets))

    def batch(self, ready, weights):
        state = np.fromiter((factory in ready for factory in self.sources), dtype=np.int64)
        priorities = np.asarray([weights.get(qubit, 0) for qubit in self.targets], dtype=np.int64)
        graph = self.graph
        selected, remaining = route(graph.first, graph.following, graph.head, graph.capacity, self.source_arcs,
                                    self.tile_arcs, self.terminals, state, priorities)
        active = np.flatnonzero(remaining[1::2])
        successor = {graph.links[number][0]: graph.links[number][1] for number in active
                     if graph.links[number][0] != 0}
        output = []
        for factory, arc in zip(self.sources, self.source_arcs):
            if not remaining[arc ^ 1]:
                continue
            vertex = int(graph.head[arc])
            path = []
            while vertex not in self.terminal_ids:
                if vertex % 2:
                    path.append(self.tiles[(vertex - 1) // 2])
                vertex = successor[vertex]
            output.append((factory, self.terminal_ids[vertex], path))
        assert len(output) == int(selected.sum())
        return output
