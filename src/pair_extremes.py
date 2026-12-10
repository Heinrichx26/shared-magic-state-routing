"""Exact capacity from two coupling endpoints for two two-output banks."""

from itertools import product

import numpy as np

from capacity import cut_boundary


def extremal_laws(left, right):
    left = [int(mass) for mass in left]
    right = [int(mass) for mass in right]
    if len(left) != 4 or len(right) != 4 or min(left + right) < 0 or not sum(left):
        raise ValueError('Each bank needs four nonnegative integer masses with positive total.')
    if sum(left) != sum(right) or left[0] != right[0] or left[3] != right[3]:
        raise ValueError('Both bank totals, empty-state masses and full-state masses must agree.')
    choices = [max(0, left[1]-right[2]), min(left[1], right[1])]
    states = np.array(list(product((0, 1), repeat=4)), dtype=np.int64)
    for coupled in dict.fromkeys(choices):
        matrix = np.zeros((4, 4), dtype=np.int64)
        matrix[0,0], matrix[3,3] = left[0], left[3]
        matrix[1,1], matrix[1,2] = coupled, left[1]-coupled
        matrix[2,1], matrix[2,2] = right[1]-coupled, left[2]-right[1]+coupled
        assert np.all(matrix >= 0) and matrix.sum(axis=1).tolist() == left and matrix.sum(axis=0).tolist() == right
        active = matrix.ravel() > 0
        yield states[active], matrix.ravel()[active], matrix


def pair_capacity(fabric, left, right, direction):
    if len(fabric.source_arcs) != 4:
        raise ValueError('Expected two consecutive groups of two output arcs.')
    certificates = []
    for states, masses, coupling in extremal_laws(left,right):
        cut = cut_boundary(fabric,states,masses,direction)
        certificates.append(dict(coupling=coupling.tolist(), rate=str(cut['scale']), cuts=cut['iterations'],
                                 support=len(masses),vertices=cut['vertices'],arcs=cut['arcs']))
    from fractions import Fraction
    return min(Fraction(row['rate']) for row in certificates), certificates
