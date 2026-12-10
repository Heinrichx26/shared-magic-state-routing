import math

import numpy as np
from numba import njit

from routing import route


@njit(cache=True, nogil=True)
def online_capacity(first, following, head, capacity, source_arcs, tile_arcs, terminals,
                    availability, direction, learning_rate):
    log_probability = np.zeros(len(terminals))
    cumulative = np.zeros(len(terminals))
    weighted_sum = 0.
    for readiness in availability:
        probability = np.exp(log_probability - log_probability.max())
        probability /= probability.sum()
        selected, _ = route(first, following, head, capacity, source_arcs, tile_arcs, terminals,
                            readiness, probability / direction)
        normalized = selected / direction
        cumulative += normalized
        weighted_sum += np.sum(probability * normalized)
        log_probability -= learning_rate * normalized
        log_probability -= log_probability.max()
    return cumulative / len(availability), weighted_sum / len(availability)


def confidence_interval(means, weighted_mean, samples, direction, failure=.05):
    count = len(means)
    observed, observed_upper = np.asarray(means) * direction, float(weighted_mean)
    theta = np.geomspace(.002, 2., 64)
    log_lower = math.log(4 * count * len(theta) / failure) / samples
    log_upper = math.log(4 * len(theta) / failure) / samples
    lower_chernoff = np.max((theta * observed[:, None] - log_lower) / np.expm1(theta), axis=1)
    upper_chernoff = np.min((theta * observed_upper + log_upper) / (-np.expm1(-theta)))
    lower_hoeffding = observed - math.sqrt(math.log(4 * count / failure) / (2 * samples))
    upper_hoeffding = observed_upper + math.sqrt(math.log(4 / failure) / (2 * samples))
    lower = float(np.min(np.maximum.reduce([np.zeros(count), lower_chernoff, lower_hoeffding]) / direction))
    upper = min(1., upper_chernoff, upper_hoeffding)
    return float(lower), float(upper)


def estimate_capacity(fabric, availability, direction, failure=.05, upper_hint=1.):
    direction = np.asarray(direction, dtype=np.float64)
    if np.any(direction < 1) or len(availability) < 1 or len(direction) != len(fabric.terminals):
        raise ValueError('Directions must have components at least one and observations must be nonempty.')
    samples, programs = len(availability), len(direction)
    eta = min(1., math.sqrt(2 * math.log(max(2, programs)) / (samples * max(upper_hint, .001))))
    means, weighted_mean = online_capacity(*fabric.arguments(), availability, direction, eta)
    minimum = float(means.min())
    gap_bound = (eta / (-math.expm1(-eta)) - 1) * minimum + math.log(programs) / (samples * (-math.expm1(-eta)))
    assert -1e-12 <= weighted_mean - minimum <= gap_bound + 1e-12
    lower, upper = confidence_interval(means, weighted_mean, samples, direction, failure)
    return dict(lower=lower, upper=upper, per_program=means.tolist(), feasible_sample=minimum,
                weighted_sample=float(weighted_mean), optimization_gap=float(weighted_mean - minimum),
                regret_bound=gap_bound, samples=samples, learning_rate=eta, failure=failure)
