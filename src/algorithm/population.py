"""Array-based genetic operators for interactive experiments."""
import numpy as np

from algorithm.solution import limits
from benchmark.functions import TARGET_FUNCTIONS


def tournaments(rng, size, count):
    """Sample ordered triples without replacement within each tournament."""
    a = rng.integers(size, size=count)
    b = rng.integers(size - 1, size=count)
    b += b >= a
    c = rng.integers(size - 2, size=count)
    c += c >= np.minimum(a, b)
    c += c >= np.maximum(a, b)
    return np.column_stack((a, b, c))


class Population:
    """One independent trial. Each row is an individual."""

    def __init__(self, target, size, dimensions, variable, seed=None):
        self.rng = np.random.default_rng(seed)
        self.bounds = limits(target)
        self.evaluate = TARGET_FUNCTIONS[target]
        self.elites = max(1, int(.05 * size)) if variable else 1
        self.strength = .5 if variable else .2
        self.genes = self.rng.uniform(*self.bounds, size=(size, dimensions))
        self.fitness = self.evaluate(self.genes.T, fast=True)

    def advance(self, rate):
        size, dim = self.genes.shape
        n = size - self.elites
        pairs = (n + 1) // 2
        rng = self.rng
        candidates = tournaments(rng, size, 2 * pairs)
        winners = self.fitness[candidates].argmin(axis=1)
        parents = self.genes[candidates[np.arange(2 * pairs), winners]]
        left, right = parents[::2], parents[1::2]
        if dim == 1:
            alpha = rng.random((pairs, 1))
            left[:], right[:] = (alpha*left + (1-alpha)*right,
                                 alpha*right + (1-alpha)*left)
        elif dim == 2:
            left[:, 1], right[:, 1] = right[:, 1].copy(), left[:, 1].copy()
        else:
            cut = rng.integers(1, dim, size=(pairs, 1))
            swap = np.arange(dim) >= cut
            left[swap], right[swap] = right[swap], left[swap]

        children = parents[:n]
        mutate = rng.random(n) < rate
        if mutate.any():
            changes = rng.normal(0, self.strength, (int(mutate.sum()), dim))
            children[mutate] = np.clip(children[mutate] + changes, *self.bounds)

        if self.elites == 1:
            keep = [self.fitness.argmin()]
        else:
            keep = np.argsort(self.fitness, kind="stable")[:self.elites]
        self.genes[:self.elites] = self.genes[keep]
        self.fitness[:self.elites] = self.fitness[keep]
        self.genes[self.elites:] = children
        self.fitness[self.elites:] = self.evaluate(children.T, fast=True)
        return float(self.fitness.min())

    def points(self):
        """Interleaved x, y and true fitness for each individual."""
        coords = np.zeros((len(self.genes), 3), dtype="<f8")
        dim = min(2, self.genes.shape[1])
        coords[:, :dim] = self.genes[:, :dim]
        coords[:, 2] = self.fitness
        return coords.ravel()
