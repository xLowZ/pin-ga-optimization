if __name__ == "__main__":
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from algorithm.solution import Solution, limits
from utils import RASTRIGIN, ACKLEY, EASOM, MCCORMICK, TOURNAMENT, FPS, ONE, TWO, BOUNDS
import numpy as np


def initialization(pop_size: int, *, nDimensions: int, target_fnc: int) -> list[Solution]:
    if target_fnc not in range(len(BOUNDS)):
        raise ValueError("Unknown benchmark")
    if pop_size < 3:
        raise ValueError("Tournament selection requires at least 3 individuals")
    if nDimensions < 1 or (target_fnc == ACKLEY and nDimensions < 2):
        raise ValueError("Use at least one dimension, or at least two for Ackley")
    if target_fnc in (EASOM, MCCORMICK) and nDimensions != 2:
        raise ValueError("Easom and McCormick require exactly two dimensions")

    low, high = limits(target_fnc)
    population = []
    for genes in np.random.uniform(low, high, size=(pop_size, nDimensions)):
        individual = Solution(genes)
        individual.calc_fitness(target_fnc)
        population.append(individual)
    return population


def selection(population: list[Solution], pop_size: int, *, mode=TOURNAMENT) -> Solution:
    if len(population) != pop_size:
        raise ValueError("Population size mismatch")
    if mode == TOURNAMENT:
        indices = np.random.choice(pop_size, 3, replace=False)
        return min(population[i] for i in indices)
    if mode == FPS:
        # Shift costs for minimization, including zero and negative values.
        costs = np.array([item.get_fitness() for item in population])
        weights = costs.max() - costs
        if weights.max() == 0:
            return population[np.random.randint(pop_size)]
        return population[np.random.choice(pop_size, p=weights / weights.sum())]
    raise ValueError("Unknown selection mode")


def crossover(first_parent: Solution, second_parent: Solution, *, nPoints=ONE) -> tuple[Solution, Solution]:
    size = len(first_parent)
    if size != len(second_parent) or size < 1:
        raise ValueError("Parents must have the same positive dimension")
    a, b = first_parent.get_genes(), second_parent.get_genes()
    if nPoints == ONE:
        if size == 1:
            # A single coordinate has no cut point. Blend the two values.
            alpha = np.random.rand()
            return Solution(alpha*a + (1-alpha)*b), Solution(alpha*b + (1-alpha)*a)
        start, stop = np.random.randint(1, size), size
    elif nPoints == TWO and size >= 3:
        start, stop = sorted(np.random.choice(size - 1, 2, replace=False) + 1)
    else:
        raise ValueError("Two-point crossover requires at least three dimensions")
    a[start:stop], b[start:stop] = b[start:stop].copy(), a[start:stop].copy()
    return Solution(a), Solution(b)


def find_best(population: list[Solution]) -> Solution:
    return min(population)


def _next_generation(prev_gen, mutation_rate, pop_size, target_fnc, elite_count, strength):
    if len(prev_gen) != pop_size or pop_size < 3:
        raise ValueError("Expected a complete population of at least 3 individuals")
    if not 0 <= mutation_rate <= 1:
        raise ValueError("Mutation rate must be between 0 and 1")
    generation = sorted(prev_gen)[:elite_count]
    while len(generation) < pop_size:
        parents = [selection(prev_gen, pop_size) for _ in range(2)]
        for child in crossover(*parents):
            if np.random.rand() < mutation_rate:
                child.mutate(strength, target_fnc=target_fnc)
            else:
                child.calc_fitness(target_fnc)
            generation.append(child)
            if len(generation) == pop_size:
                break
    return generation


def create_new_gen(prev_gen, mutation_rate, pop_size, target_fnc):
    return _next_generation(prev_gen, mutation_rate, pop_size, target_fnc, 1, 0.2)


def VAR_create_new_gen(prev_gen, mutation_rate, pop_size, target_fnc, elite_fraction=0.05):
    if not 0 <= elite_fraction <= 1:
        raise ValueError("Elite fraction must be between 0 and 1")
    elite_count = max(1, int(elite_fraction * pop_size))
    return _next_generation(prev_gen, mutation_rate, pop_size, target_fnc, elite_count, 0.5)



# --- Test Functions ---

def tests() -> None:
    import time

    np.random.seed(10)

    population_size = 1_000

    start = time.time()
    new_gen = initialization(population_size, nDimensions=2, target_fnc=RASTRIGIN)
    end = time.time()

    print(sum(ind.get_genes() for ind in new_gen))
   
    print(f"Time: {end - start:.4f} seconds")


def test_selection():
    np.random.seed(10)

    population_size = 10

    pop = initialization(population_size, nDimensions=2, target_fnc=RASTRIGIN)

    # for ind in pop:
    #     ind.calc_fitness(RASTRIGIN)

    pai1 = selection(pop, population_size, mode=FPS)    
    pai2 = selection(pop, population_size)    

    print(pai1)
    print(pai2)

    pop.sort()

    # print([ind.get_genes() for ind in pop])

    print('\bMelhor solulção: \n')

    print(pop[0])


def test_find_best():
    np.random.seed(10)

    population_size = 10

    pop = initialization(population_size, nDimensions=2, target_fnc=RASTRIGIN)

    print(find_best(pop))


def test_cross():
    np.random.seed(10)

    population_size = 10

    pop = initialization(population_size, nDimensions=2, target_fnc=RASTRIGIN)

    pai1 = selection(pop, population_size, mode=FPS)    
    pai2 = selection(pop, population_size)

    filho1, filho2 = crossover(pai1, pai2)

    return filho1, filho2


def easomT():
    np.random.seed(10)

    population_size = 10

    pop = initialization(population_size, nDimensions=2, target_fnc=EASOM)

    pop.pop()

    best = Solution([np.pi, np.pi])
    best.calc_fitness(EASOM)

    print(best.get_fitness())

    pop.append(best)

    melhor = find_best(pop)

    pai1 = selection(pop, population_size)    
    pai2 = selection(pop, population_size)
    

if __name__ == "__main__":

    # tests()

    # test_selection()

    # test_find_best()

    # test_cross()

    easomT()
