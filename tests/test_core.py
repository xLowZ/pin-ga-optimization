import io
import sys
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import main as ga
from benchmark.functions import TARGET_FUNCTIONS
from utils import ACKLEY, EASOM, FPS, MCCORMICK, RASTRIGIN, SPHERE, TWO


class CoreTests(unittest.TestCase):
    def setUp(self):
        state = np.random.get_state()
        self.addCleanup(np.random.set_state, state)
        np.random.seed(42)

    def test_generations(self):
        for target, dim in [(SPHERE, 1), (RASTRIGIN, 4), (ACKLEY, 3),
                            (EASOM, 2), (MCCORMICK, 2)]:
            for size in (10, 41):
                for step in (ga.create_new_gen, ga.VAR_create_new_gen):
                    with self.subTest(target=target, size=size, step=step.__name__):
                        pop = ga.initialization(size, nDimensions=dim, target_fnc=target)
                        for _ in range(5):
                            old = min(pop).get_fitness()
                            pop = step(pop, 1, size, target)
                            self.assertEqual(len(pop), size)
                            self.assertLessEqual(min(pop).get_fitness(), old)
                            for item in pop:
                                self.assertEqual(len(item), dim)
                                expected = TARGET_FUNCTIONS[target](item.get_genes(), fast=False)
                                self.assertAlmostEqual(item.get_fitness(), expected)

    def test_clipping_and_reevaluation(self):
        item = ga.Solution([0, 0])
        item.calc_fitness(MCCORMICK)
        with patch("numpy.random.normal", return_value=np.array([-20, 20])):
            item.mutate()
        np.testing.assert_equal(item.get_genes(), [-1.5, 4])
        self.assertEqual(item.get_fitness(), TARGET_FUNCTIONS[MCCORMICK](item.get_genes()))

    def test_coordinate_order(self):
        a, b = ga.Solution([1, 2]), ga.Solution([3, 4])
        c, d = ga.crossover(a, b)
        np.testing.assert_equal(c.get_genes(), [1, 4])
        np.testing.assert_equal(d.get_genes(), [3, 2])
        np.testing.assert_equal(a.get_genes(), [1, 2])
        c, d = ga.crossover(ga.Solution([1, 2, 3]), ga.Solution([4, 5, 6]), nPoints=TWO)
        np.testing.assert_equal(c.get_genes(), [1, 5, 3])

    def test_best_includes_last_offspring(self):
        def step(pop, rate, size, target):
            best = ga.Solution([0, 0])
            best.calc_fitness(target)
            return pop[:-1] + [best]

        with patch.object(ga, "create_new_gen", side_effect=step), redirect_stdout(io.StringIO()):
            result, history = ga.genetic_algorithm(nIterations=1, pop_size=5, mutation_rate=0,
                                                   target_function=SPHERE, dimensions=2)
        self.assertEqual(result.get_fitness(), 0)
        self.assertEqual(history, [0])

    def test_variable_rate(self):
        with patch.object(ga, "VAR_create_new_gen", wraps=ga.VAR_create_new_gen) as step, \
                redirect_stdout(io.StringIO()):
            result, history = ga.VARgenetic_algorithm(nIterations=3, pop_size=7, mutation_rate=1,
                                                      final_mutation_rate=0, target_function=SPHERE,
                                                      dimensions=1)
        self.assertEqual([call.args[1] for call in step.call_args_list], [1, 0.5, 0])
        self.assertEqual(history, sorted(history, reverse=True))
        self.assertEqual(result.get_fitness(), history[-1])

    def test_invalid_inputs(self):
        for target, dim, size in [(ACKLEY, 1, 5), (MCCORMICK, 3, 5), (EASOM, 1, 5),
                                  (SPHERE, 0, 5), (SPHERE, 2, 2)]:
            with self.assertRaises(ValueError):
                ga.initialization(size, nDimensions=dim, target_fnc=target)
        for generations, rate, tests in [(0, 1, 1), (1, -1, 1), (1, 1.1, 1), (1, 0, 0)]:
            with self.assertRaises(ValueError):
                ga.run_ga(SPHERE, 5, generations, 2, rate, tests)

    def test_negative_and_zero_fitness(self):
        pop = [ga.Solution([100, 100]) for _ in range(3)]
        for item in pop:
            item.calc_fitness(EASOM)
        self.assertIn(ga.selection(pop, 3, mode=FPS), pop)
        pop[0] = ga.Solution([np.pi, np.pi])
        pop[0].calc_fitness(EASOM)
        self.assertIs(ga.selection(pop, 3, mode=FPS), pop[0])
        self.assertEqual(ga.classify_fitness(pop, EASOM), [1, 0, 0, 2])
