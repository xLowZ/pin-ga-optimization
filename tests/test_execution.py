import base64
import json
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from algorithm.population import Population, tournaments
from benchmark.functions import TARGET_FUNCTIONS
from UI.interface import Job, worker_count
from utils import ACKLEY, RASTRIGIN, SPHERE, EASOM, MCCORMICK


class ExecutionTests(unittest.TestCase):
    def setUp(self):
        self.settings = dict(functions=["Rastrigin"], population=11, dimensions=2,
                             mutation=10, final=None, generations=5, tests=2,
                             paused=True, workers=2)

    def test_distinct_candidates(self):
        for size in (3, 4, 50):
            samples = tournaments(np.random.default_rng(23), size, 5000)
            self.assertTrue((np.diff(np.sort(samples), axis=1) > 0).all())
            self.assertTrue(((samples >= 0) & (samples < size)).all())

    def test_vectorized_results(self):
        for target, dim in [(SPHERE, 1), (RASTRIGIN, 2), (ACKLEY, 12),
                            (EASOM, 2), (MCCORMICK, 2)]:
            for variable in (False, True):
                for size in (3, 10, 41):
                    pop = Population(target, size, dim, variable, seed=42)
                    for rate in (0, .1, 1):
                        best = pop.fitness.min()
                        self.assertLessEqual(pop.advance(rate), best)
                        self.assertEqual(pop.genes.shape, (size, dim))
                        expected = [TARGET_FUNCTIONS[target](x) for x in pop.genes]
                        np.testing.assert_allclose(pop.fitness, expected, atol=1e-12)
                        low, high = pop.bounds
                        self.assertTrue(((pop.genes >= low) & (pop.genes <= high)).all())

    def test_capacity(self):
        with patch("UI.interface.available_workers", return_value=3):
            small = dict(self.settings, workers=0, tests=7)
            self.assertEqual(worker_count(small), 1)
            self.assertEqual(worker_count(dict(small, population=5000, dimensions=20)), 3)
            self.assertEqual(worker_count(dict(small, workers=8)), 3)
            self.assertEqual(worker_count(self.settings), 2)

    def receive(self, job):
        return json.loads(job.events.get(timeout=3))

    @patch("UI.interface.available_workers", return_value=2)
    def test_pause_step_resume(self, _):
        job = Job(self.settings)
        job.start()
        for generation in range(4):
            if generation:
                job.controls.commands.put("step")
            for index in range(2):
                event = self.receive(job)
                self.assertEqual(event["trial"], index)
                self.assertEqual(len(event["values"]), int(generation > 0))
                frame = event["frames"][-1]
                self.assertEqual(frame["generation"], generation)
                points = np.frombuffer(base64.b64decode(frame["points"]), "<f8").reshape(11, 3)
                self.assertEqual(event["fitness"], points[:, 2].min())
            self.assertEqual(self.receive(job), {"state": "paused"})
            self.assertTrue(job.events.empty())
        job.controls.commands.put("resume")
        self.assertEqual(self.receive(job), {"state": "running"})
        for _ in range(2):
            last = self.receive(job)
            self.assertEqual(last["frames"][-1]["generation"], 5)
            self.assertTrue(last["done"])
        self.assertEqual(self.receive(job)["status"], "Concluído")
        job.join(timeout=2)
        self.assertFalse(job.is_alive())

    def test_step_across_trials_and_stop(self):
        job = Job(dict(self.settings, workers=1, generations=2))
        job.start()
        for trial, generation in [(0, 0), (0, 1), (0, 2), (1, 1)]:
            event = self.receive(job)
            if trial == 1:
                self.assertEqual(event["frames"][0]["generation"], 0)
                event = self.receive(job)
            self.assertEqual(event["trial"], trial)
            self.assertEqual(event["frames"][-1]["generation"], generation)
            self.assertEqual(self.receive(job)["state"], "paused")
            job.controls.commands.put("stop" if trial else "step")
        self.assertEqual(self.receive(job)["status"], "Interrompido")
        job.join(timeout=2)
        self.assertFalse(job.is_alive())
