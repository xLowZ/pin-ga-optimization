import sys
import unittest
import numpy as np
from pathlib import Path
from threading import Event

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from unittest.mock import patch
from UI.interface import validate, run, TARGETS
from benchmark.functions import TARGET_FUNCTIONS


class DashboardTests(unittest.TestCase):
    def setUp(self):
        self.data = dict(functions=["Rastrigin", "McCormick"], tests=2, dimensions=2,
                         population=10, generations=8, mutation=10, final=None)

    def test_stream(self):
        for final in (None, 2):
            self.data["final"] = final
            events = []
            validate(self.data)
            run(self.data, events.append, Event())
            for name in self.data["functions"]:
                for index in range(2):
                    trial = [e for e in events if e["name"] == name and e["trial"] == index]
                    self.assertFalse(trial[0]["done"])
                    self.assertTrue(trial[-1]["done"])
                    history = [v for e in trial for v in e["values"]]
                    self.assertEqual(len(history), 8)
                    self.assertEqual(history, sorted(history, reverse=True))
                    self.assertEqual(len(trial[-1]["genes"]), 2)

    def test_stop(self):
        stop = Event()
        with self.assertRaises(InterruptedError):
            run(self.data, lambda event: stop.set(), stop)

    def test_population_matches_fitness(self):
        for rate in (None, 2):
            data = dict(self.data, functions=list(TARGETS), tests=1, final=rate)
            events = []
            run(data, events.append, Event())
            for name, target in TARGETS.items():
                trial = [e for e in events if e["name"] == name]
                history = [v for e in trial for v in e["values"]]
                frames = [frame for e in trial for frame in e["frames"]]
                self.assertEqual([f["generation"] for f in frames], list(range(9)))
                for generation, frame in enumerate(frames):
                    points = np.array(frame["points"]).reshape(data["population"], 3)
                    for point in points:
                        self.assertAlmostEqual(point[2], TARGET_FUNCTIONS[target](point[:2]))
                    if generation:
                        self.assertEqual(min(points[:, 2]), history[generation-1])

    def test_sampling_keeps_initial_and_final(self):
        data = dict(self.data, tests=1, generations=5, functions=["Sphere"], dimensions=1)
        events = []
        with patch("UI.interface.history_stride", return_value=2):
            run(data, events.append, Event())
        frames = [f for e in events for f in e["frames"] if f["retain"]]
        self.assertEqual([f["generation"] for f in frames], [0, 2, 4, 5])
        self.assertTrue(all(y == 0 for f in frames for y in f["points"][1::3]))
        self.assertEqual(sum(len(e["values"]) for e in events), 5)

    def test_validate(self):
        for change in (dict(functions=[]), dict(functions=["Unknown"]), dict(tests=0),
                       dict(dimensions=4), dict(mutation=101), dict(final=-1)):
            with self.assertRaises(ValueError):
                validate({**self.data, **change})
