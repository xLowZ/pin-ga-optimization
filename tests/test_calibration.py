import json
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from benchmark import cpu
from UI.interface import worker_count


class CalibrationTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.path = Path(temp.name) / "cpu.json"
        self.machine = dict(model="Example", logical=8, limit=4, version=1,
                            python="3.14", numpy="2.6")
        self.profile = dict(machine=self.machine, measured="2026-12-31T19:00:00+00:00",
                            times=[[1, 1.25, 1.45, 1.5] for _ in cpu.CASES])

    def test_cache_matches_machine_and_runtime(self):
        cpu.save_profile(self.path, self.profile)
        self.assertEqual(cpu.load_profile(self.path, self.machine), self.profile)
        for key in self.machine:
            with self.subTest(key=key):
                changed = {**self.machine, key:"different"}
                self.assertIsNone(cpu.load_profile(self.path, changed))
        with patch.object(cpu, "identity", return_value=self.machine):
            calibration = cpu.Calibration(self.path)
            calibration.start()
            self.assertFalse(calibration.attempted)

    def test_invalid_cache_is_ignored(self):
        self.assertIsNone(cpu.load_profile(self.path, self.machine))
        self.path.write_text("{", encoding="utf-8")
        self.assertIsNone(cpu.load_profile(self.path, self.machine))
        for invalid in ([], None, [1, 2], [0]*4, [-1]*4, [float("nan")]*4, [True]*4):
            profile = dict(self.profile, times=[invalid for _ in cpu.CASES])
            self.path.write_text(json.dumps(profile), encoding="utf-8")
            self.assertIsNone(cpu.load_profile(self.path, self.machine))

    def test_cancel_preserves_previous_result(self):
        cpu.save_profile(self.path, self.profile)
        with patch.object(cpu, "identity", return_value=self.machine):
            calibration = cpu.Calibration(self.path)
        with patch.object(cpu, "measure", side_effect=InterruptedError):
            calibration.active = True
            calibration._run()
        self.assertFalse(calibration.active)
        self.assertEqual(calibration.profile, self.profile)
        self.assertEqual(cpu.load_profile(self.path, self.machine), self.profile)

    def test_unsaved_result_stays_available(self):
        calibration = cpu.Calibration(self.path)
        with patch.object(cpu, "measure", return_value=self.profile), \
                patch.object(cpu, "save_profile", side_effect=PermissionError):
            calibration._run()
        self.assertEqual(calibration.profile, self.profile)
        self.assertTrue(calibration.message)

    def test_group_cost_and_near_ties(self):
        self.assertEqual(cpu.recommend([1, 1.92], 2, 2), 1)
        self.assertEqual(cpu.recommend([1, 1.2, 1.6], 4, 3), 2)
        self.assertEqual(cpu.recommend([1, 1.2, 1.6], 3, 3), 3)
        self.assertEqual(cpu.recommend([1, 1.2, 1.6], 3, 1), 1)
        self.assertEqual(cpu.recommend([1, 1.2, 1.6], 1, 3), 1)

    @patch("UI.interface.available_workers", return_value=4)
    def test_selection_uses_matching_case_and_manual_override(self, _):
        for index, (size, dim, _) in enumerate(cpu.CASES):
            self.assertEqual(cpu.closest_case(size, dim), index)
        data = dict(tests=4, population=100, dimensions=2)
        self.assertEqual(worker_count(data, self.profile), 4)
        self.assertEqual(worker_count(dict(data, workers=2), self.profile), 2)
        self.profile["times"][0] = [1, 3, 4, 5]
        self.assertEqual(worker_count(data, self.profile), 1)
        self.assertEqual(worker_count(dict(data, population=1500, dimensions=80), self.profile), 4)

    def test_real_measurement_and_progress(self):
        seen = []
        stop = threading.Event()
        with patch.object(cpu, "CASES", ((12, 2, 3),)):
            profile = cpu.measure(dict(limit=2), stop, lambda *args: seen.append(args))
            self.assertEqual(len(seen), 2 * cpu.ROUNDS)
            self.assertEqual(len(profile["times"][0]), 2)
            self.assertTrue(all(x > 0 for x in profile["times"][0]))
            stop.set()
            with self.assertRaises(InterruptedError):
                cpu.measure(dict(limit=1), stop, lambda *args: None)
