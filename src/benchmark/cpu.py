"""Local calibration for independent genetic trials. Times are per batch generation."""
import json
import math
import os
import platform
import random
import statistics
import subprocess
import sys
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from algorithm.population import Population
from utils import RASTRIGIN

PROFILE_PATH = Path(__file__).resolve().parents[2] / ".proteus" / "cpu.json"
# Population, dimensions, timed generations. Each round uses the same trial
# seeds at every width. A warm-up step is excluded from the timed interval.
CASES = ((100, 2, 18), (3000, 2, 8), (1000, 8, 10), (500, 60, 6), (1500, 80, 3))
ROUNDS = 3
VERSION = 1


def cpu_count():
    return getattr(os, "process_cpu_count", os.cpu_count)() or 1


def available_workers():
    return max(1, min(8, cpu_count() - 1))


def cpu_name():
    try:
        if sys.platform == "win32":
            import winreg
            key = r"HARDWARE\DESCRIPTION\System\CentralProcessor\0"
            with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, key) as handle:
                return winreg.QueryValueEx(handle, "ProcessorNameString")[0].strip()
        if sys.platform.startswith("linux"):
            for line in Path("/proc/cpuinfo").read_text().splitlines():
                if line.startswith("model name"):
                    return line.split(":", 1)[1].strip()
        if sys.platform == "darwin":
            return subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"],
                                           text=True, timeout=2).strip()
    except (OSError, ValueError, subprocess.SubprocessError):
        pass
    return platform.processor() or platform.machine()


def identity():
    return dict(version=VERSION, model=cpu_name(), logical=cpu_count(), limit=available_workers(),
                system=platform.system(), architecture=platform.machine(),
                python=platform.python_version(), numpy=np.__version__)


def load_profile(path, machine):
    try:
        profile = json.loads(path.read_text(encoding="utf-8"))
        if (profile["machine"] != machine or not isinstance(profile["times"], list)
                or len(profile["times"]) != len(CASES)):
            return None
        datetime.fromisoformat(profile["measured"])
        for row in profile["times"]:
            if not isinstance(row, list) or len(row) != machine["limit"]:
                return None
            if any(type(x) not in (int, float) or not 1e-8 <= x < 1e9 for x in row):
                return None
        return profile
    except (OSError, ValueError, TypeError, KeyError, OverflowError):
        return None


def save_profile(path, profile):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = tempfile.NamedTemporaryFile(dir=path.parent, delete=False)
    temp_path = Path(tmp.name)
    try:
        with tmp:
            tmp.write(json.dumps(profile, indent=2, allow_nan=False).encode())
        temp_path.replace(path)
    finally:
        temp_path.unlink(missing_ok=True)


def closest_case(population, dimensions):
    def distance(i):
        size, dim, _ = CASES[i]
        return (math.log(population * dimensions / (size * dim)) ** 2
                + .25 * math.log(dimensions / dim) ** 2)
    return min(range(len(CASES)), key=distance)


def recommend(times, tests, limit):
    """Estimate whole groups plus the final partial group, using measured times."""
    costs = []
    for width in range(1, min(tests, limit, len(times)) + 1):
        groups, tail = divmod(tests, width)
        costs.append(groups * times[width - 1] + (times[tail - 1] if tail else 0))
    # Prefer fewer workers for near ties to avoid unnecessary CPU load.
    cutoff = min(costs) * 1.05
    return next(i for i, cost in enumerate(costs, 1) if cost <= cutoff)


def advance_group(pool, trials, rate):
    if len(trials) == 1:
        return [trials[0].advance(rate)]
    tasks = [pool.submit(trial.advance, rate) for trial in trials]
    return [task.result() for task in tasks]


def measure(machine, cancel, progress):
    widths = range(1, machine["limit"] + 1)
    samples = [[[] for _ in widths] for _ in CASES]
    order = [(case, width) for case in range(len(CASES)) for width in widths]
    rng = random.Random(2027)
    with ThreadPoolExecutor(max_workers=machine["limit"]) as pool:
        for repeat in range(ROUNDS):
            rng.shuffle(order)
            for case, width in order:
                if cancel.is_set():
                    raise InterruptedError
                size, dim, steps = CASES[case]
                trials = [Population(RASTRIGIN, size, dim, False, seed=100*repeat+i)
                          for i in range(width)]
                advance_group(pool, trials, .1)
                start = time.perf_counter_ns()
                for _ in range(steps):
                    advance_group(pool, trials, .1)
                elapsed = time.perf_counter_ns() - start
                samples[case][width-1].append(elapsed / steps / 1e6)
                progress(case, width)
    return dict(machine=machine, measured=datetime.now(timezone.utc).isoformat(),
                times=[[statistics.median(values) for values in row] for row in samples])


class Calibration:
    """One server-local profile. A replacement is published only after all samples."""

    def __init__(self, path=PROFILE_PATH):
        self.path = path
        self.machine = identity()
        self.profile = load_profile(path, self.machine)
        self.lock = threading.Lock()
        self.cancel = threading.Event()
        self.active = False
        self.attempted = False
        self.message = ""
        self.completed = 0
        self.detail = None

    def start(self, force=False):
        with self.lock:
            if self.active or (not force and (self.profile or self.attempted)):
                return
            self.cancel.clear()
            self.active = self.attempted = True
            self.completed = 0
            self.detail = None
            self.message = ""
        threading.Thread(target=self._run, daemon=True).start()

    def _progress(self, case, width):
        with self.lock:
            self.completed += 1
            self.detail = [*CASES[case][:2], width]

    def _run(self):
        try:
            result = measure(self.machine, self.cancel, self._progress)
            if self.cancel.is_set():
                raise InterruptedError
            try:
                save_profile(self.path, result)
            except OSError:
                self.message = "Não foi possível salvar. Perfil disponível nesta sessão."
            self.profile = result
        except InterruptedError:
            self.message = "Calibração cancelada."
        except Exception:
            import traceback
            traceback.print_exc()
            self.message = "Falha na calibração. Confira o terminal."
        finally:
            with self.lock:
                self.active = False

    def status(self, population, dimensions, tests):
        with self.lock:
            case = closest_case(population, dimensions)
            result = dict(machine=self.machine, active=self.active, completed=self.completed,
                          total=ROUNDS * len(CASES) * self.machine["limit"], detail=self.detail,
                          message=self.message, case=case, cases=CASES)
            if self.profile:
                times = self.profile["times"]
                result.update(measured=self.profile["measured"], times=times,
                              choices=[recommend(row, tests, self.machine["limit"]) for row in times])
            return result
