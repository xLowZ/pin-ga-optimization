"""Local dashboard and streaming adapter for the genetic algorithm."""
import base64
import json
import math
import queue
import secrets
import threading
import time
import webbrowser
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np

from algorithm.population import Population
from benchmark.cpu import (Calibration, PROFILE_PATH, advance_group, available_workers,
                           closest_case, recommend)
from utils import RASTRIGIN, ACKLEY, SPHERE, EASOM, MCCORMICK

TARGETS = {"Rastrigin": RASTRIGIN, "Ackley": ACKLEY, "Sphere": SPHERE,
           "Easom": EASOM, "McCormick": MCCORMICK}
ASSETS = {"/cpu.js": ("cpu.js", "text/javascript"),
          "/surface.js": ("surface.js", "text/javascript"),
          "/": ("index.html", "text/html"), "/app.js": ("app.js", "text/javascript"),
          "/style.css": ("style.css", "text/css"), "/icon.ico": ("icon.ico", "image/x-icon")}


def validate(data):
    if type(data.get("workers", 0)) is not int or not 0 <= data.get("workers", 0) <= 8:
        raise ValueError("Quantidade de tarefas inválida.")
    if type(data.get("paused", False)) is not bool:
        raise ValueError("Estado inicial inválido.")
    if data.get("pace", 0) not in (0, 8, 25):
        raise ValueError("Ritmo inválido.")
    functions = data["functions"]
    if (not isinstance(functions, list) or not functions or
            any(name not in TARGETS for name in functions) or len(set(functions)) != len(functions)):
        raise ValueError("Selecione uma ou mais funções.")
    for key, low, high in (("population", 3, 5000), ("generations", 1, 10000),
                           ("dimensions", 1, 100), ("tests", 1, 30)):
        if type(data[key]) is not int or not low <= data[key] <= high:
            raise ValueError(f"{key} deve estar entre {low} e {high}.")
    if data["dimensions"] != 2 and set(functions) & {"Easom", "McCormick"}:
        raise ValueError("Easom e McCormick exigem exatamente duas dimensões.")
    if "Ackley" in functions and data["dimensions"] < 2:
        raise ValueError("Ackley exige pelo menos duas dimensões.")
    for rate in (data["mutation"], data["final"] if data["final"] is not None else 0):
        if type(rate) not in (int, float) or not 0 <= rate <= 100:
            raise ValueError("Use taxas de mutação de 0 a 100%.")


def worker_count(data, profile=None):
    limit = min(available_workers(), data["tests"])
    if data.get("workers", 0):
        return min(limit, data["workers"])
    if profile:
        row = closest_case(data["population"], data["dimensions"])
        return recommend(profile["times"][row], data["tests"], limit)
    # Fallback when calibration has been skipped or failed.
    cells = data["dimensions"] * data["population"]
    return min(limit, 4) if cells >= 30000 else 1


class Controls:
    """Only the coordinator consumes commands, between generations."""

    def __init__(self, paused=False):
        self.commands = queue.Queue()
        self.paused = paused

    def permit(self, stop, report, flush, deadline):
        while True:
            if stop.is_set():
                raise InterruptedError
            if self.paused:
                flush()
                report({"state": "paused"})
                command = self.commands.get()
            else:
                try:
                    command = self.commands.get(timeout=max(0, deadline-time.monotonic()))
                except queue.Empty:
                    return
            if command == "stop":
                raise InterruptedError
            if command == "step" and self.paused:
                return
            if command == "pause":
                self.paused = True
            elif command == "resume":
                self.paused = False
                report({"state": "running"})
                return


def history_stride(data):
    count = len(data["functions"]) * data["tests"] * data["population"]
    return max(1, math.ceil(data["generations"] / max(1, 300_000 // count)))


def run(data, emit, stop, controls=None, profile=None):
    workers = worker_count(data, profile)
    pace = data.get("pace", 0)
    variable = data["final"] is not None
    final = data["final"] if variable else data["mutation"]
    rates = np.linspace(data["mutation"]/100, final/100, data["generations"])
    stride = history_stride(data)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for name in data["functions"]:
            for first in range(0, data["tests"], workers):
                if stop.is_set():
                    raise InterruptedError
                # Leave the last generation on screen until the next command.
                first_group = first == 0 and name == data["functions"][0]
                carry_step = controls and controls.paused and not first_group
                if carry_step:
                    controls.permit(stop, emit, lambda: None, 0)
                width = min(workers, data["tests"] - first)
                trials = [Population(TARGETS[name], data["population"], data["dimensions"],
                                     variable) for _ in range(width)]
                pending = [[] for _ in trials]
                frames = [[] for _ in trials]
                elapsed = 0
                generation = 0
                last = time.monotonic()

                def flush():
                    nonlocal last
                    if not pending[0] and not frames[0]:
                        return
                    for i, trial in enumerate(trials):
                        if not frames[i] or frames[i][-1]["generation"] != generation:
                            frames[i].append(dict(generation=generation, points=trial.points(),
                                                  retain=False))
                        best = int(trial.fitness.argmin())
                        emit(dict(name=name, trial=first+i, values=pending[i].copy(),
                                  done=generation == len(rates), seconds=elapsed,
                                  genes=trial.genes[best].tolist(), fitness=float(trial.fitness[best]),
                                  frames=frames[i].copy(), stride=stride, workers=workers,
                                  lead=i == 0))
                        frames[i].clear()
                        pending[i].clear()
                    last = time.monotonic()

                for i, trial in enumerate(trials):
                    frames[i].append(dict(generation=0, points=trial.points(), retain=True))
                if controls:
                    flush()
                deadline = time.monotonic()
                for rate in rates:
                    if controls and not (carry_step and generation == 0):
                        controls.permit(stop, emit, flush, deadline)
                    elif stop.is_set():
                        raise InterruptedError
                    started = time.monotonic()
                    deadline = started + 1 / pace if pace else 0
                    values = advance_group(pool, trials, rate)
                    elapsed += time.monotonic() - started
                    generation += 1
                    done = generation == len(rates)
                    for i, value in enumerate(values):
                        pending[i].append(value)
                        if generation % stride == 0 or done:
                            frames[i].append(dict(generation=generation,
                                                  points=trials[i].points(), retain=True))
                    if done or pace or generation == 1 or time.monotonic() - last >= .06:
                        flush()



class Dashboard(BaseHTTPRequestHandler):
    def log_request(self, code="-", size="-"):
        if self.path not in ("/next", "/cpu/info") or code != 200:
            super().log_request(code, size)

    def reply(self, code, content=b"", mime="text/plain"):
        self.send_response(code)
        self.send_header("Content-Type", mime + "; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Security-Policy", "default-src 'self'; frame-ancestors 'none'")
        self.send_header("Content-Length", str(len(content)))
        self.end_headers()
        self.wfile.write(content)

    def do_GET(self):
        if self.path == "/capacity":
            return self.reply(200, str(available_workers()).encode())
        if self.path not in ASSETS:
            return self.reply(404)
        file, mime = ASSETS[self.path]
        self.reply(200, Path(__file__).with_name(file).read_bytes(), mime)

    def cpu_request(self, data):
        cpu = self.server.calibration
        args = [data[key] for key in ("population", "dimensions", "tests")]
        if not all(type(value) is int and low <= value <= high
                   for value, (low, high) in zip(args, [(3, 5000), (1, 100), (1, 30)])):
            return self.reply(400, "Parâmetros de CPU inválidos.".encode())
        with self.server.lock:
            if self.path in ("/cpu/auto", "/cpu/start"):
                if self.server.job and self.server.job.is_alive():
                    return self.reply(409, "Aguarde a conclusão do experimento.".encode())
                cpu.start(force=self.path == "/cpu/start")
            elif self.path == "/cpu/cancel":
                cpu.cancel.set()
            state = cpu.status(*args)
            state["workers"] = state["choices"][state["case"]] if "choices" in state else worker_count(data)
        self.reply(200, json.dumps(state).encode(), "application/json")

    def do_POST(self):
        if (self.headers.get("Origin") != self.server.url or
                self.headers.get("Host") != self.server.url[7:] or
                self.headers.get("Content-Type") != "application/json"):
            return self.reply(403)
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if not 0 < length <= 4096:
                return self.reply(400)
            data = json.loads(self.rfile.read(length))
            if self.path in ("/cpu/info", "/cpu/auto", "/cpu/start", "/cpu/cancel"):
                return self.cpu_request(data)
            if self.path in ("/next", "/stop", "/step", "/pause", "/resume"):
                job = self.server.job
                if job is None or data != job.token:
                    return self.reply(409, "Sessão encerrada.".encode())
                if self.path != "/next":
                    if self.path == "/stop":
                        job.stop.set()
                    job.controls.commands.put(self.path[1:])
                    return self.reply(200)
                try:
                    event = job.events.get(timeout=1)
                except queue.Empty:
                    if not job.is_alive() and job.events.empty():
                        return self.reply(410, "Sessão encerrada.".encode())
                    return self.reply(200, b"{}", "application/json")
                return self.reply(200, event, "application/json")
            if self.path != "/run":
                return self.reply(404)
            validate(data)
        except (TypeError, KeyError, ValueError) as exc:
            return self.reply(400, str(exc).encode())
        with self.server.lock:
            if self.server.job and self.server.job.is_alive():
                return self.reply(409, "Já há um experimento em andamento.".encode())
            if self.server.calibration.active:
                return self.reply(409, "Aguarde ou cancele a calibração da CPU.".encode())
            job = Job(data, self.server.calibration.profile)
            self.server.job = job
            job.start()
        self.reply(200, job.token.encode())


class Job(threading.Thread):
    """Bounded queue with backpressure for slow or disconnected browsers."""

    def __init__(self, data, profile=None):
        super().__init__(daemon=True)
        self.data = data
        self.profile = profile
        self.controls = Controls(data.get("paused", False))
        self.stop = threading.Event()
        self.token = secrets.token_hex(16)
        self.events = queue.Queue(maxsize=4)

    @staticmethod
    def encode_array(array):
        if not isinstance(array, np.ndarray):
            raise TypeError("Expected a population array")
        return base64.b64encode(array).decode("ascii")

    def emit(self, event):
        payload = json.dumps(event, allow_nan=False, default=self.encode_array).encode()
        self.events.put(payload, timeout=15)

    def run(self):
        try:
            try:
                run(self.data, self.emit, self.stop, self.controls, self.profile)
            except InterruptedError:
                self.emit({"status": "Interrompido"})
            except Exception:
                self.emit({"error": "Erro na execução. Verifique o terminal."})
                raise
            else:
                self.emit({"status": "Concluído"})
        except queue.Full:
            self.stop.set()


def create_server(profile_path=PROFILE_PATH):
    server = ThreadingHTTPServer(("127.0.0.1", 0), Dashboard)
    server.lock = threading.Lock()
    server.calibration = Calibration(profile_path)
    server.job = None
    server.url = f"http://127.0.0.1:{server.server_port}"
    return server


def serve():
    with create_server() as server:
        print(f"ProTεuS | {server.url} | Ctrl+C para encerrar", flush=True)
        webbrowser.open(server.url)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            server.calibration.cancel.set()
            if server.job:
                server.job.stop.set()
                server.job.controls.commands.put("stop")
