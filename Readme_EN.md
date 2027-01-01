# ProTεuS · Genetic algorithm optimization

[Português](Readme.md)

Explore how a population evolves toward the minimum of Rastrigin, Ackley, Sphere, Easom or McCormick. The local dashboard displays the population in 3D, compares convergence curves and exports results as CSV.

## Quick start

Use Python 3.10 or later with pip and a modern browser. NumPy is the only external dependency.

```bash
git clone --branch proteus-dashboard https://github.com/Ravenz23/pin-ga-optimization.git
cd pin-ga-optimization
```

**Windows** — Open `Iniciar.cmd` in the project folder. It prepares a virtual environment, installs NumPy if needed and starts the server. The first installation requires internet access.

**Manual setup** — Create a virtual environment, activate it using the command for your platform and start the application. Use `python3` to create the environment if needed.

```bash
python -m venv .venv
```

| Sistema / System | Comando / Command |
| --- | --- |
| Windows PowerShell | `.\.venv\Scripts\Activate.ps1` |
| Windows CMD | `.venv\Scripts\activate.bat` |
| Linux / macOS | `source .venv/bin/activate` |

```bash
python -m pip install -r requirements.txt
python src/main.py
```

## First experiment

The browser dashboard starts a Rastrigin example. Select functions, set parameters (mutation in percent) and click Executar. Curves show the best fitness per generation. Statistics use completed trials only. Export the CSV before starting another run or reloading. Stop the server with Ctrl+C in the terminal.

## 3D population

Pink markers show individuals and a yellow diamond marks the best fitness. Drag to rotate, scroll to zoom, Shift + drag to pan, and hover for coordinates and actual fitness. Use π to inspect the Easom minimum. Markers are drawn over the surface so valleys do not hide them.

Run at full speed or limit playback during computation to 8 or 25 generations per second. Reported time excludes pacing waits. Replay from generation 0 or scrub through the snapshots. **Ao vivo** returns to the live trial. Large runs sample the 3D history at the displayed interval. Convergence and CSV data keep all completed generations.

One variable produces a curve. Two variables give the actual fitness surface. Above two dimensions, the plot sets all but the first two coordinates to zero. The highlighted individual is always selected by its true fitness.

## Execution and performance

Select **Iniciar pausado** to inspect generation zero. **Pausar** stops after the current generation. **+1 geração** evolves each active trial by exactly one generation and refreshes the 3D view. **Retomar** continues at the selected pace. **Interromper** ends the experiment. The timeline replays existing snapshots. The moon or sun toggles the theme and saves your preference in the browser.

The dashboard uses vectorized NumPy operations with an independent random generator per trial. Manual mode allows up to eight tasks depending on available processors and trial count. This setting limits concurrency. Functions run sequentially.

Table and CSV times measure evolution for a group of trials, excluding initialization, pauses, transfer and rendering. Concurrent trials share the same elapsed time. The original Python functions remain available for direct use.

### Automatic CPU benchmark

The dashboard calibrates automatic execution on first launch. Open **Perfil da CPU** to inspect results or choose **Recalibrar CPU**. Close other intensive workloads for more stable measurements. Cancelling keeps the previous profile. Without a valid profile, the original fallback uses one worker for small workloads and up to four for larger ones.

The benchmark runs the actual vectorized Rastrigin algorithm at 10% mutation with five population and dimension combinations (100 × 2, 3000 × 2, 1000 × 8, 500 × 60 and 1500 × 80). After warm-up it measures one to eight workers depending on available CPUs. It takes the median of three shuffled rounds. Bars show total generations per second across trials, excluding display, transfer and pacing.

Automatic mode matches population size times dimensions and dimension count to the nearest scenario. It estimates the duration of full groups plus any remaining trials. Among options within 5% of the fastest estimated time it prefers fewer workers. Actual performance may vary across functions and settings.

Git ignores the local profile in `.proteus/cpu.json`. The dashboard recalibrates if the file is missing, invalid or incompatible with the CPU, logical processor count, platform, Python, NumPy or benchmark version.

## Tests

Run from the project root with the virtual environment active.

```bash
python -m unittest discover -s tests -v
```

## Credits

A ProTεuS team project. This [fork](https://github.com/Ravenz23/pin-ga-optimization) is based on the [original repository](https://github.com/xLowZ/pin-ga-optimization).

- [@xLowZ](https://github.com/xLowZ)
- [@Ravenz23](https://github.com/Ravenz23)
- [@Mattheug](https://github.com/Mattheug)

[MIT license](Licence)
