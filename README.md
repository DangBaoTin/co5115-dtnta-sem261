# CO5115 (Sem 261) — Topic 4: Metaheuristics vs. Heuristic Search

Repository for the **Advanced Algorithms (CO5115)** graduate course project at **HCMUT** — **Topic 4**: a critical, reproducible comparison between **Metaheuristics (ACO, Hybrid ACO–A\*)** and **Heuristic Search (A\*, Theta\*, JPS)** on standard **MovingAI 2D Grid Benchmarks**.

---

## 1. Prerequisites & Installation

This project pins **Python 3.12** (`.python-version`) and supports **`uv`** (with `uv.lock`) as well as standard **`venv` + `pip`** (`requirements.txt`).

### Option A: Using `uv` (Recommended for team sync)

1. Install `uv`:
   * **macOS / Linux:**
     ```bash
     curl -LsSf https://astral.sh/uv/install.sh | sh
     ```
   * **Windows (PowerShell):**
     ```powershell
     powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
     ```
2. Sync the locked environment from `uv.lock`:
   ```bash
   uv sync
   ```
3. Run tests via `uv`:
   ```bash
   uv run pytest
   ```
4. Adding dependencies:
   ```bash
   uv add <package-name>          # runtime dependency
   uv add --dev <package-name>    # dev/test dependency
   uv export --no-hashes -o requirements.txt
   ```

### Option B: Using `venv` + `pip`

```bash
python -m venv .venv
# Activate .venv (PowerShell: .\.venv\Scripts\Activate.ps1)
pip install -r requirements.txt
pytest
# Or with Python's built-in test runner:
python -m unittest discover -s tests -v
```

---

## 2. Repository Layout & File Ownership

| Path | Purpose | Owner |
| --- | --- | --- |
| `src/core/grid.py` | `Grid` representation & 8-connected movement rules (no corner cutting) | P1 |
| `src/core/heuristics.py` | Distance heuristics (`octile`, `euclidean`, `zero`) | P1 |
| `src/algorithms/astar.py` | A\* (with optional weight `w` for Weighted A\*) | P1 |
| `src/algorithms/jps.py` | Jump Point Search (optional) | P1 |
| `src/core/geometry.py` | Line-of-sight, path length, path validity, smoothness / turn counting | P2 |
| `src/algorithms/theta_star.py` | Basic Theta\* (any-angle path planning) | P2 |
| `src/viz/draw.py` | Static figures and trace animations (GIF/MP4) | P2 |
| `src/algorithms/aco.py` | Plain MAX–MIN ACO on grids with plug-in slots | P3 |
| `src/algorithms/hybrid_aco_astar.py` | Hybrid ACO–A\* (wall-aware hint, pheromone seeding, A\* repair) | P4 |
| `src/core/movingai.py` | MovingAI `.map` and `.scen` loader | P5 |
| `src/core/result.py` | Shared `Result`, `Budget`, `Solver` protocol, and algorithm registry | P5 (drafts, all review) |
| `experiments/` | Runner (`run.py`), configs (`configs/`), stats (`stats.py`), plots (`plots.py`) | P5 (+ owners' configs) |
| `data/` | MovingAI map download script and benchmark set docs (`data/maps/` for raw files) | P5 |
| `tests/` | Unit tests (one test file per module) | Each owner |
| `report/` | LaTeX report sources (`main.tex`, `references.bib`) | All |

---

## 3. Common `solve()` Interface & Shared Technical Conventions

Every algorithm in `src/algorithms/` exposes the same `solve()` signature and returns a `Result`:

```python
from src.core.result import Budget, get_algorithm, list_algorithms
from src.algorithms import astar

result = astar.solve(
    grid,
    start,
    goal,
    seed=7,
    budget=Budget(max_evals=10_000, max_time=5.0),
)
# result.path           -> list[(x, y)] from start to goal (empty if failed)
# result.success        -> bool
# result.length         -> float (math.inf if failed)
# result.runtime        -> float (seconds)
# result.nodes_expanded -> int ("work done" for A*-style algorithms)
# result.evaluations    -> int ("work done" for ACO: number of ant walks)
# result.history        -> list[(time, best_length_so_far)]
# result.trace          -> optional step-by-step data for animations

print(list_algorithms())  # ['aco', 'astar', 'hybrid_aco_astar', 'jps', 'theta_star']
solver = get_algorithm("astar")
```

* **Movement rules:** 8-connected grid; straight step cost `1`, diagonal step cost `√2`; **no corner cutting** (a diagonal step is valid only when both adjacent cardinal cells are free); `(0, 0)` is the upper-left corner so A\* lengths match MovingAI `.scen` optimal lengths.
* **Map families:** MovingAI `Random` and `Room` maps (`512×512`), split into separate **tuning** and **report** sets, plus tiny Dragon Age maps (`arena`, `den201d`, `den009d`) for unit tests and Berlin street maps (`256`, `512`, `1024`) for scaling plots. See [`data/README.md`](data/README.md).
* **Experimental rigor:**
  * Fixed random seeds (`0–29`, 30 runs per instance for stochastic algorithms).
  * Shared evaluation/time budgets across compared variants (counting A\* preprocessing work in Hybrid ACO–A\*).
  * Report median + IQR (or mean ± 95% CI), optimality gap vs. A\*, nonparametric tests (Wilcoxon / Mann–Whitney), log-log runtime scaling, profiling, and peak memory.

---

## 4. Run Experiments

Run these commands from the repository root. For the first smoke run, put the provided Across the Cape pair in `data/maps/examples/` and download one Random pair.

```bash
python -m data.download_maps --set tuning --map random512-10-0
python -m experiments.run experiments/configs/smoke-data.json --check
python -m experiments.run experiments/configs/smoke-data.json results/smoke.csv
```

The smoke config uses the fixture and two real maps, including Across the Cape case 0 with expected length `2.0`. The fixture-only config is `experiments/configs/smoke.json`. A solver stub produces a CSV row with `status=not_implemented`.

When the team's solvers are ready, download the report set and run the fixed benchmark.

```bash
python -m data.download_maps --set report
python -m experiments.run experiments/configs/report.json results/report.csv
```

Rerun the same command to resume. Changing solver parameters, budget, inputs, or code creates new run IDs. Use a fresh CSV for a new report campaign to keep all its rows on the same code revision. Run with `--measure-memory` and a separate output CSV to collect Python allocation peaks via `tracemalloc`. Match measurement and timing rows on `trial_id`. The runner measures elapsed time around the entire solver call, including hybrid preparation. Configuration snapshots and history files are stored beside the CSV.

The [experiment config guide](experiments/configs/README.md) documents the solver contract, fixed cases, and result fields. The [data guide](data/README.md) documents the downloader and terrain rules.

### Re-run each owner's experiment

Run these commands from the repository root. Download the indicated map set first if it is not already in `data/maps/`. Each JSON file records its cases, seeds, solver settings and budget.

```bash
# A* / JPS heuristic, weight and symmetry-breaking ablation (report maps)
python -m data.download_maps --set report
python -m experiments.run experiments/configs/p1_ablation.json results/p1-ablation.csv

# Theta* against the exact any-angle optimum (tuning maps; 200 windows per family)
python -m data.download_maps --set tuning --map random512-10-0
python -m data.download_maps --set tuning --map 32room_000
python -m experiments.p2_optimality --count 200 --size 32 --out results/p2/optimality.csv

# ACO parameter tuning and beta=0 ablation (tuning maps)
python -m data.download_maps --set tuning
python -m experiments.run experiments/configs/aco_tuning.json results/aco-tuning.csv
python -m experiments.run experiments/configs/aco_ablation_beta0.json results/aco-beta0.csv
python -m experiments.aco_sensitivity_plots --tuning-csv results/aco-tuning.csv --ablation-csv results/aco-beta0.csv --out-dir results/aco-analysis

# Hybrid parameter tuning and component ablation
python -m data.download_maps --set tuning
python -m experiments.run experiments/configs/hybrid_tuning.json results/hybrid-tuning.csv
python -m experiments.hybrid_tuning_summary results/hybrid-tuning.csv --csv results/hybrid-tuning-summary.csv
python -m data.download_maps --set report
python -m experiments.run experiments/configs/hybrid_ablation.json results/hybrid-ablation.csv
python -m experiments.hybrid_ablation_analysis results/hybrid-ablation.csv --figures results/hybrid-ablation-figures
```

The main `report.json` run also records minimum wall clearance for every valid path. Use a new output CSV when running the updated schema; older CSVs do not contain clearance values.

---

## 5. Statistics, Figures, and Profiling

Run the analysis on the smoke CSV or your own timing results.

```bash
python -m experiments.plots results/smoke.csv results/smoke-analysis
python -m experiments.profile experiments/configs/smoke-data.json results/profile-across --algorithm astar --map AcrosstheCape --case-id 0
```

For a report run, collect the Berlin scaling timings and memory pass separately, then combine the outputs.

```bash
python -m data.download_maps --set scaling
python -m experiments.run experiments/configs/scaling.json results/scaling.csv
python -m experiments.run experiments/configs/report.json results/report-memory.csv --measure-memory
python -m experiments.plots results/report.csv results/report-analysis --scaling-csv results/scaling.csv --memory-csv results/report-memory.csv
```

Use `python -m experiments.stats results/report.csv results/report-tables` for tables only. Use `--code-id` to select a revision if a CSV contains multiple code revisions. Use `experiments.stats.compare_mann_whitney()` for independent samples. The default benchmark analysis pairs observations by case. [SciPy Wilcoxon](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.wilcoxon.html) · [SciPy Mann–Whitney U](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.mannwhitneyu.html)

| Artifact | Interpretation |
| --- | --- |
| `main_summary.csv` | By family and solver config. Includes all primary timing attempts in success rate, accepted paths in quality measures, and measured runtime for successful, failed, and timed-out calls. Counts accompany median, Q1, and Q3. Repetitions after repetition 0 contribute to runtime only. |
| `case_metrics.csv` | Median valid path length and minimum clearance per case and solver config. |
| `paired_wilcoxon.csv` | Length comparisons show valid pairs, nonzero differences and two-sided p-values with Holm adjustment within each family. |
| `path_length_boxplot.png`, `gap_by_map.png`, `success_rate.png` | Case-level path length distributions, median and IQR of gaps by nominal Random wall density or Room side length, and valid successes over attempted runs. Gap uses the verified 8-connected A* length. Theta* can have a negative gap. Missing baselines and same-cell cases leave the gap blank. |
| `cost_time.png`, `cost_time.csv` | Conditional median and IQR of best cost as a percentage of the matched A* length. Runs without an incumbent are counted in coverage and excluded from the cost statistic. |
| `scaling.png`, `scaling_points.csv`, `scaling_fit.csv` | Berlin runtime by map side length in cells, with counts at each size and a fitted log–log slope. Runtime first takes the median successful time per case, then the median across cases of that size. |
| `solver.prof`, `hotspots.csv`, `profile.json` | Separate cProfile pass around one complete solver call, including hybrid setup. Use self time to find expensive functions and cumulative time to inspect call paths. [Python cProfile](https://docs.python.org/3.12/library/profile.html) |

Keep the CSVs with their `.environment.json`, `.configs`, and `.history` artifacts. Environment records include CPU, RAM, OS, Python and package versions, Git revision, and the measurement method. Memory is the peak of Python allocations tracked by `tracemalloc`, measured separately and joined by `trial_id`.

---

## 6. Git Workflow

1. **Never push directly to `main`.** Always work on a feature branch.
2. Sync `main` before branching:
   ```bash
   git checkout main
   git pull origin main
   ```
3. Create a feature branch:
   ```bash
   git checkout -b feat/<your-feature>
   # Examples: feat/astar-jps, feat/theta-star, feat/aco, feat/hybrid-aco-astar, feat/experiments
   ```
4. Make small, clear commits from your own GitHub account:
   ```bash
   git add <files>
   git commit -m "feat(astar): implement 8-connected A* with octile heuristic"
   ```
5. Push and open a **Pull Request** on GitHub for peer review:
   ```bash
   git push -u origin feat/<your-feature>
   ```
