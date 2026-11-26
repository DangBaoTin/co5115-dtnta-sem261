# CO5115 (Sem 261) — Topic 4: Metaheuristics vs. Heuristic Search

Repository for the **Advanced Algorithms (CO5115)** graduate course project at **HCMUT** — **Topic 4**: a critical, reproducible comparison between **Metaheuristics (ACO, GA)** and **Heuristic Search (A\*, Theta\*, JPS)** on standard **MovingAI 2D Grid Benchmarks**.

---

## 1. Prerequisites & Installation

This project uses **Python 3.12** managed by **`uv`** for fast, deterministic environments across macOS, Linux, and Windows.

### Step 1: Install `uv`

* **macOS / Linux:**
  ```bash
  curl -LsSf https://astral.sh/uv/install.sh | sh
  ```
* **Windows (PowerShell):**
  ```powershell
  powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
  ```
* Restart your terminal if needed, then verify:
  ```bash
  uv --version
  ```

### Step 2: Clone the Repository

```bash
git clone https://github.com/<your-username>/co5115-dtnta-sem261.git
cd co5115-dtnta-sem261
```

### Step 3: Sync the Environment

```bash
uv sync
```

This automatically:
1. Fetches the pinned Python version defined in `.python-version`.
2. Creates a local virtual environment in `.venv/`.
3. Installs the exact locked package versions from `uv.lock` (`numpy`, `scipy`, `matplotlib`, `pandas`, `pyyaml`, `pytest`).

### Step 4: Verify Installation

Run the unit test suite via `uv` (no need to manually activate `.venv`):

```bash
uv run pytest
```

To run any Python module or script inside the project environment:

```bash
uv run python -m <module_name>
```

### Adding New Dependencies

If you need another library during development, add it via `uv` and commit both `pyproject.toml` and `uv.lock`:

```bash
uv add <package-name>          # runtime dependency
uv add --dev <package-name>    # dev/test dependency
```

*(Before final submission, export a `pip`-compatible file so the project can be reproduced with either `uv` or `pip`:)*

```bash
uv export --no-hashes -o requirements.txt
```

---

## 2. Repository Structure

```text
co5115-dtnta-sem261/
├── data/
│   └── maps/                # MovingAI .map and .scen files (ignored by Git)
├── src/
│   ├── core/                # Shared grid, map loader, heuristics, line-of-sight, path utils
│   └── algorithms/          # astar.py, theta_star.py, jps.py, aco.py, ga.py
├── experiments/
│   └── configs/             # YAML configs, benchmark runner, statistical tests, plotting scripts
├── tests/                   # Unit tests for core utilities and algorithm contracts
├── report/                  # LaTeX report source
├── pyproject.toml           # Project metadata & dependencies
├── uv.lock                  # Locked dependency versions
├── .python-version          # Pinned Python version
└── README.md
```

---

## 3. Shared Technical Conventions

* **Movement rules:** 8-connected grid (cardinal step cost `1`, diagonal step cost `√2`) using one agreed corner-cutting rule so A\* path lengths match the optimal lengths in MovingAI `.scen` files.
* **Common solver interface:** Every algorithm in `src/algorithms/` exposes:
  ```python
  result = solve(grid, start, goal, seed=0, budget=Budget(max_evals=10_000, max_time=5.0))
  ```
  returning `path`, `success`, `length`, `runtime`, `nodes_expanded` (or `evaluations`), and `history` (for cost-time curves).
* **Experimental rigor:**
  * Fixed random seeds (`0–29`, ≥ 30 runs per instance for metaheuristics).
  * Strict separation between **tuning** maps and **report** maps.
  * Report median + IQR (or mean ± 95% CI), optimality gap vs. A\*, nonparametric tests (Wilcoxon / Mann-Whitney), log-log runtime scaling, profiling, and peak memory.

---

## 4. Git Workflow

1. **Never push directly to `main`.** Always create a branch for your work.
2. Sync `main` before branching:
   ```bash
   git checkout main
   git pull origin main
   ```
3. Create a feature branch:
   ```bash
   git checkout -b feat/<your-feature>
   # Examples: feat/astar-jps, feat/theta-star, feat/aco, feat/ga, feat/experiments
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

---

## 6. Running Benchmarks & Reproducing Results

1. Download MovingAI 2D grid benchmarks (`.map` and `.map.scen`) from [movingai.com/benchmarks/grids.html](https://movingai.com/benchmarks/grids.html) and place them under `data/maps/`.
2. Run the benchmark suite:
   ```bash
   uv run python -m experiments.runner --config experiments/configs/default_experiment.yaml
   ```
3. Compute summary statistics & nonparametric tests:
   ```bash
   uv run python -m experiments.stats --input results/raw_results.csv
   ```
4. Generate plots (boxplots, log-log scaling, cost-time curves):
   ```bash
   uv run python -m experiments.plot --input results/raw_results.csv
   ```