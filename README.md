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

## 4. Git Workflow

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
