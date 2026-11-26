# Experiment Configurations

Store experiment configuration files (e.g., JSON/YAML) here, separated cleanly between:

- **Tuning configs** (ACO parameter tuning on the tuning map set only: `random512-10-0`, `random512-20-0`, `random512-30-0`, `8room_000`, `32room_000`)
- **Report configs** (final benchmarks, ablations, and scaling experiments on the report map set)

## Experiment Rules (Section 4.1 ⑥)

- **Seeds:** `0..29` (30 runs per instance for stochastic algorithms)
- **Budget:** Shared `Budget(max_evals=..., max_time=...)` across all compared variants (including A* preprocessing work inside Hybrid ACO–A*)
- **CSV Schema:** Fixed columns defined in `experiments/run.py` (`CSV_COLUMNS`) so `stats.py` and `plots.py` work uniformly across all experiments.
