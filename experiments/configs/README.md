# Experiment Configurations

Paths in JSON are relative to the config file. Each instance sets `family`, `map`, optional `scen`, and either `case_ids` or `case_groups`. If omitted, the scenario path is the map path plus `.scen`. Case IDs are zero-based indices among nonblank scenario data rows.

- `smoke.json` runs a single fixture case. `smoke-data.json` adds Across the Cape and two Random cases, including a same-cell case.
- `report.json` fixes six cases per map across nine Random and twelve Rooms maps. It uses IDs 30–31, 500–501 and 1000–1001 for the short, medium and long groups. These correspond to buckets 3, 50 and 100 for the downloaded Random sample. The runner records the actual `bucket` in the CSV.
- `scaling.json` fixes six cases at each Berlin size and doubles the target distance buckets as the map side doubles. It uses three timing repeats for deterministic solvers and three seeds for ACO and hybrid. Scaling is a separate run from the 30-seed main benchmark.
- Tune ACO parameters on the separate tuning set. The report config starts with a shared budget of 10,000 evaluations and 5 seconds per call. Record any tuning decisions in the config before collecting report results.

## Solver contract

- The runner passes `seed`, `Budget` and each solver's `params` directly to the registered `solve()`. Main benchmark ACO and hybrid runs use seeds 0–29. Deterministic solvers use one seed. Set `timing_repetitions` for deterministic repeats. Repetition 0 is the quality observation for that case.
- Grid paths must return every adjacent cell, including endpoints. The runner checks Grid edges for A*, ACO, hybrid, and optional JPS. If JPS stores jump points internally, expand them when returning `Result.path`. Theta* can return distant waypoints and uses P2's `is_valid_path` and `path_length` for validation. Until those functions are available, a returned Theta* solution is recorded as `validation_unavailable`.
- `Result.history` holds elapsed seconds and best cost from the start of the solver call. The optional `Result.stop_reason` can be `max_time` for the cooperative time limit and `max_evals` for the evaluation limit. A feasible solution returned with `max_time` can pass validation. The runner kills a solver after a 0.25 s allowance for returning and sending the result. Include hybrid setup in the same call, time budget and history time origin. Python test callers can pass `isolate=False` for injected mocks.
- The runner compares recomputed path lengths and unweighted A* baselines with absolute tolerance `1e-6` and relative tolerance `1e-9`. A baseline discrepancy appears as `baseline_mismatch`. The CSV `gap` uses the MovingAI 8-connected length and stays empty for a same-cell case. Theta* may have a negative gap against the 8-connected reference.

## Result files

`experiments/run.py` defines the CSV schema. Every attempted solver call gets a row. `status` identifies outcomes such as `ok`, `failed`, `timeout`, `error` and `invalid_path`. For successful rows, `first_solution_time` uses the first finite history entry or the solver's elapsed time if it returns no history. The per-run history file is listed in `history_file` relative to the CSV. The `tracemalloc` pass measures Python allocations during the solver call and tags its rows with `measurement=tracemalloc`.

The runner derives IDs from code, solver settings, data file hashes, case, seed, repetition and measurement mode. Completed rows are retained during resume. Use `--no-resume` to start the CSV over. Keep the CSV with its `.environment.json` file and `.configs` and `.history` directories for analysis. Earlier CSVs can be analyzed with the fields they already have.
