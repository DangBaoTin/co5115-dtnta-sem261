# MovingAI Benchmark Maps

Maps are downloaded from MovingAI (<https://movingai.com/benchmarks/grids.html>) using `data/download_maps.py`.
Raw `.map` and `.scen` files are excluded from Git tracking via `.gitignore`.

Run `python -m data.download_maps --set tuning --map random512-10-0` from the repository root to download one pair. The downloader supports `--set tuning`, `--set report`, `--set tiny`, and `--set scaling`. Omit `--set` and `--map` to download all four sets. The destination is `data/maps/<set>/`. Each pair is saved as `<name>.map` and `<name>.map.scen`, and valid files are reused when a download is resumed. Use `--target-dir` to choose a different data root.

Place the provided `AcrosstheCape.map` and `AcrosstheCape.map.scen` together in `data/maps/examples/`. The fixture in `tests/fixtures/` is available in a fresh checkout.

The loader uses the team's binary octile grid. `.` and `G` are free. `@`, `O`, `T` and `#` are walls. It rejects `S` and `W` because the shared Grid represents free and blocked cells. Map dimensions must match the scenario file, and the loader uses the original scenario lengths under the matching MovingAI movement rules. See the [MovingAI file format](https://movingai.com/benchmarks/formats.html).

## Chosen Map Sets (Section 4.1 ③)

| Purpose | Family | Maps |
| --- | --- | --- |
| Tuning (ACO parameters only) | Random | `random512-10-0`, `random512-20-0`, `random512-30-0` |
| Tuning (ACO parameters only) | Rooms | `8room_000`, `32room_000` |
| Report (final evaluation) | Random | `random512-10-1`..`3`, `random512-20-1`..`3`, `random512-30-1`..`3` |
| Report (final evaluation) | Rooms | `8room_001`..`003`, `16room_001`..`003`, `32room_001`..`003`, `64room_001`..`003` |
| Unit tests & tiny demos | Dragon Age: Origins | `arena`, `den201d`, `den009d` |
| Scaling log–log plots | Berlin Streets | `Berlin_0_256`, `Berlin_0_512`, `Berlin_0_1024` |
