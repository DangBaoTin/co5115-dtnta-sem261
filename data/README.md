# MovingAI Benchmark Maps

Maps are downloaded from MovingAI (<https://movingai.com/benchmarks/grids.html>) using `data/download_maps.py`.
Raw `.map` and `.scen` files are excluded from Git tracking via `.gitignore`.

## Chosen Map Sets (Section 4.1 ③)

| Purpose | Family | Maps |
| --- | --- | --- |
| Tuning (ACO parameters only) | Random | `random512-10-0`, `random512-20-0`, `random512-30-0` |
| Tuning (ACO parameters only) | Rooms | `8room_000`, `32room_000` |
| Report (final evaluation) | Random | `random512-10-1`..`3`, `random512-20-1`..`3`, `random512-30-1`..`3` |
| Report (final evaluation) | Rooms | `8room_001`..`003`, `16room_001`..`003`, `32room_001`..`003`, `64room_001`..`003` |
| Unit tests & tiny demos | Dragon Age: Origins | `arena`, `den201d`, `den009d` |
| Scaling log–log plots | Berlin Streets | `Berlin_0_256`, `Berlin_0_512`, `Berlin_0_1024` |
