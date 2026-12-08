# Final models and test results

The chosen models of the final configurations and the 10,000-episode test CSVs behind the result tables. Everything
else (all checkpoints, TensorBoard logs, validation runs, videos) is regenerable from the code and each model's
`config.json`, and stays out of git.

## Models
Each folder has the chosen checkpoint (picked on validation seeds, never on test seeds) and the `config.json` of its
training run (every setting, the preset, the git commit).

| Folder | Stage | Train command | Test seeds | Failures / 10,000 |
|---|---|---|---|---|
| `models/08_slow_soft_seed0` (3.0M) | slow: pad 0.2-0.5 m/s | `train.py --preset slow` | 40000-49999 | 0 |
| `models/08_slow_soft_seed1` (4.2M) | slow | `train.py --preset slow --seed 1` | 50000-59999 | 0 |
| `models/08_slow_soft_seed2` (3.9M) | slow | `train.py --preset slow --seed 2` | 50000-59999 | 0 |
| `models/20_fast_25kmh_seed0` (4.0M) | fast: vehicle 4-25 km/h | `train.py --preset fast --pad-speed 4 6.94 --landing-guard 2` | 220000-229999 | 0 |
| `models/20_fast_25kmh_seed1` (4.0M) | fast, 25 km/h | same, `--seed 1` | 230000-239999 | 0 |
| `models/20_fast_25kmh_seed2` (2.7M) | fast, 25 km/h | same, `--seed 2` | 230000-239999 | 2 |

The PID baseline has 0 failures on every test here.

## Reproduce a test
Evaluation is deterministic and seeded, so the CSVs reproduce exactly. `--out` keeps the result out of this folder:

```bash
uv run evaluate.py --model final/models/20_fast_25kmh_seed0/model_4000000_steps.zip \
  --seed 220000 --episodes 10000 --workers 15 --out /tmp/run20_seed0.csv
```

The task settings (vehicle speed, drag, safety layers, observation) come from the `config.json` next to the model.
The PID on the same task:

```bash
# stage slow
uv run evaluate.py --pid --own-velocity-obs --action-rate-limit 0.08 --pad-speed 0.2 0.5 --seed 40000 --episodes 10000
# stage fast, 25 km/h
uv run evaluate.py --pid --own-velocity-obs --action-rate-limit 0.08 --speed-limit 10 --pad-accel-obs --pid-gains fast \
  --drag --start-following --pad-per-physics-step --landing-guard 2 --pad-speed 4 6.94 --seed 220000 --episodes 10000
```

## Test CSVs (`tests/`, gzipped; `pd.read_csv` reads them directly)
- `slow/`: run 8, three seeds, and the PID.
- `fast_25kmh/`: run 20, three seeds, and the PID through the same landing guard.
- `fast_30kmh/`: the earlier 30 km/h task (the Crazyflie's top speed), kept as a finding: run 14 (no guard, 7
  failures) and run 19 (guard v2, 45 failures), each with the PID on the same seeds (0).

One row per episode: `seed`, `outcome` (landed / bad_landing / crashed / out_of_bounds / timeout), `success`,
`duration_s`, `touchdown_speed` (m/s), `touchdown_offset` (m from the pad centre), `max_speed`, `max_tilt_deg`, the
start position, `pad_speed` / `pad_heading_deg`, `guard_steps` (steps where the landing guard changed the command) and
the summed reward terms. A landing counts when the touchdown speed is < 0.5 m/s and the offset < 10 cm.
