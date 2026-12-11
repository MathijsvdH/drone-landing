# Drone Landing on a Moving Platform

A simulated quadcopter learns to land on a moving platform with reinforcement learning (PPO), and is
compared with a hand-tuned PID controller under identical conditions: same observation, same action interface,
same safety layer, same seeds.

<p align="center">
  <img src="assets/landing_run20_forest.webp" alt="PPO agent landing on an RC truck driving at 15 to 25 km/h, five landings" width="800">
</p>
<p align="center"><em>The final stage-fast agent (run 20) landing on a vehicle driving at 15, 18, 21, 23 and 25 km/h:
about 0.1 m/s touchdown, within 2 cm of the centre, in under 3.1 s (test seeds). Rendered in Blender from the logged
simulation poses; the truck and forest are decoration, the pad is the simulated 0.5 m platform.</em></p>

## Results

A landing counts as successful when the touchdown speed is below 0.5 m/s and the drone is within 10 cm of the pad
centre. Policies are deterministic. Settings (PID gains, agent checkpoints) are chosen on validation seeds 500-599 only;
test seeds are fresh and run once.

### Stage fast: vehicle at a constant 4-25 km/h (final)

The pad is a vehicle driving straight at 4-6.94 m/s (15-25 km/h) with air drag; the drone starts already flying along
with it. Both controllers go through the same rate limiter and the same landing guard (descend only when lined up
above the pad, and slowly near it). The agent is run 20, trained with three seeds (tests on seeds 220000-239999);
the PID ran on the same seeds as each agent seed (20,000 episodes).

| Controller | Failures | Touchdown speed (median / max) | Offset from centre (median / max) | Time to land (median) |
|------------|----------|--------------------------------|-----------------------------------|-----------------------|
| PPO (run 20, 3 seeds) | 2 / 30,000 | 0.11 / 0.38 m/s | 1.6 / 10.9 cm | **2.8 s** |
| PID baseline | **0 / 20,000** | 0.11 / **0.25** m/s | 1.5 / **5.2** cm | 7.5 s |

Practically as safe as the PID (the two failures are soft landings just over the 10 cm line, at 24-25 km/h; the
difference is not statistically significant) and about 2.7x faster, just as soft and precise in the typical case. The
PID keeps the tighter worst case and is the only one with zero failures. The agent relies on its safety layers: its
own commands are close to bang-bang, and the rate limiter and the landing guard smooth them in almost every step.

At the Crazyflie's top speed (up to 30 km/h, runs 14-19) the agent kept a ~0.1% tail of failures on every training
seed (tilt close to the drone's limit), while the PID had 0 / 20,000. There the PID is the right tool; the top speed
was lowered to 25 km/h, with fresh training, validation and test seeds.

### Stage cam: realistic sensors (final)

The same 25 km/h vehicle, but the drone no longer knows exactly where the pad is. The relative position comes from a
camera that sees a marker on the pad: noisy, 67 ms late, and lost when the drone tilts too far or is in the last
30 cm (the marker no longer fits in the image). The vehicle's velocity arrives over a datalink (100 ms late, noisy,
packets lost in bursts), and the drone's own velocity has noise and a bias. Both controllers steer on the same
position filter and fly through the same safety layers. The agent is run 20, never trained on noise. Test seeds
240000-249999, 10,000 episodes per controller.

| Controller | Success (95% interval) | Hardest touchdown | Offset from centre (median) | Time to land (median) |
|------------|------------------------|-------------------|-----------------------------|-----------------------|
| PPO (run 20 + filter), seed 0 | **97.6%** (97.3-97.9) | 0.50 m/s | **3.8 cm** | **2.6 s** |
| PPO (run 20 + filter), seed 1 | **97.5%** (97.1-97.7) | 0.44 m/s | 3.7 cm | 2.5 s |
| PPO (run 20 + filter), seed 2 | 96.1% (95.7-96.4) | 0.61 m/s | 4.0 cm | 2.6 s |
| PID + filter | 95.7% (95.3-96.1) | **0.39 m/s** | 4.4 cm | 5.8 s |

Almost all failures are landings more than 10 cm off-centre: in the blind last 30 cm the filter can only
dead-reckon, and its estimate drifts ~4 cm/s for both controllers. So the time spent there decides most of the result.
On two of three training seeds the agent fails ~40% less often than the PID (paired on the same seeds); the third is
level. It lands 2.2x faster; the PID keeps the softer worst case (no touchdown over 0.5 m/s, no crash).

How we got here matters. A first test showed the agent failing 5x less often (97.6% vs 88.1%). The cause turned out
to be the safety layers, not the controller: the landing guard capped the descent *before* the rate limiter, and the
agent's large sideways corrections used up the limiter's budget, so its descent never slowed to the guard's cap. It
crossed the blind zone in 0.9 s, the PID in 1.4 s. With the guard enforced after the rate limiter, both landed ~89%.
Letting both descend 1.5x faster through the blind zone (chosen on validation seeds) gave the result above.

### Stage slow: pad moving in a straight line at 0.2-0.5 m/s (final)

<p align="center">
  <img src="assets/landing_run8.gif" alt="PPO agent landing softly on a pad moving at 0.34 m/s" width="480">
</p>

10,000 test episodes per controller. The agent is run 8, trained with three seeds (30,000 episodes in total,
seeds 40000-59999); the PID was run on seeds 40000-49999.

| Controller | Failures | Touchdown speed (median / max) | Offset from centre (median / max) | Time to land (median) | Max tilt |
|------------|----------|--------------------------------|-----------------------------------|-----------------------|----------|
| PPO (run 8, 3 seeds) | **0 / 30,000** | **0.06** / 0.37 m/s | **0.9** / 7.3 cm | **2.4 s** | 20 deg |
| PID baseline | 0 / 10,000 | 0.14 / **0.19** m/s | 1.5 / **5.4** cm | 6.9 s | 21 deg |

The agent is as safe as the PID, lands softer and more precisely in the typical case, and is about 3x faster.
The PID still has the tighter worst case (max touchdown speed and offset).

### Stage static: static pad

100 test episodes (seeds 1000-1099): PPO 100% (touchdown 0.18 m/s, offset 2.9 cm, 2.7 s), PID 100%
(0.15 m/s, 1.6 cm, 8.8 s).

### Stage accel: vehicle with random speed changes (first attempt)

The vehicle changed speed at 1-2 m/s² every few seconds. On validation seeds the PID (re-tuned for this stage) landed
91% in 10.5 s, the best agent 77% in 3.8 s. The random speed changes turned out to be unrealistic: a cooperative
vehicle that sends its data to the drone would simply hold its speed while the drone lands. Stage fast replaced it.

### What made the difference

Each change was tested in its own training run, one change at a time:

1. **Own velocity in the observation.** With only relative velocity, the agent can't tell its own motion from the pad's,
   so it trails behind like a P-only controller.
2. **Rate limiter on the velocity command (0.08 m/s per step).** The agent's commands were bang-bang. The inner
   velocity loop lagged behind them, and about 1% of episodes ended in loss of control (up to 3 m/s and 66 deg tilt).
   Limiting how fast the command may change removed these failures (78 / 10,000 -> 0 / 10,000). It also made
   exploration safe, so PPO stopped "hovering forever" much sooner.
3. **Safety margin in training.** The agent trains against stricter limits (0.35 m/s, 7 cm) than the test
   (0.5 m/s, 10 cm), like a safety factor in engineering.
4. **Graded landing reward.** A flat landing bonus pays a 7 cm landing the same as a perfect one. Grading it on the
   offset (run 7a) and then also on the touchdown speed (run 8) gave the precision and the soft touchdowns. It also
   removed a rare tail of hard landings that showed up on one of the 7a seeds.

### Findings

- With the same information, a well-tuned PID solves the constant-speed pad perfectly; the agent matches it on safety
  and is faster. The case for RL is in the harder stages (changing speeds, noise, wind).
- Success rates near 100% need large tests: 0 failures in 100 episodes only shows a failure rate below ~3%.
  The final claims use 10,000 episodes per controller.
- Results that look perfect on one training seed may not replicate: run 7a had 0 failures on seed 0 but 7 on seed 2.
  The final stage-slow agent was therefore confirmed on three seeds.
- A safety layer can be bypassed without anyone intending it. The landing guard limited the descent command before the
  rate limiter; an agent that makes large sideways corrections keeps its descent above the guard's limit, because the
  limiter spends its whole budget sideways. Enforcing the limit on what is actually applied closed the gap, and changed
  the stage-cam conclusion from "5x fewer failures" to "as good or slightly better".
- At 30 km/h the action had to change. With an absolute velocity command and a 10 m/s speed limit, exploration noise
  was ±3 m/s, and the agent learned to fly along without ever descending. Commanding a correction on top of the
  vehicle's velocity, which is how real flight stacks layer guidance and control, broke that trap.

## How it works

The environment, `LandingAviary`, extends `BaseRLAviary` from
[gym-pybullet-drones](https://github.com/utiasDSL/gym-pybullet-drones) (PyBullet physics, Crazyflie 2.x model).

- **Observation (18 values; 21 in stage accel):**
  - position and velocity relative to the pad;
  - roll / pitch / yaw and angular velocity;
  - the drone's own velocity;
  - the velocity command currently applied (after the rate limiter);
  - in stage accel, the vehicle's acceleration, broadcast as by a cooperative vehicle with a datalink.

  No absolute world coordinates.
- **Action:** a target velocity, tracked by the library's built-in controller at 30 Hz, through a rate limiter of
  0.08 m/s per step (2.4 m/s²). In stage accel the action is a correction of up to 2 m/s on top of the vehicle's velocity.
- **Reward:** potential-based progress towards the pad, a small time penalty, a landing bonus that drops linearly with
  offset and touchdown speed, a mild penalty for a bad landing (-20) and a large one for a crash (-100). Each term is
  logged separately.
- **Episode end:** landed, bad landing, crashed, or out of bounds (terminated), or the 15 s time limit (truncated).
- **PID baseline:** a PID loop on the relative position that outputs the same velocity action. It uses the pad
  velocity as feedforward, which is the same information the agent has, and goes through the same rate limiter. Gains
  are tuned on the validation seeds.
- **Training:** PPO (Stable-Baselines3 defaults), 8 parallel environments, 5M steps. Checkpoints from 2.5M to 5M are
  scored on the validation seeds. The rule: highest success, ties go to the lowest median touchdown speed.

## Usage

```bash
uv sync
uv run train.py --preset slow --run-name 99_slow_my_run       # stage slow recipe (run 8); flags override the preset
uv run evaluate.py --model results/99_slow_my_run/checkpoints/model_3000000_steps.zip --seed 40000 --episodes 10000 --workers 12
uv run evaluate.py --pid --own-velocity-obs --action-rate-limit 0.08 --pad-speed 0.2 0.5 --seed 40000 --episodes 10000 --workers 12
uv run record_video.py --model results/99_slow_my_run/model.zip --seeds 40000 40001
uv run compare_video.py --left results/99_slow_my_run/model.zip --right pid --labels PPO PID --seeds 40000 --out results/compare/demo.mp4
```

`evaluate.py` reads the task and observation settings from the run's `config.json`, so a model is always evaluated
on what it was trained on.

## Project structure

```
envs/landing_aviary.py   Custom environment: pad / vehicle, observation, reward, termination, rate limiter
train.py                 PPO training (presets B / C / D), TensorBoard outcome and touchdown logging
evaluate.py              Fixed-seed evaluation (agent or PID), per-episode CSV, parallel workers
pid_baseline.py          PID controller baseline
pid_sweep.py, pid_tune.py  PID speed-success sweep (stage slow) and gain tuning (stage accel) on validation seeds
record_video.py          Headless video with a follow camera, can replay episodes by outcome from an eval CSV
compare_video.py         Two controllers side by side on the same seeds
notebooks/               Analysis of training logs and evaluation CSVs
results/                 Models, logs, CSVs and videos (git-ignored)
```

## Roadmap

Run names are `<run number>_<stage>[_<tag>]` (e.g. `08_slow_soft`, `14_fast`).

- [x] static: landing on a static pad
- [x] PID baseline on the same seeds
- [x] slow: pad moving in a straight line at constant speed (as safe as the PID, softer, more precise and 3x faster)
- [x] accel: fast vehicle (up to 30 km/h) with random speed changes (first attempt, replaced by stage fast)
- [x] fast: vehicle at a constant 4-25 km/h with a landing guard (practically as safe as the PID, 2.7x faster)
- [x] cam: camera-based relative position (marker with realistic noise, delay and dropouts; agent as good or better
  than the PID under the same, enforced safety layers, 2.2x faster)
- [ ] road: the vehicle drives straights and bends (up to 2.4 m/s² sideways; in progress)
- [ ] ship: ship deck (heave / pitch / roll, waiting for a calm window)
- [ ] Future work: wind and wake turbulence, learning from pixels end-to-end

## License

[MIT](LICENSE)
