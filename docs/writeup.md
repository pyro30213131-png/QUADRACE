# How quadrace works, what went wrong, and what is approximate

This is the technical write-up behind the README: the dynamics model, the reward, how the policies were trained, what failed and what fixed it, and what you should not take as proven. Each milestone page in this folder has the detail and the numbers for its own step. The results quoted here come from `docs/milestone-8.md`; one command, `python -m quadrace.results`, produces all of them.

## What this is, and what it is not

A drone races through square gates in simulation. A small neural network sees the drone's own state and the next two gates (no camera) and commands collective thrust and three body rates 50 times a second. It learns by trial and error (PPO, written by hand in PyTorch) over hundreds of millions of simulated steps. The simulator is written in Rust and runs thousands of drones at once.

It is **not** a model of a particular real drone, and it was never flown on hardware. The Swift paper's mass, thrust, gate size and track are used; the rest of the dynamics (inertia, arm length, torque coefficient, rate limits, controller gains) have no public source and are plausible values for a 5-inch racing quad. So the claim is "the Swift paper's track, mass, thrust and gate size, with approximate dynamics", not "Swift's drone".

## The simulator

**State** (17 numbers per drone): position (3, world frame), attitude quaternion (4, scalar first, body to world), velocity (3, world), body rates (3, body frame) and the four motor thrusts. Physics runs at 500 Hz and the policy at 50 Hz, so each action is held for 10 physics steps.

**Equations** (`R` is the rotation matrix of the quaternion, `T` the total thrust, `D` a diagonal drag matrix, `tau_m` the motor time constant):

```
p_dot     = v
v_dot     = g + (1/m) R [0, 0, T] - (1/m) R D R^T v
q_dot     = 0.5 q (x) (0, omega)
J omega_dot = tau - omega x (J omega)
f_i_dot   = (f_cmd_i - f_i) / tau_m
```

**One physics step**, in this order: a rate controller turns the commanded body rates into a desired torque (`J Kp (omega_cmd - omega) + omega x J omega`); a 4x4 mixing matrix turns thrust and torque into four motor commands; each is clamped to `[0, f_max]`; each motor lags its command exactly (`f = f_cmd + (f - f_cmd) exp(-dt/tau_m)`); then fourth-order Runge-Kutta integrates position, velocity, attitude and body rates, and the quaternion is renormalized.

**The action** is four numbers in `[-1, 1]`: thrust `T_cmd = (a0 + 1)/2 * 4 f_max` and body rates `omega_cmd = a[1:4] * max_rates`. Commanding body rates (not motor speeds) is how the Swift paper's policy works, and it keeps the learned part simple: the fast attitude loop is hand-written.

**How it was checked.** A plain NumPy version (`ref_sim.py`) was written first and tested against physics worked out by hand (free fall, conserved angular momentum, exact rotation formulas, hover). The Rust version was then ported from it and agrees to about 1e-14 after one second of flight on 100 random states. Results do not depend on the number of threads (one seeded random generator per environment; a test compares 1 thread and 8 threads and the default count bit for bit). Over the milestones, deliberate bugs were planted in the Rust code to see whether the tests notice: 18 in the PPO and all caught, 24 in the hover environment all caught, 57 in the gate and race code (54 caught at once; of the other 3, one changed nothing, one was a real test gap now closed, one is equivalent behaviour), and 23 in the milestone 7 randomization code (20 at once, 3 gaps found and closed).

## The racing task

**Gates.** A gate is a square frame with a square opening. The drone is a sphere of radius `r = 0.15 m`. Every physics step the segment from the previous position to the current one is tested against each gate plane. With `h` half the opening, `w` the frame width and `m = max(|y|, |z|)` where the segment crosses the plane (gate frame):

- `m <= h - r`: through the opening. If it is the target gate, in the right direction, that is a pass.
- `h - r < m <= h + w + r`: a frame hit, and the episode ends.
- Target gate, right direction, outside the frame but `m <= 2(2h + 2w)`: a missed gate, and the episode ends.
- Anything else (far-away crossings, a non-target opening, the target backwards) is ignored.

On the Split-S the opening is 1.45 m and the frame 0.3 m, so the drone's centre must pass within 0.575 m of the gate's centre line on each axis.

**Observation** (43 numbers, all relative to the drone): velocity in the body frame (3), the rotation matrix (9), body rates (3), the four opening corners of the next gate and of the gate after it in the body frame (24), and the previous action (4). There is no memory: the policy is a plain feed-forward network. That matters later (it cannot see its own motor strength).

**Reward** per policy step:

| Term | Value | Why |
| --- | --- | --- |
| Progress | +1.0 per metre closer to the next gate than the step before | the dense signal that makes learning possible; about two thirds of the return |
| Gate passed | +2.5 | marks the goal |
| Body-rate penalty | -0.0002 x (rate)^2 | keeps the flight smooth |
| Action-change penalty | -0.002 x (change)^2 | stops jitter |
| Crash or missed gate | -5.0, once | the cost of ending the episode |

An episode lasts at most 30 s; it is also cut off if no gate is passed for 6 s. A run is suspect when reward rises while laps do not (an exploit). Training logs every reward term and the lap rate separately so that can be seen, and the numbers in the README are laps completed, measured directly in a separate evaluation, not reward, so an exploit could not inflate them.

## The learning

PPO with 2,048 environments, 64-step rollouts, 8 minibatches and 5 epochs, discount 0.99, GAE 0.95, clip 0.2, learning rate 3e-4 decaying to zero, separate 2x256 tanh networks for the actor and the critic, a learned state-independent action noise, and running mean and variance normalization of observations (saved with every checkpoint). On a cut-off at the time limit the value target is bootstrapped from the final observation; on a real ending it is not. The hand-written PPO was first checked against Stable-Baselines3 on CartPole and Pendulum (3 seeds each) before it touched a drone.

The recipe per task, each stage starting from the previous policy:

1. **Hover** (milestone 3): a sanity task for the simulator and PPO. 199 to 200 of 200 episodes within 0.1 m of the target on all 3 seeds.
2. **Figure-8** (milestones 4 and 5): a curriculum that tightens the gates, 2.0x, then 1.5x, then 1.0x openings.
3. **Split-S** (milestone 6): each seed fine-tunes its figure-8 policy on the Swift track.
4. **Randomized physics** (milestone 7): each episode draws its own mass, inertia and max thrust (plus or minus 10%), motor lag (plus or minus 20%), drag (0 to twice nominal), action delay (0 to 20 ms) and gate positions (plus or minus 0.1 m), and the observations carry noise. The controller keeps believing the nominal inertia and rate limits; the drawn max thrust is the motors' real limit while the action scale stays nominal, so a weaker drone gets the same command and delivers less (decided by the owner, 2026-12-17).
5. **Wider fine-tune** (after milestone 7, at the owner's request): each seed trained further at 1.5 times those ranges.

## What failed, and what fixed it

| Where | What went wrong | Cause | What fixed it |
| --- | --- | --- | --- |
| Milestone 5 | The handoff's stage rule passed in minutes, but the policies were brittle from random starts | 200 start-line episodes are nearly one episode for a deterministic policy, so the rule said almost nothing | A stricter rule I added: laps from the start line and at least 90% of random starts passing 3 gates, twice in a row; entropy bonus 0.01 at 1.5x and 0.003 at 1.0x. Seeds 2 and 3 passed the same recipe first time |
| Milestone 6 | A good policy suddenly crashed every start-line episode at gate 1 while random starts stayed fine | Training never started at rest before gate 1 | 20% of training episodes start at rest (`start_line_fraction=0.2`); the evaluation's random starts always ignore that mix so the number means the same thing |
| Milestone 6 | A printed "evaluate it with" command would have scored a Split-S policy on the figure-8 drone | The command left out `--drone` | It names the drone when it is not the default, with a test |
| Milestone 6 | The authors' gate frames of gates 4 and 5 already overlap by 7 cm | A property of the real track | The gate scale is capped at 1.0 and never widened (a deviation from the handoff's rule, flagged to the owner) |
| Milestone 7 | Under randomized physics, training stalled: action noise grew from 0.42 to 2.1 and laps swung between 70% and 88% | An entropy bonus of 0.01 (right for milestones 5 and 6) is too high once the data is noisy | Entropy 0.001; the goal was met on all 3 seeds in 4 to 7 minutes |
| Milestone 7 | The weakest-motor quarter of episodes (thrust 0.90 to 0.95 of nominal) was flown in only 55% to 66% of laps, the other three quarters in 96% to 99% | The network cannot see its own max thrust, and the actions are not scaled to it. Plausibly the policy, which peaks near 20 m/s, has little thrust to spare; I did not test that | Fine-tuning at 1.5x the ranges raised that quarter to 83% to 86%, and held-out (2.0x) laps from 29% to 36% up to about 61%. Not solved: the hand-written baseline flies that quarter in every lap, but at 4 to 5 m/s |
| Milestone 8 | Benchmark throughput moved by 20% or more between runs on the laptop | A laptop CPU, and turbo and thermal behaviour | The headline is the median of 3 runs |
| Milestone 8 | "At least 2 times faster than the baseline" depends on how fast the baseline flies | The handoff says "a fixed low speed" without a number | Every baseline speed from 3 to 12 m/s is reported; see `docs/milestone-8.md` |

## What is approximate or not proven

- **The drone.** Mass 0.87 kg, thrust 8.75 N per motor (35 N / 4), and the motor time constant 39.1 ms come from the Swift and Agilicious papers; the Agilicious value is from a neighbouring build. Inertia, arm length, yaw torque coefficient, rate limits and controller gains are approximate. Nothing here has been flown on hardware.
- **The randomization ranges** are the handoff's, not measured from a drone. The delay range (0 to 20 ms) is shorter than the 40 ms sensorimotor latency the Swift paper reports; 40 ms is reached only in the 2.0x held-out test.
- **The track and gate size** are the Swift authors' `track.yaml` (CC BY 4.0, Zenodo 7955278) and the defaults of their code (1.45 m opening, 0.3 m frame); the file has no gate size.
- **"Held-out"** means every randomization range widened beyond training. For the policies trained at the handoff's ranges that is 1.5x (the handoff's definition). The fine-tuned policies trained at 1.5x, so their held-out test is 2.0x, which is the widest the delay history supports (40 ms) and is 1.33 times their training width, not 1.5.
- **The start line** is moved by up to 0.1 m in every evaluation (a deterministic policy would otherwise fly one lap 1,000 times).
- **One laptop**, one evaluation seed per table (80000), 200 or 1,000 episodes per cell: about 3 points of sampling noise on a rate near 90%.
- **The baseline's lap-time ratio** is not a single number: 3.5x at its default 4 m/s, 2.1x at the fastest speed where it still completes 95% of nominal laps.
