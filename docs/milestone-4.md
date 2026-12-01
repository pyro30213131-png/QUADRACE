# Milestone 4: gates

> **Milestone 4 is done: on three training seeds, the policy passes 3 gates in a row in 200 of 200 evaluation episodes on the figure-8 with 2.0x gate openings (the requirement is 90%), and CI is green.** Each seed trained for about 4 minutes. CI run #7 (commit `85ec276`) passed every step on both Windows (220 s) and Ubuntu (236 s). See `docs/STATUS.md`.

Exit test (handoff sections 8 and 10): on the figure-8 at 2.0x openings, the drone passes 3 gates in a row in 90% of episodes.

![The figure-8 track from above, with a trained policy's path coloured by speed](images/race_fig8_top_down.png)

*Seed 1's policy, deterministic, from the start line (the red dot): it flies the eight gates in order, about 11 m/s in the turns and 19 m/s on the crossing straights. Gates are drawn from above, so each is a line: the dark part is the frame, the white part the opening.*

## What was built

- **Gates and the crossing test** (`crates/quadsim/src/track.rs`): a gate (position, orientation, opening, frame width), a track of gates, the test that says what happened when the drone flew a short segment through a gate's plane, and the corner points of each opening. 22 unit tests.
- **The racing task** (`crates/quadsim/src/race.rs`; it adds methods to the same `Env` as hover): the 43-value observation, the five reward terms, the seven termination causes, random-gate resets for training and start-line resets for evaluation. 45 Rust tests.
- **Wiring** (`env.rs`, `batch.rs`, `lib.rs`): a `Task` enum so one batch flies either hover or race, `QuadSim` reads `task: race` from the track file, `info` has two more fields (`gates_passed`, `gate_index`), `set_state` can say which gate each drone is heading for, `QuadSim.num_gates`.
- **`configs/track_fig8.yaml`**: the eight gates (from the handoff's formula) and every number of the task.
- **Monitoring** (`python/quadrace/monitor.py`, hooks in `ppo.train`): gates passed per episode, the share of lap-length episodes, crashes by gate, speed and altitude (as numbers and as TensorBoard histograms).
- **Evaluation** (`evaluate.py`): `evaluate_race`, 200 deterministic episodes: gates in a row, laps, lap time, peak speed, how episodes end, crashes by gate.
- **Viewer** (`python/quadrace/race_viz.py`): a Rerun replay of a trained policy (gates drawn as frames, the drone, its trail, the target gate highlighted, plots of speed and gates passed), a **live view** that streams the current policy to Rerun while training runs (`train.py --live-view`), and a top-down picture.
- **A hand-written gate chaser** (`tests/helpers.py`): a classical controller that flies gate to gate, used to test the evaluation and to show the environment can be flown without learning.
- **Tests:** 22 for gates and 45 for the racing task in Rust (138 Rust tests in all); 33 for the racing environment through Python (including a comparison with a NumPy implementation of the rules), 21 for monitoring, evaluation and the training script, 12 for the viewer (243 Python tests in all).

## How to run it

```powershell
.venv\Scripts\Activate.ps1
maturin develop --release                      # after any Rust edit

# Train (about 4 minutes on the RTX 4050) and evaluate; the last line of train.py prints the exact command:
python -m quadrace.train --task configs\track_fig8.yaml --run-name race1 --total-timesteps 20000000
python -m quadrace.evaluate --checkpoint runs\race1\checkpoint_000152.pt --task configs\track_fig8.yaml
python -m quadrace.evaluate --checkpoint runs\race1\checkpoint_000152.pt --task configs\track_fig8.yaml --start random_gate

# Watch it: a top-down PNG, and the interactive Rerun viewer on a replay:
python -m quadrace.race_viz --checkpoint runs\race1\checkpoint_000152.pt --rerun

# Watch it learn: stream the current policy to a Rerun window every 15 s of training:
python -m quadrace.train --task configs\track_fig8.yaml --run-name race2 --live-view
tensorboard --logdir runs                      # reward terms, gates per episode, crashes by gate, speed histograms

cargo bench -p quadsim -- race_task_step       # simulator speed with the racing task
```

A run writes to `runs/<name>/` (not committed): `meta.json`, copies of `task.yaml` and `drone.yaml`, `metrics.jsonl`, TensorBoard logs and checkpoints.

## How a gate works

A gate is a square window in a square frame, standing in space. Its own coordinate frame has x along the direction you must fly through it, y to the left and z up. `h` is half the side of the opening, `w` the frame's width, `r = 0.15 m` the radius of the drone, treated as a sphere.

Every physics substep (every 2 ms) the code takes the short straight segment the drone just flew, finds where it crosses a gate's plane (if it does), and measures `m = max(|y|, |z|)` there: how far from the gate's centre line, in "square rings". Then:

| `m` | Meaning |
| --- | --- |
| up to `h - r` | through the opening |
| up to `h + w + r` | the sphere touches the frame: **frame hit** |
| up to `2 (2h + 2w)` | clearly tried but missed (only counted for the target gate, the right way) |
| beyond that | ignored |

What it means for the episode: through the opening of the target gate the right way is a **pass** (the target moves on); a frame hit on any gate, either direction, **ends the episode**; flying past the target gate's opening and frame, the right way but within the missed zone, **ends the episode**; everything else (flying through a gate that is not the target, or backwards through the target, or far away) is ignored.

Two details that make it exact: a segment that ends *exactly* on the plane counts once (the test is "x before is below 0 and x after is 0 or more", so the next segment, which starts at 0, does not count again), and the crossing point is worked out by interpolating along the segment, not by looking at the end point.

## The racing task

- **Observation (43):** velocity in the body frame (3), rotation matrix (9), body rates (3), the four corners of the next gate's opening in the body frame (12), the same for the gate after it (12), the previous action (4).
- **Reward per step (five terms, reported separately in `info["reward_terms"]`):** progress (+1.0 per metre closer to the target gate), gate bonus (+2.5 per gate), body-rate penalty (-0.0002 x rate squared), action-change penalty (-0.002 x change squared), crash (-5.0 once).
- **Episode ends:** 1 frame hit, 2 missed gate, 3 altitude below 0.1 m, 4 out of bounds (more than 5 m outside the box around the gates in x and y, or above 8 m) all set `terminated`; 5 no gate for 6 s and 6 the 30 s time limit set `truncated`.
- **Training starts:** pick a random gate, spawn between the gate before it and that gate (10% to 60% of the way), with 0.5 m of position noise, yaw within 0.3 rad of the direction of travel, tilt up to 0.2 rad and a speed of 0 to 8 m/s toward the gate. (The stacked-gate rule for the Split-S pair is implemented and tested, but the figure-8 never uses it.)
- **Evaluation starts:** at rest 3 m before gate 0 along its pass direction, level, facing the gate.

## Choices worth knowing

1. **"Opening 1.0 m" means the full side of the square**, so `h = 0.5 m` at 1.0x and 1.0 m at 2.0x. The handoff says "opening 1.0 m" and "h half the opening"; I took the first as the full size. At 2.0x the passable zone is therefore 0.85 m either side of the centre line (`h - r`), and 0.35 m at 1.0x. If the handoff meant `h = 1.0` at nominal, the gates are twice as easy as I made them; say so and it is one number in `track_fig8.yaml`.
2. **Only the opening is scaled by the curriculum.** The frame width and the drone radius stay fixed, so tighter gates really are tighter. Thresholds use the scaled `h`, including the missed-gate zone.
3. **Progress switches target on the step a gate is passed.** The handoff says "the progress distance switches to the new gate on that step, so the reward does not jump negative". I measure both the distance at the start of the step and the one at the end to the *new* target, so passing a gate can never make the term negative, and a test checks the case where measuring to the old gate would have given -0.1.
4. **The crash penalty is paid for every termination** (frame hit, missed gate, ground, out of bounds), not only for gates; cut-offs (5 and 6) pay nothing. The handoff lists "crash or missed gate".
5. **If two things end an episode in one step, the earlier in time wins:** a frame hit or missed gate (found during the substeps, and the physics stops there) beats the ground and bounds checks (made at the end of the step). If the 6 s clock and the 30 s limit expire together, the time limit (6) is reported.
6. **Two extra `info` fields:** `gates_passed` (gates passed in this step) and `gate_index` (the gate a frame hit or missed gate involved; otherwise the target gate when the step ended). They exist so the monitor can count gates per episode and crashes by gate. Hover reports zeros. The handoff's `info` is a superset of the two it names.
7. **`set_state(states, target_gates=...)`** can say which gate each drone is heading for (default 0), so tests can place a drone anywhere on the track.
8. **The evaluation moves the start line by up to 0.1 m** (`--start-noise`, 0 gives the handoff's exact start). The handoff's start is the same every time, so for a deterministic policy 200 episodes would be one episode 200 times. With 0.1 m of noise they are still almost the same (see "Results"), which is why the evaluation also offers `--start random_gate`, the training starts.
9. **`race.rs` is a separate file** (the handoff puts "observations, reward, reset" in `env.rs`) so `env.rs` does not grow past 1,500 lines. `StepOut` keeps its observations in fixed arrays of the longest size (43); the hover task uses the first 22 values. No heap allocation while stepping.
10. **Two hover tests changed** because the interface grew, not because behaviour regressed: asking for `task: race` is no longer an error "not available yet", and `info` has two more keys. Their intent (a bad task or config is refused; the `info` fields are as documented) is kept.
11. **The bounding box is taken from the gate centres** in x and y; height has its own limits (0.1 m and 8 m).

## Results

Training: PPO with the handoff settings, unchanged (`configs/ppo.yaml`: 2,048 environments, rollout 64, 8 minibatches, 5 epochs, 2 x 256 tanh networks), the handoff's reward weights, 19.9 million environment steps (152 updates). Nothing was tuned: `docs/tuning-log.md` records that.

| Seed | 3 gates in a row, start line (the exit test) | 3 gates in a row, random training starts | Lap time, start line | Peak speed |
| --- | --- | --- | --- | --- |
| 1 | **200 / 200** | 187 / 200 (93.5%) | 3.36 s | 19.0 m/s |
| 2 | **200 / 200** | 185 / 200 (92.5%) | 3.36 s best, 3.38 s mean | 18.7 m/s |
| 3 | **200 / 200** | 193 / 200 (96.5%) | 3.38 s best, 3.39 s mean | 19.5 m/s |

Evaluation seed 10,000 (not a training seed), 200 episodes, deterministic policy, 2.0x openings. From the start line every episode in every seed also completed a lap and then flew on to the 30 s limit (72 gates, 9 laps). From random starts the failures are 7 to 15 episodes, mostly frame hits, mostly at gate 5 (the far-left gate on the figure-8, which is approached obliquely from the left side).

**Checked independently.** For each seed I rolled out four drones, recorded the true positions at 50 Hz and recounted the gate passes with the NumPy implementation of the rules from the test suite (which is written differently from the Rust code): 72 passes each, no frame hits or missed gates, the same as the simulator reported. The flights look physical: path length 5.6 to 5.7 m per gate (the gates are 4.3 to 8.3 m apart), largest acceleration 46 m/s² (the four motors give up to 34 N of thrust on a 0.75 kg drone, 45 m/s²), altitude between 1.1 and 2.3 m.

**How fast it learns.** Half of the final return is reached after about 6.2 million steps, and the first updates with at least 3 gates per episode come at 3.5 to 3.7 million steps (under a minute of training).

**Speeds.** On an otherwise idle machine, training the racing task runs at about 200,000 environment steps per second end to end (target: 100,000), the same machine and settings as hover's 215,000 to 260,000. The simulator alone, with the racing task: 0.46 million drone-steps per second on 1 thread and 1.6 million on 16 threads (`cargo bench -p quadsim -- race_task_step`, 2,048 drones, release build; physics alone was 0.85 million on one thread and 4.8 million on 16). So gates, the 43-value observation and the resets cost about as much again as the physics, and the target of 1 million per second is still met with threads.

**A baseline without learning.** The hand-written gate chaser (aim at the middle of the next gate at a fixed speed) completes the lap at 3, 4 and 6 m/s in 16.5, 12.7 and 8.7 s. The learned policies fly it in 3.36 s, five times faster than the slowest chaser (still only a first look: `baseline.py` and the real comparison are milestone 8).

### Things to be honest about

1. **The exit test is easy at 2.0x.** The policy reaches it in 4 minutes with unchanged settings. The real difficulty starts at 1.0x openings (milestone 5), where the passable zone shrinks from 0.85 m to 0.35 m.
2. **The 200 start-line episodes are nearly one episode.** A deterministic policy from a start moved by only 0.1 m converges to the same lap (every episode passes exactly 72 gates in 30 s). So 200/200 says "this behaviour is reliable", not "it is robust to many starts". The random-start numbers (92.5% to 96.5%) are the more informative ones, and both are above the 90% bar.
3. **Progress supplies about two thirds of the return** (0.25 of the 0.37 positive reward per step; the gate bonus is 0.12). The handoff calls a run suspect when one term supplies most of the return; here it is expected, because progress measures distance flown and the drone flies 13.7 m/s on average. It is not an exploit: gates passed rose with the return (full-lap-length episodes 95 to 96% at the end) and the evaluation completes laps. The numbers are in the TensorBoard logs for anyone to check.
4. **The drone sometimes banks past vertical** (the thrust axis tilts up to 89 to 95 degrees from straight up in the turns). The physics allows it and nothing in the task forbids it.
5. **Only 20 million steps and one set of settings** were tried (plus one earlier trial run). This is enough for the exit test, not a tuning study.
6. **The live view was tested with a file instead of a window.** The tests stream a short training run to a `.rrd` file and check it is a valid recording with the right contents; I opened the replay in the Rerun viewer, but did not watch a training run through a live window.

## Testing

- **Rust:** 138 tests. `cargo fmt --check`, `cargo clippy --all-targets -- -D warnings`, `maturin develop --release` pass. Gate tests cover each edge of each zone, yawed and pitched gates, the half-open rule, and bad configs.
- **A NumPy oracle** (`tests/test_race_env.py`): the gate rules, the observation, the reward and the episode ends are re-implemented in NumPy on top of the reference simulator, and 400 scenarios (drones placed just before gates, flying at them fast, with sideways offsets that land in the opening, in the frame and beside the gate, some flying backwards, some heading for another gate) are run for 6 steps in both. They agree on every pass, frame hit, missed gate, reward term and observation, and the states agree to 1e-9. The test also counts the events it saw and fails unless there were at least 60 passes, 30 frame hits and 15 missed gates in the 800 or more steps checked, so it cannot pass without exercising the rules.
- **Mutation check:** 57 deliberate bugs in `track.rs` and `race.rs` (reversed signs, wrong thresholds, an ignored radius, a skipped wrap-around, the wrong gate order, a world-frame observation, no position noise, and so on). 54 were caught at once. Of the three that were not: one was a mistake in my mutation (it changed nothing), and, rewritten properly, it was caught only after I added a test for it (a gate hit and the ground hit in the same step); one was a real gap (nothing checked that the spawn position noise is applied), now covered; one is an equivalent bug: testing the whole-step chord instead of each substep's segment. A drone cannot turn round within 20 ms, so the chord and the real path differ by millimetres and no physical test can tell them apart. So 56 of 56 meaningful bugs are caught.
- **Hover is unchanged:** the 71 earlier Rust tests and all 177 earlier Python tests still pass (two changed expectations, choice 10), and the three hover policies from milestone 3, evaluated again on the new build, score the same 200, 199 and 200 of 200. The CartPole PPO fingerprint (a hash of the weights after a seeded run) is also the same as before.

## Not done, on purpose

- No curriculum yet (2.0x only; 1.5x and 1.0x are milestone 5), no `drone_swift.yaml`, no Split-S track (milestone 6 waits for `data/external/track.yaml`), no drag or randomization (milestone 7), no baseline or progress video (milestone 8).
- Per the handoff, the evaluation's lap statistics are reported but only the 3-gates-in-a-row figure is a requirement here.
