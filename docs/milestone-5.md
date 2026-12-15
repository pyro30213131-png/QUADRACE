# Milestone 5: the full lap through tight gates (curriculum to 1.0x)

> **Milestone 5 is done locally: on three training seeds, the policy completes a lap from the start line in 200 of 200 evaluation episodes at 1.0x gate openings (the requirement is 95%), and, under a stricter bar I added, passes 3 gates in a row from 91.7% to 92.2% of 1,000 random starts (my bar: 90%).** With the final recipe each seed took 11 to 21 minutes of training in total, milestone 4's included. The commits are not pushed yet, so CI has not run on them. See `docs/STATUS.md`.

Exit test (handoff section 10): at least 95% lap completion with nominal physics, on the figure-8 at 1.0x openings, on 3 seeds. The curriculum is 2.0x, then 1.5x, then 1.0x, advancing "when 90% of evaluation episodes complete a lap" (handoff section 8).

![The figure-8 at 1.0x openings with a trained policy's path coloured by speed](images/race_fig8_1.0x_top_down.png)

*Seed 1's policy at 1.0x, deterministic, from the start line. Each gate has a 0.7 m window the drone's centre must pass through; the drone passes at a median of 9 cm from the centre line, at most 18 cm, at 14 m/s on average and 20 m/s at most.*

## Results

All numbers are from fresh evaluations on a seed the training never used (30000): 200 start-line episodes (the start moved by up to 0.1 m) and 1,000 random-start episodes, with the deterministic policy.

| Stage | Seed | Laps from the start line | Lap time (best / mean) | 3 gates in a row from random starts | Steps in this stage |
| --- | --- | --- | --- | --- | --- |
| 2.0x (milestone 4) | 1, 2, 3 | 200 / 200 each | 3.36 to 3.39 s | 93.5%, 92.5%, 96.5% | 20M, about 4 min |
| 1.5x | 1 | 200 / 200 | 3.40 / 3.42 s | 93.3% | 21M, 3.5 min |
| 1.5x | 2 | 200 / 200 | 3.36 / 3.36 s | 96.1% | 21M, 3.4 min |
| 1.5x | 3 | 200 / 200 | 3.40 / 3.42 s | 94.9% | 15.7M, 2.4 min |
| **1.0x** | 1 | **200 / 200** | 3.42 / 3.43 s | 92.2% | 52M, 8.4 min |
| **1.0x** | 2 | **200 / 200** | 3.44 / 3.45 s | 91.9% | 89M, 13.7 min |
| **1.0x** | 3 | **200 / 200** | 3.40 / 3.42 s | 91.7% | 31.5M, 4.6 min |

The drone flies the lap in about 3.4 s at every opening size: the policy keeps its speed (peak 19 to 20.4 m/s) and just flies a more precise line. The 1.0x gates cost no lap time.

**Checked independently.** For each seed I rolled out six drones at 1.0x, recorded the true positions at 50 Hz and recounted the gate passes with the NumPy implementation of the rules from the test suite (written differently from the Rust code). The count agreed every time (70 or 71 passes in 30 s, no frame hits or missed gates). Distance of each pass from the gate's centre line, against the 0.35 m limit:

| Seed | Passes | Median | Worst |
| --- | --- | --- | --- |
| 1 | 420 | 0.089 m | 0.180 m |
| 2 | 420 | 0.103 m | 0.328 m |
| 3 | 426 | 0.131 m | 0.295 m |

## What happened, including what did not work

The first attempt followed the handoff to the letter, and it "passed" quickly and badly:

1. **The handoff rule passed in minutes, and the policies were brittle.** Training a stage until 90% of start-line episodes complete a lap (95% at 1.0x) took only a few minutes per stage. But the 200 start-line episodes are nearly one episode (a deterministic policy flies the same lap), so they say little. From random starts only **62% to 68%** passed 3 gates in a row at 1.5x and 1.0x, against 93% to 96% at 2.0x. Seeds 2 and 3 in this first round ended at 63% to 85% (in-run checks).
2. **Why random starts failed** (diagnosed on seed 1, 1.0x):
   - About 120 of 138 failures never passed a single gate: they fail at the first approach.
   - It is not the start noise (with none, success rose only to 74%), not impossible starts (28% of starts already aimed inside the window still failed), and not a brittle racing line (adding the policy's own action noise kept laps at 99%).
   - Failing starts are one-sided and fly dead straight, never correcting a sideways error of about 0.4 m. The gates in question (3, 5, 6, 7, numbered from 0 as the training logs do: the 4th, 6th, 7th and 8th gates) are entered at an angle, which magnifies the error: at 62 degrees off a gate's facing direction, a 0.17 m sideways error at the gate plane becomes 0.36 m, the whole 0.35 m limit. So the real window across the flight path is only about +-0.16 m.
   - The action noise had shrunk from 0.61 to about 0.1 over the stages, so PPO could not explore a correction it never tried.
3. **A stricter stage rule.** A stage now needs laps from the start line *and* at least 90% of random starts passing 3 gates in a row, on two evaluations in a row (`curriculum.py`, `train.py --stage-random-goal`). It also stops itself when stuck: stalled, collapsed, or a non-finite loss.
4. **The experiments** (all on seed 1; every change is in `docs/tuning-log.md`):

   | Run | Setting | Outcome |
   | --- | --- | --- |
   | Control, 1.5x | handoff PPO settings, 600M budget | stalled after 10 min: random starts peaked at 83.5% (21M steps), then fell to 55 to 70% while the noise shrank to 0.07 and start-line laps swung between 0% and 100% |
   | E1, 1.5x | same, 100M budget so the learning rate decays | about 55% after four evaluations; **stopped by me early**, so the learning-rate explanation I first gave was wrong |
   | E2, 1.5x | entropy bonus 0.001 -> **0.01** | **met in 21M steps**: random starts 66.5%, 89%, 93.5%, 94% |
   | 1.0x with E2's setting | entropy 0.01 | not met: random starts 74 to 88%; the action noise grew to 1.46 (actions are clipped at 1, so nothing pushes back and the bonus inflates it) |
   | E3, 1.0x | entropy bonus **0.003** | **met in 52M steps** |
   | E4, 1.0x | entropy 0.01 with the noise capped at 0.5 (`--log-std-max -0.7`) | hovered at 82 to 92% and never held 90% twice in a row; **stopped by me early** |

5. **The recipe, then fixed:** the 1.5x stage with entropy bonus 0.01 starting from the 2.0x policy, the 1.0x stage with 0.003 starting from the 1.5x policy; goals as in item 3. Seeds 2 and 3 ran it unchanged, with no per-seed tuning, and both passed on the first try.

## Is it more robust than the first round? (milestone 7 preview)

Milestone 7 adds noise, delays and different physics, which push the drone off its nominal path just as random starts do. As a stand-in I added Gaussian noise to every action at 1.0x (start-line laps of 200 | random starts passing 3 gates of 400):

| Added action noise | First round, seed 1 | Strict recipe, seed 1 | seed 2 | seed 3 |
| --- | --- | --- | --- | --- |
| 0.0 | 100% / 68% | 100% / 92% | 100% / 92% | 100% / 92% |
| 0.2 | 83% / 58% | 99% / 91% | 80.5% / 83% | 94.5% / 89.5% |
| 0.3 | 32% / 46% | 88% / 85% | 55% / 71% | 89% / 84% |
| 0.5 | 0.5% / 11% | 16% / 45% | not measured | not measured |

The strict recipe is much sturdier than the first round. **Seed 2 is the weakest of the three**: its start-line laps also swung (11.5% in one early evaluation) before settling, and its worst pass was 33 cm from the centre line (limit 35 cm). Milestone 7 will show whether that matters.

## What was built

- **`python/quadrace/curriculum.py`:** `StageEvaluator`, the stage rule: every N updates it evaluates laps from the start line (and random starts), keeps the best evaluation, and stops the run with a reason (goal met, stalled, collapsed, non-finite loss). It writes `evals.jsonl` and TensorBoard curves (`tb_eval`).
- **`train.py` options:** `--opening-scale`, `--init-from` (start from the previous stage's policy), `--stage-goal`, `--stage-random-goal`, `--stall-evals`, `--collapse-evals`, `--eval-every`, `--log-std-max`, `--set KEY=VALUE` (override any task-file value; a typo is an error; the run's `task.yaml` records it). `evaluate.py` and `race_viz.py` take `--opening-scale`.
- **`ppo.py`:** `warm_start` (loads weights and observation statistics, not the optimizer), an `on_update` hook that can stop training, and `log_std_max`.
- **Rust (`race.rs`):** `reset.start_line_fraction`, a share of training resets that start at rest before gate 0 (default 0, which keeps the handoff's starts and random numbers exactly). **Built and tested but not used by the final recipe.**
- **Tests:** 143 Rust tests (5 more) and 305 Python tests (62 more); `cargo fmt --check` and `cargo clippy --all-targets -- -D warnings` pass.

## How to run it

```powershell
.venv\Scripts\Activate.ps1
# 1.5x stage, from the milestone 4 policy (about 3 minutes); it stops itself when its goal is met:
python -m quadrace.train --task configs\track_fig8.yaml --run-name s1_x1.5 --seed 1 --opening-scale 1.5 `
  --init-from runs\race_fig8_seed1\checkpoint_000152.pt --stage-goal 0.90 --stage-random-goal 0.90 `
  --eval-every 40 --collapse-evals 5 --ent-coef 0.01 --total-timesteps 100000000
# 1.0x stage, from the 1.5x policy (5 to 15 minutes):
python -m quadrace.train --task configs\track_fig8.yaml --run-name s1_x1.0 --seed 1 --opening-scale 1.0 `
  --init-from runs\s1_x1.5\checkpoint_000160.pt --stage-goal 0.95 --stage-random-goal 0.90 `
  --eval-every 40 --collapse-evals 5 --ent-coef 0.003 --total-timesteps 150000000
# the last checkpoint of a stage is the one to keep; train.py prints it and the evaluation command
python -m quadrace.evaluate --checkpoint <checkpoint> --task configs\track_fig8.yaml --opening-scale 1.0 --seed 30000
python -m quadrace.evaluate --checkpoint <checkpoint> --task configs\track_fig8.yaml --opening-scale 1.0 --seed 30000 --start random_gate --episodes 1000
python -m quadrace.race_viz --checkpoint <checkpoint> --opening-scale 1.0 --rerun
```

## Choices worth knowing

1. **I made the bar stricter than the handoff**, because the handoff's start-line test is one lap flown 200 times and I judged that a policy passing only it would "break later" (milestone 7). The handoff exit test (95% laps at 1.0x) is met by all three seeds at every stage; the random-start requirement is mine.
2. **The random-start numbers are in-distribution.** They come from the same kind of starts used in training (a fresh seed, not a different kind of start). The stage stops on in-run evaluations with seed 10,000; the numbers in the table are from the separate seed 30000.
3. **"Opening 1.0 m" is still read as the full side of the square** (`h = 0.5 m`). If the handoff meant half the side, these gates are twice as wide as intended. Nothing here resolves that; `docs/STATUS.md` keeps it as an open question.
4. **Which checkpoint is used.** A stage stops when its goal is met, and the checkpoint saved at that update is the one used. In four of the six final stage runs it was also the best evaluation of the stage. Exceptions: seed 1 at 1.0x (best update 360, used 400; both score about 92% on the fresh seed) and seed 3 at 1.5x (best update 80 at 96.0%, used 120 at 95.5%).
5. **Counting runs.** The handoff stops after 10 full training runs without meeting the exit test. The exit test was met at the first stage run of the first round, so the rule never applied; for the stricter bar, seed 1 took 6 experiments (control, E1 stopped, E2, the failed 1.0x, E3, E4 stopped) and seeds 2 and 3 took 2 runs each.
6. **Training time per seed with the final recipe** (all stages including milestone 4): about 16 minutes for seed 1 (not counting its experiments), 21 for seed 2 and 11 for seed 3, well inside the 1 to 2 hours per run you approved.

## Not verified, or not done

- **CI on these commits** has not run (not pushed).
- **Start-line mixture** (`start_line_fraction`) is untested in training; it is available if needed.
- **Why the entropy bonus must differ between stages** (0.01 at 1.5x, 0.003 at 1.0x) is not understood beyond the observation that 0.01 let the noise grow past the clipping limit at 1.0x. It is a recipe found by trial on one seed and confirmed on two others.
- **Seed 2's weaker robustness** is measured but not explained.
- **Milestones 6 to 8** are untouched: no Split-S, no drag, delay or randomization, no baseline or video.
