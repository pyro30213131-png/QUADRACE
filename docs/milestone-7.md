# Milestone 7: robustness (drag, action delay, domain randomization)

> **Milestone 7's exit test is met on three training seeds: with randomized physics on the Split-S, the policy completes a lap from the start line in 89.5% to 90.9% of 1,000 fresh evaluation episodes (the requirement is 85%).** The held-out physics (every range 1.5 times as wide) gives 61.3% to 61.9%, reported with no target. With randomization off the same policies still fly 200 of 200 laps. Training took 3.6 to 6.6 minutes per seed, from each seed's own milestone 6 policy. See `docs/STATUS.md`.

Exit test (handoff section 10): at least 85% lap completion with randomized physics on the Split-S. Handoff section 9 adds the held-out result, with every randomization range widened to 1.5 times its training width, "reported, no target".

## What changed in the simulator

Everything below is drawn **inside the Rust environment, once per episode**, with the same one-generator-per-environment rule as the resets (so results do not depend on the thread count). It is switched on by the `randomization:` section of `configs/track_split_s.yaml`:

| `scale` | Meaning |
| --- | --- |
| `0` (the file's default) | Off. The simulation is exactly the one of milestone 6: every earlier result and test is unchanged. |
| `1` | The handoff's training ranges (table below). |
| `1.5` | The held-out ranges: every range 1.5 times as wide. |

Switch it with `--set randomization.scale=1.0` (`train.py`, `evaluate.py` and `race_viz.py` all take `--set`).

| What | Training range (scale 1) | Held-out (scale 1.5) |
| --- | --- | --- |
| Mass, inertia, maximum thrust | each +-10% | +-15% |
| Motor time constant | +-20% | +-30% |
| Drag | 0 to 2 times the nominal 0.3 N s/m (this switches drag on) | 0 to 3 times |
| Action delay | 0 to 20 ms, in whole physics steps of 2 ms | 0 to 30 ms |
| Gate positions | each gate moves up to 0.10 m along each axis | 0.15 m |
| Observation noise (new every policy step) | velocity 0.05 m/s, body rates 0.02 rad/s, every gate corner coordinate 0.02 m (standard deviation) | 1.5 times |

Not randomized: arm length, yaw torque coefficient, body-rate limits, rate-loop gains and gravity.

### Choices that change what the numbers mean

1. **The controller does not know the drawn drone.** The action mapping (`action_to_commands`) and the rate controller keep the nominal inertia and limits; the physics, the motors' lag and the motors' thrust limit use the drawn values. Without this the inertia draw would do nothing (the rate controller would cancel it exactly); a test pins it (`the_real_drone_is_flown_while_the_controller_believes_the_nominal_one`). The same holds for thrust: a drone whose motors are really 10% weaker is still sent the same command, and the motors simply cannot deliver all of it. **This is the main thing the policy fails on (see below).**
2. **The delay is a whole number of physics steps**, drawn uniformly from 0 to the maximum, so the training width gives 0 to 10 steps. Step `k` of a policy step flies the command that was given `delay` steps earlier: this step's action, the previous one's, or the one before that (a two-deep history, so up to 40 ms works). Before an episode's first action the drone is taken to have been commanded hover for its own mass.
3. **The policy does not see the gate shift.** The true gates move (the crossing test and the progress reward use the moved gate); the observation still shows the gates where the track file puts them, like an onboard map that is slightly wrong. `randomization.gates_visible: true` shows the policy the moved gates instead; it is built and unit-tested but **no policy was trained with it**.
4. **Noise is added to the observation only**, not the physics: velocity, body rates and the 24 corner values. The rotation matrix and the previous action stay exact. The `final_obs` of an episode that ended is noisy too. Gaussian by hand (Box-Muller), because no `rand_distr` crate is approved.
5. **Gate-scale cap still 1.0**, not the handoff's literal 0.95 (the open question from milestone 6).

## Results

All numbers: the deterministic policy, the Swift drone and track, **every episode with its own random physics**, the final checkpoint of each seed (update 400, 240 and 160). Evaluation seeds the training never used.

**The exit test, 1,000 fresh start-line episodes (seed 50000, start moved by up to 0.1 m), laps = all 7 gates and then gate 1 again:**

| Seed | Training-width physics (scale 1): **laps** | Held-out physics (scale 1.5): laps |
| --- | --- | --- |
| 1 | **90.9%** | 61.3% |
| 2 | **89.9%** | 61.9% |
| 3 | **89.5%** | 61.5% |

Smaller checks, same policies (200 start-line episodes | 1,000 random starts passing 3 gates in a row):

| Seed | Scale 1, seed 30000 | Scale 1, seed 40000 | Scale 1.5, seed 30000 | **Randomization off**, seed 30000 |
| --- | --- | --- | --- | --- |
| 1 | 89.0% / 91.5% | 92.5% / 90.2% | 57.5% / 75.0% | **100%** / 98.1% |
| 2 | 88.0% / 91.7% | 90.0% / 92.8% | 56.0% / 73.8% | **100%** / 96.9% |
| 3 | 88.5% / 93.3% | 90.0% / 93.9% | 60.5% / 73.9% | **100%** / 97.4% |

Lap time with randomized physics (scale 1, mean, seed 30000): 5.57, 5.67, 5.68 s (best single laps 5.10 to 5.22 s); with randomization off 5.48, 5.57, 5.58 s. Peak speed up to 22.4 m/s. Nothing was lost at nominal physics: the random-start rate there (96.9% to 98.1%) is above the milestone 6 policies' (94.2% to 96.5%).

**Before any training.** The milestone 6 policies flown on the new simulator with no further training (seed 30000): laps 100% / 100% / 100% with randomization off (identical to the milestone 6 numbers, which also confirms the new code changes nothing at scale 0), **14.0% / 34.5% / 25.0%** at scale 1 and 5.5% / 12.5% / 11.5% at scale 1.5. So the randomization is not a formality: it breaks the old policies, and training repairs most of it.

**Checked independently.** For the 1,000 episodes per seed above I recorded the drone's position after every policy step and recounted the gate passes in NumPy, with each episode's gates moved to where that episode really had them, using the rules from the test suite (written differently from the Rust code). Lap verdicts agreed in 3,000 of 3,000 episodes at scale 1 and in 2,999 of 3,000 at scale 1.5 (one episode differs: the recount samples the path at 50 Hz while the simulator tests the 500 Hz path, so a pass within a few millimetres of the limit can go either way). The pass counts differ in 1 to 3 episodes per seed at scale 1 and 3 to 5 at scale 1.5, for the same reason. A third count, from the reward's gate term, matched the simulator exactly every time.

### Where it fails

Of the 1,000 scale-1 episodes, 171 (seed 1), 225 (seed 2) and 214 (seed 3) ended in a crash; the rest ran to the 30 s limit. Most are frame hits (148, 164, 154); the rest are ground hits and a few missed gates. Gate numbers count from 1: the most common place is **gate 3** (61, 95 and 66 crashes), then gate 4 on seed 1 (29), gate 6 on seed 2 (44) and gate 5 on seed 3 (38).

**What goes with failure** (laps by quarter of the drawn value, lowest quarter first, 1,000 scale-1 episodes):

| Draw | Seed 1 | Seed 2 | Seed 3 |
| --- | --- | --- | --- |
| **Maximum thrust** (0.90 to 1.10 times nominal) | **67%**, 99%, 100%, 98% | **66%**, 96%, 100%, 97% | **66%**, 96%, 98%, 97% |
| Mass | 90%, 90%, 94%, 89% | 87%, 92%, 93%, 88% | 87%, 92%, 92%, 87% |
| Delay (0 to 2, 3 to 5, 6 to 8, 9 to 10 steps) | 91%, 91%, 92%, 89% | 92%, 90%, 89%, 88% | 88%, 90%, 92%, 88% |
| Largest gate shift | 88%, 91%, 92%, 92% | 90%, 87%, 91%, 92% | 91%, 86%, 89%, 92% |

(Inertia, motor time constant and drag show no consistent pattern either; the numbers are in `runs/m7_eval/`, not committed.) And each quantity on its own, at its training width and at 1.5 times (laps of 400 start-line episodes, the others off):

| Only this is randomized | Seed 1: x1 / x1.5 | Seed 2: x1 / x1.5 | Seed 3: x1 / x1.5 |
| --- | --- | --- | --- |
| **Maximum thrust** | **88%** / 75% | **78%** / 67% | **78%** / 66% |
| Delay (0 to 20 / 30 ms) | 99.8% / 98% | 100% / 89% | 100% / 89.5% |
| Delay 0 to 40 ms (beyond the handoff) | 75% | 68% | 69% |
| Each of mass, inertia, motor lag, drag, gate positions, observation noise | 97% to 100% / 94.5% to 100% | 100% / 100% | 100% / 99% to 100% |

**So the one real limit is the motors' strength** (but see "Follow-up: the waypoint baseline on weak motors" below: a slow controller flies the weakest motors without trouble, so it is a limit of flying fast, not of flying). With the controller sending commands as if the motors were nominal, a drone whose motors are 5% to 10% weaker cannot follow the policy's hardest thrust demands, and about a third of those laps fail; everything else (mass, inertia, motor lag, drag, 0.1 m gate errors, noise) the policies already shrug off, and delay up to 20 ms too. At 1.5 times, the thrust range reaches -15% and part of the loss is the same effect (the lowest quarter completes only 16% to 21% of laps); at 1.5 times the lightest quarter of masses also does badly (38% to 44%), which I did not look into. These are descriptions of where laps end, not causal tests (I did not fix all the other draws and vary one).

## Follow-up (2026-12-17): laps by motor strength, and the waypoint baseline on weak motors

You decided to keep the nominal action mapping with the true thrust drawn per episode (no scaling of the actions by the draw), asked for laps by thrust quartile, and asked for the waypoint baseline to be run on the weakest quartile before anything is tuned. **Nothing was tuned, retrained or changed in the simulator.** New code: `python/quadrace/baseline.py` (the milestone 8 baseline, built early at your request; it is the same controller the race tests always used, `GateChaser`, moved into the package) and `by_max_thrust_quartile` in the race evaluation's result (`evaluate_race`, printed by `evaluate.py` and `baseline.py`); 11 new tests in `tests/test_baseline.py`.

The four quartiles are the four equal quarters of the drawn thrust range, weakest first: at training width the thrust factor is 0.90 to 0.95, 0.95 to 1.00, 1.00 to 1.05 and 1.05 to 1.10 times nominal. 2,000 start-line episodes, fresh seed 60000, every episode with its own random physics, the same episodes for every controller. In brackets: the 95% interval (Wilson).

**The trained policies, laps by motor strength (training-width physics, everything randomized):**

| Seed | Weakest quarter (0.90 to 0.95) | 0.95 to 1.00 | 1.00 to 1.05 | Strongest (1.05 to 1.10) | All |
| --- | --- | --- | --- | --- | --- |
| 1 | **69.6%** (332/477) [65 to 74] | 98.0% (535/546) | 97.6% (452/463) | 96.7% (497/514) | 90.8% |
| 2 | **60.6%** (289/477) [56 to 65] | 96.2% (525/546) | 99.6% (461/463) | 98.2% (505/514) | 89.0% |
| 3 | **57.7%** (275/477) [53 to 62] | 96.2% (525/546) | 98.7% (457/463) | 97.7% (502/514) | 87.9% |

The weakest quarter is where the laps are lost, as before (the earlier quarters of 1,000 episodes gave 66% to 67%; this larger set gives 58% to 70%, so the seeds differ more than I wrote). The overall rates (87.9% to 90.8%) are a little below the seed 50000 exit-test numbers (89.5% to 90.9%), within the sampling noise of about 1 point each; seed 3 is the lowest, 2.9 points above the 85% bar.

At held-out width (1.5; quarters 0.85 to 0.925, ..., 1.075 to 1.15): weakest quarter 14.5%, 16.8%, 12.8% (seeds 1, 2, 3); the other three quarters 73%, 80% to 82% and 73% to 74%; all 61.4%, 61.7%, 60.2%. **So at 1.5 times the strongest motors do not rescue the policy either (about 73%): beyond the weak-motor effect, the wider mass, delay and other ranges cost it too**, which I did not separate.

**The waypoint baseline** (fixed speed, the nominal action mapping, it sees the same noisy observation and cannot know the drawn drone), same episodes. Laps by motor strength:

| Baseline speed | Mean lap (all draws) | Weakest quarter | Other three quarters | All | At 1.5 times: weakest quarter / all |
| --- | --- | --- | --- | --- | --- |
| 3 m/s | 26.2 s | 99.8% (476/477) | 99.6% to 99.8% | 99.7% | 68.1% / 67.5% (mostly the 30 s limit: a 3 m/s lap takes about 26 s and heavier or draggier draws take longer, plus 5.6% crashes, mostly at gate 7, and 3.7% stalls) |
| **4 m/s** | 20.5 s | **100%** (477/477) | 100% | 100% | 96.0% / 96.8% |
| **5 m/s** | 17.1 s | **100%** (477/477) | 100% | 100% | 99.0% / 99.3% |
| 6 m/s | 14.9 s | **96.6%** (461/477) | 100% | 99.2% | 72.1% / 90.6% |

With randomization off the baseline completes 200 of 200 laps at 3, 4, 5 and 6 m/s (24.5, 19.2, 16.0 and 14.0 s).

**What this shows (and does not).**

- **The weakest motors are flyable.** A simple controller at 4 to 5 m/s completes every lap in the weakest quarter at training width, and 96% to 99% of them at 1.5 times. So 5% to 10% weaker motors are not a hard physical limit of this drone on this track; the policies lose their laps in that quarter because they fly the track at 19 to 22 m/s (peak) near the thrust limit with no way to see how strong their motors are. Only at 6 m/s does the baseline itself start to lose weak-motor laps (96.6%; 72% at 1.5 times), which fits a speed-versus-thrust limit rather than a controller trick.
- **The policies are 2.6 to 3.7 times faster than the baseline** (mean lap 5.57 to 5.68 s against 14.9 s at 6 m/s, 17.1 s at 5 m/s, 20.5 s at 4 m/s). Which speed counts as "the baseline" for milestone 8's "at least 2 times faster" is not decided; at its fastest completing speed (6 m/s) the ratio is 2.6.
- **That is a speed-against-reliability trade, not a free fix.** The baseline's 100% is bought with a 20 s lap; I have not tested how fast a policy can fly the weakest quarter reliably. It also points at ways to tune later (a policy that keeps thrust margin; training that over-samples weak motors); none was tried.
- **Thrust-only randomization is off-distribution, so I do not use it.** I also ran the policies with only the thrust drawn (everything else off, which also removes drag entirely, since drag is off in the drone file and the training had it from 0 to 2 times 0.3 N s/m): weakest quarter 56%, 10% and 35% for seeds 1 to 3, second quarter 100%, 96% and 73%, and the two strongest quarters 100%. That is worse than with everything randomized and I did not look into why; I am recording it because it shows how tied the policies are to the training mix (with randomization off entirely they fly 200 of 200 laps). The baseline in the same runs is at 100% everywhere at every speed.

Files (not committed): `runs/m7_eval/thrust_quartiles.json` holds every number above.

## Follow-up 2 (2026-12-17): fine-tuned at 1.5 times the ranges

You asked for fine-tuning at wider ranges "and see how it works out". Each seed's policy was trained further with every range 1.5 times as wide (`randomization.scale=1.5`; settings in `docs/tuning-log.md`), about 27 minutes per seed. All three met the goal (85% laps and 80% of random starts at scale 1.5). **Scale 1.5 is therefore no longer held-out for these policies; I added scale 2.0 as the new held-out test** (mass, inertia, thrust and gates move 20% / 0.2 m, motor lag 40%, drag up to 4 times, delay up to 40 ms in whole 2 ms steps, noise 2 times). Nothing else was changed. "Old" below is the milestone 7 policy (trained at scale 1) and "wide" the same seed fine-tuned, each at its own best checkpoint (`runs/m7w_s*/`, not committed).

Evaluated on **1,000 fresh start-line episodes, seed 70000** (never used for training or for choosing a checkpoint; each run chose its best checkpoint by its own training-time evaluations), the same episodes for old and wide. About plus or minus 3 points on the all-episodes rates and 5 to 6 on a quarter (about 250 episodes).

**Laps completed (old to wide), seeds 1 / 2 / 3:**

| Physics width | Old | Wide | Waypoint baseline, 4 / 5 / 6 m/s |
| --- | --- | --- | --- |
| 0 (nominal) | 100% / 100% / 100% | 100% / 100% / 100% | 100% |
| 1 (training width of the old policies) | 90.3% / 88.4% / 86.6% | **95.5% / 94.7% / 96.0%** | 100% / 100% / 99.2% (seed 60000) |
| 1.5 (training width of the wide policies) | 60.1% / 59.4% / 59.7% | **86.5% / 84.9% / 85.7%** | 96.8% / 99.3% / 90.6% (seed 60000) |
| **2.0 (new held-out)** | 28.7% / 28.5% / 34.0% | **63.4% / 61.5% / 61.7%** | 84.8% / 85.7% / 72.4% |

**Weakest motor quarter (laps, old to wide):**

| Physics width | Quarter's thrust factor | Old | Wide |
| --- | --- | --- | --- |
| 1 | 0.90 to 0.95 | 65.6% / 61.7% / 55.3% | **83.8% / 82.6% / 86.2%** |
| 1.5 | 0.85 to 0.925 | 15.4% / 16.2% / 17.4% | **58.5% / 54.5% / 55.7%** |
| 2.0 | 0.80 to 0.90 | 2.0% / 2.0% / 1.2% | **26.9% / 22.9% / 22.1%** |

(Other quarters at scale 1: wide 96% to 100%. At 2.0 the baseline's weakest quarter is 84.6% at 4 m/s, 83.8% at 5 m/s and 51.8% at 6 m/s.)

**Mean lap time (s) over the laps that were completed, old to wide:**

| Physics width | Old | Wide |
| --- | --- | --- |
| 0 | 5.48 / 5.57 / 5.58 | 5.50 / 5.63 / 5.72 (plus 0.02, 0.06, 0.14) |
| 1 | 5.57 / 5.68 / 5.68 | 5.64 / 5.76 / 5.75 (plus 0.07, 0.08, 0.07) |
| 1.5 | 5.76 / 5.90 / 5.90 | 5.78 / 5.90 / 5.88 |
| 2.0 | 5.94 / 6.06 / 6.16 | 6.00 / 6.10 / 6.09 |

Random starts passing 3 gates in a row: scale 0 old 97.7% / 96.8% / 97.5%, wide 97.8% / 97.6% / 94.9%; scale 1 old 92.0% / 93.5% / 93.1%, wide 96.5% / 96.8% / 94.6%; 1.5 old 72% to 76%, wide 90%; 2.0 old 49% to 54%, wide 72% to 75%.

**What it shows.**

- **It works.** At the training width of the old policies laps rose 5 to 10 points (to 95% to 96%), at 1.5 from about 60% to about 86%, and at the new held-out 2.0 from about 30% to about 62%. Nominal laps stay at 100% on all seeds. The weak-motor quarter at scale 1 went from 55% to 66% to 83% to 86%.
- **The lap time did not come down; it went up a little**, about 0.07 s (1.3%) at scale 1 and 0.02 to 0.14 s at nominal, as I guessed earlier (a guess that was not tested until now). The best single laps are 0.05 to 0.1 s slower too (scale 1: 5.14, 5.22, 5.28 s against 5.08, 5.14, 5.20 s). At 1.5 and 2.0 the old and wide numbers are not like for like, because the old policies complete only the easier episodes; use the 0 and 1 rows for lap time. The policies are still about 3 times faster than the baseline (5.6 to 5.8 s against 17.1 s at 5 m/s).
- **The weakest motors are improved, not solved.** At scale 1 the weak quarter is at 83% to 86% laps against 100% for the baseline at 4 and 5 m/s, and the wide policies still fall to 55% to 59% there at 1.5 and 22% to 27% at 2.0. At 2.0 the baseline completes about 85% of laps at 4 and 5 m/s against the policies' 62%, so the baseline is still the more reliable controller there; it is 3 times slower.
- **Small loss on one nominal number:** seed 3's random starts at scale 0 fell from 97.5% to 94.9% (the others are unchanged). That is a little more than the roughly 1.7 points of noise between two such rates on 1,000 episodes, so probably real but small; I did not look into it.
- **I did not separate which wider range helped** (thrust, mass, delay, drag, noise or gate movement): all of them were widened together.
- The three fine-tuned checkpoints were not run through the exit test's seed 50000; their scale 1 numbers above are on seed 70000.

Files (not committed): `runs/m7_eval/wide_vs_old.json` holds every number; training logs `runs/m7w_s1.log` to `runs/m7w_s3.log`.

## What happened, including what did not work

1. **Zero-shot** (above): 14% to 35% laps at scale 1.
2. **Trial A (seed 1), the milestone 6 recipe unchanged** (entropy bonus 0.01, stage goal 90% laps and 85% of random starts passing 3 gates): reached 78% laps and 89% random starts after 10M steps, then swung between 70% and 88% laps over 19 evaluations (random starts 79.5% to 91.5%) and stopped itself as stalled (about 100M steps, 13 minutes). The action noise (its standard deviation) climbed steadily, 0.42 to 2.1, which I take to be the entropy bonus winning against noisy rewards. I did not run it to the end of its budget.
3. **Trial B (seed 1): entropy bonus back to the default 0.001** (nothing else changed except a 100M-step budget instead of 600M, so the learning rate decays to zero sooner). The noise fell instead (0.33 to 0.21) and the stage was met at update 400 (52M steps, 6.6 minutes): 91% laps and 91.5% random starts on the in-run evaluation. Applied unchanged to seeds 2 and 3: both met it on the first try (update 240 in 5.1 minutes, update 160 in 3.6 minutes).
4. **Stopped by the goal, not by the clock.** The goal is the same stricter bar as in earlier milestones (90% laps and a second condition, two evaluations in a row), so the in-run laps (90% to 91.5%) sit a little above the final 1,000-episode numbers (89.5% to 90.9%). The in-run evaluation uses the same 200 episodes every time and stops on the first two evaluations that clear the bar, which probably explains the small gap; I did not test that.
5. **Tests found three gaps** in the new Rust tests (see the next section); all three are closed.

Full training runs for this milestone: **4** (trial A, then B on three seeds). The handoff's limit of 10 applies when the exit test is not met.

## What was built

- **`python/quadrace/ref_sim.py`:** the NumPy reference first (as the project rule says): `randomized_params` (a drone with the drawn factors; passing a drag factor switches drag on), `policy_step_delayed` (the delayed command, with the controller and action mapping on the nominal drone), and `physics_substep(..., controller_params=...)`. **`tests/test_ref_sim_robustness.py`**, 14 tests: delay 0 equals the old step, delays of 5, 10, 15 and 20 substeps against hand-built loops, bad delays refused, only the named values scale, the controller does not know the inertia, max thrust is the real limit, extreme corners stay finite.
- **`crates/quadsim/src/randomize.rs` (new):** `Randomization` (the ranges, read from the config and already multiplied by `scale`, with validation), `Perturbation` (one episode's draw: factors, drag, delay in steps, a shift for each gate; `sample`, `apply`), `hover_action`, and the Box-Muller noise. 13 unit tests (nothing drawn when off and the random stream does not move, draws stay inside and fill their ranges, a zero range draws nothing for that quantity, `apply` scales the right values, noise mean and spread, bad configs refused...).
- **Edits:** `dynamics.rs` (`physics_substep_with_controller`: the controller step uses the nominal drone, everything else the real one; `physics_substep` is unchanged for everyone else), `race.rs` (the draw at reset, the delay and the moved gates in `step_race`, the noise in `observe`), `env.rs` (the episode's perturbation and the action history; the race settings are boxed in the `Task` enum because they grew), `lib.rs` (the `randomization:` section, `QuadSim.episode_physics()`), `batch.rs`. No unsafe, no new crate, nothing allocated while stepping (the shifts live in a fixed array of 32 gates). Speed is not worse: `cargo bench -p quadsim -- race_task_step` gives 0.63 million steps per second on 1 thread and 3.6 million on 16 (milestone 4: 0.46 and 1.6; the gap is run-to-run and machine-state noise that I did not chase, so the safe reading is only "no slowdown").
- **`QuadSim.episode_physics()`** returns the current episode's drawn factors, drag and delay (`[N, 6]`) and gate shifts (`[N, gates, 3]`), so Python can check what was drawn.
- **`tests/test_randomization.py` (24 tests):** off equals a file without the section bit for bit; the draws fill the training and held-out ranges and stay inside; every drone has its own draw; same seed same draws; 1 thread and 8 threads identical with many resets; **Rust against the NumPy reference to 1e-8 or better over 25 steps on drones with drawn physics and delay, at scale 1 and 1.5** (the reference is fed the physics the simulator reports); the noise spread and which values it touches; the visibility switch; bad configs; the evaluation and replay tools.
- **Rust tests:** 172 pass (143 before). New in `race.rs`: a moved gate is tested where it really is, along and across its pass direction; the progress reward measures to the moved gate; what the observation shows with the gates hidden and visible; noise only on the three groups and with the right spread (target and next gate); noise on `final_obs`; delay of 5 substeps, of exactly one step and of two steps; the real drone against the believed one; resets draw new physics and start the motors at that drone's hover thrust.
- **Tools:** `evaluate.py --set`, a "randomized physics at scale 1.5" note in its report (and `randomization_scale` in its result), `race_viz.py --set`, and `train.py`'s printed evaluation command now repeats `--set randomization.…` options.
- **Mutation check on the new Rust code:** 23 deliberate bugs (delay off by one substep, history overwritten, wrong gate-shift sign, progress ignoring the shift, controller knowing the real drone, noise on the wrong values, a one-sided draw, a range never reaching its upper end, the hover thrust from the wrong drone...). 20 were caught at once; **3 were not** (the boundary of the delay window, noise only on the first gate, the hover action built from the real thrust limit). I added a test for each and all 23 are now caught. Not mutated: the config parsing in `lib.rs` and the getter in `batch.rs`, which the Python tests cover.
- **Not committed** (in `runs/`): the checkpoints (`m7_s1_B`, `m7_s2_B`, `m7_s3_B`, and trial A's `m7_s1_A`), the evaluation files in `runs/m7_eval/`, and the Rerun replay `runs/renders/m7_split_s_randomized_seed1.rrd` (four drones, each with its own drawn physics, 12 s, all four pass 15 gates). The pre-physics replays are kept in `runs/renders/pre_milestone7/`.

## How to run it

```powershell
.venv\Scripts\Activate.ps1
# from a milestone 6 policy, 4 to 7 minutes; it stops itself when its goal is met (note the entropy bonus 0.001):
python -m quadrace.train --task configs\track_split_s.yaml --drone configs\drone_swift.yaml --run-name m7_s1_B --seed 1 `
  --init-from runs\m6_s1_B\checkpoint_000280.pt --stage-goal 0.90 --stage-random-goal 0.85 `
  --eval-every 40 --collapse-evals 5 --ent-coef 0.001 --set reset.start_line_fraction=0.2 --set randomization.scale=1.0 --total-timesteps 100000000
# the exit test: randomized physics (scale 1), then the held-out physics (scale 1.5)
python -m quadrace.evaluate --checkpoint <checkpoint> --task configs\track_split_s.yaml --drone configs\drone_swift.yaml --seed 50000 --episodes 1000 --set randomization.scale=1.0
python -m quadrace.evaluate --checkpoint <checkpoint> --task configs\track_split_s.yaml --drone configs\drone_swift.yaml --seed 50000 --episodes 1000 --set randomization.scale=1.5
# watch four drones, each with its own physics
python -m quadrace.race_viz --checkpoint <checkpoint> --task configs\track_split_s.yaml --drone configs\drone_swift.yaml --set randomization.scale=1.0 --drones 4 --seconds 12 --rerun
```

## How the Rust code works (for explaining it)

- At the start of an episode `Perturbation::sample` draws a handful of random numbers (in a fixed order, and nothing for a range of 0, so with randomization off the random stream is untouched). The result is stored in the environment.
- `Perturbation::apply` turns the nominal drone into this episode's real drone (`DroneParams` with mass, inertia, thrust limit, motor lag and drag changed). It is cheap and is built at each step.
- `step_race` flies 10 physics steps per policy step. For step `k` it picks which command to use (this action, the previous one's or the one before) from the delay, and calls `physics_substep_with_controller(real drone, nominal drone, ...)`: the real drone moves, but the rate controller computes its torque from the nominal one, which is the "the controller does not know" rule.
- A gate that has moved by `s` is tested by moving the drone's path by `-s` and asking the unchanged gate (`track.event`). That one line is why the crossing rules did not have to change.
- The observation is built from the nominal gates (or the moved ones if `gates_visible`), then noise is added to the velocity, rates and corners.

## Choices worth knowing

1. **The ranges are the handoff's**, not measured from a real drone. Whether real motors are 10% off, real delays 0 to 20 ms or real gate errors 10 cm is not checked here.
2. **The delay range is the handoff's 20 ms, but the Swift paper reports a sensorimotor latency of about 40 ms.** A 40 ms delay is supported by the simulator but was not trained: flown zero-shot it drops the laps to 68% to 75% (table above).
3. **The thrust semantics (point 1 above) decide the result, and you confirmed them on 2026-12-17:** keep the nominal action mapping, with the true thrust drawn per episode, and do not scale the actions by the draw. If the action scale had followed the drawn thrust, the policy would never ask for what the motors cannot give and the failures would likely mostly go away; that reading was not tested and is not planned.
4. **Which checkpoint.** The last checkpoint of each run (the stage's final evaluation, goal met): seed 1 update 400, seed 2 update 240, seed 3 update 160. In-run best-by-score checkpoints were earlier ones on seeds 1 and 2 (updates 280 and 120; seed 3's best is its final) and were not used.
5. **Entropy bonus 0.001** (the PPO default), reverting milestone 6's 0.01. Logged in `docs/tuning-log.md`.
6. **Gate numbers** on this page count from 1; logs and `crashes_by_gate` count from 0.

## Not verified, or not done

- **The gate shift is tested with a map error only.** `gates_visible: true` has unit tests but was never trained or evaluated end to end. With the policy blind to 0.1 m shifts on a 0.575 m window, the shift was not what broke laps, so a run with visible gates would probably change little, but I did not run it.
- **The 85% bar is cleared by 4.5 to 5.9 points on 1,000 episodes** (about one point of sampling noise each). A different random draw could move it by about a point, not by five; the seed 30000 numbers on 200 episodes (88% to 89%) are closer to the line.
- **The failures at 1.5 times the range** (including the light-mass quarter, and the strongest-motor quarter at 73%) were described, not explained. **Seeds 2 and 3 lose more to a 30 ms delay** (89% to 90%) than seed 1 (98%); not investigated.
- **Why entropy 0.01 worked at milestone 6 and not here** is a guess (noise growth against noisy rewards); I tried one other value.
- **A policy trained at 1.5 times, or with a longer delay, was not tried.** The held-out figure is zero-shot, as the handoff intends.
- **The real drone's values** (inertia, arm length, rate limits) are still the approximate ones; randomizing mass and thrust around them does not make them right.
- **Milestone 8** (baseline comparison, videos) is not started.
