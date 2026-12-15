# Milestone 6: the Split-S track

> **Milestone 6 is done locally: on three training seeds, the policy completes a lap of the Swift paper's Split-S track from the start line in 200 of 200 evaluation episodes (the requirement is 90%), in 5.40 to 5.70 s, and passes 3 gates in a row from 94.2% to 96.5% of 1,000 random starts.** Each seed needed 2 to 4.5 minutes of training, starting from its own figure-8 policy. The commits are not pushed yet, so CI has not run on them. See `docs/STATUS.md`.

Exit test (handoff section 10): at least 90% lap completion with nominal physics on the Split-S. The handoff suggests trying to fine-tune the figure-8 policy first; that is what worked.

![The Split-S track from above, with a trained policy's path coloured by speed](images/split_s_top_down.png)

*Seed 1's policy, deterministic, one lap from the exact start line (the red dot): 7 gates, 5.4 s, up to 20 m/s. Gates 4 and 5 are the stacked pair at the bottom left; their labels overlap because they have the same x and y.*

![Side view of the Split-S: altitude over a lap, and the path through the stacked gates](images/split_s_side_view.png)

*The same lap from the side. Left: altitude over time, with each gate's pass marked. Right: the Split-S itself. The drone passes gate 4 at 3.4 m heading in the -x direction, curls about 0.6 m beyond it while slowing to about 5 m/s, and comes back through gate 5 at 1.4 m heading +x. Grey is the gate frames; the two frames overlap by 7 cm (see "Choices worth knowing").*

## Results

All numbers are from fresh evaluations on a seed the training never used (30000), with the deterministic policy, the Swift drone and nominal physics: 200 start-line episodes (the start moved by up to 0.1 m), 200 more from the exact start, and 1,000 random-start episodes. A lap is all 7 gates in order and then gate 1 again; an episode lasts 30 s, about 5 laps.

| Seed | Laps from the start line | Exact start | Lap time (best / mean) | Peak speed | 3 gates in a row from random starts | Random starts surviving 30 s | Training to the goal |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | **200 / 200** | 200 / 200 | 5.40 / 5.40 s | 20.1 m/s | 94.2% | 93.9% | 36.7M steps, 4.4 min |
| 2 | **200 / 200** | 200 / 200 | 5.70 / 5.71 s | 20.9 m/s | 96.3% | 96.0% | 31.5M steps, 4.3 min |
| 3 | **200 / 200** | 200 / 200 | 5.54 / 5.54 s | 19.7 m/s | 96.5% | 96.3% | 15.7M steps, 2.0 min |

Where the random starts fail (crashes out of 1,000, gate numbers counted from 1): seed 1: 61 (gate 2: 29, gate 5: 19, gate 4: 6, gate 6: 4, gate 7: 2, gate 1: 1); seed 2: 40 (gate 5: 12, gate 2: 7, gate 7: 7, gate 1: 6, gate 4: 5, gate 6: 3); seed 3: 37 (gate 5: 24, gate 4: 7, gate 1: 2, gate 6: 2, gate 7: 2). **Gate 5, the lower gate of the Split-S pair, is the most common place on seeds 2 and 3**, where the drone comes out of the half-loop.

**Checked independently.** For each seed I rolled out six drones from the start line, recorded the true positions at 50 Hz and recounted the gate passes with the NumPy implementation of the rules from the test suite (written differently from the Rust code). The counts agreed exactly (38, 36 and 37 passes in 30 s, with no frame hits or missed gates). Distance of each pass from the gate's centre line, against the 0.575 m limit (the window is `h - r = 0.725 - 0.15`):

| Seed | Passes | Median | Worst | Worst gate |
| --- | --- | --- | --- | --- |
| 1 | 228 | 0.197 m | **0.545 m** | gate 5 (0.54 m; the other gates are at most 0.42 m) |
| 2 | 216 | 0.093 m | 0.149 m | gate 3 (0.15 m) |
| 3 | 222 | 0.203 m | 0.300 m | gates 1, 5 and 6 (0.30 m) |

**Seed 1 passes gate 5 with only 3 cm to spare**; seeds 2 and 3 have much more room. The lowest altitude over 30 s was 0.37, 0.47 and 0.55 m (ground limit 0.1 m). On seed 1 the drone dips to about 0.4 m between gates 2 and 3, below the 1.05 m of the gates, to carry speed through the turn (side view above); none of the three hugs the floor.

## What this does and does not show

- **The start line is one lap.** The drone starts at rest with at most 0.1 m of noise, so 200 of 200 is close to one lap flown 200 times (the exact start gives the same). The informative numbers are the random starts and the tests below. Random starts count 3 gates in a row, not laps; "surviving 30 s" (about 5 laps without a crash) is the closer stand-in.
- **Added action noise** (a stand-in for milestone 7: Gaussian noise on every action, start-line laps of 200 | random starts passing 3 gates of 400):

  | Noise | Seed 1 | Seed 2 | Seed 3 |
  | --- | --- | --- | --- |
  | 0.0 | 100% / 94% | 100% / 97% | 100% / 96% |
  | 0.1 | 96% / 96% | 99% / 97% | 100% / 95% |
  | 0.2 | 100% / 96% | 95% / 96% | 100% / 95% |
  | 0.3 | 97% / 93% | 75% / 90% | 92% / 91% |
  | 0.5 | 60% / 82% | 23% / 61% | 40% / 70% |

  The Split-S policies are sturdier than the figure-8 ones at 1.0x (at noise 0.3 those had 88%, 55% and 89% laps), which fits the wider gates. Seed 2 is again the weakest.
- **If the real gates are smaller than 1.45 m.** The gate size is the authors' code default, not a number from the paper. The trained policies, flown without any retraining at smaller openings (laps | random starts):

  | Opening | Seed 1 | Seed 2 | Seed 3 |
  | --- | --- | --- | --- |
  | 1.45 m (as trained) | 100% / 94% | 100% / 96% | 100% / 96% |
  | 1.2 m | 100% / 86% | 100% / 88% | 100% / 92% |
  | 1.0 m | 100% / 46% | 100% / 54% | 100% / 64% |

  Start-line laps stay at 100% even at 1.0 m, which shows again how little that number says; the random starts fall off. Fine-tuning at the smaller size was not tried here (the figure-8 policies reached about 92% at 1.0 m only with a curriculum and a stricter recipe).

## What happened, including what did not work

1. **Run A (seed 1, no at-rest starts in training) broke at the start line.** From the figure-8 policy it reached 96.5% laps and 81.5% random starts at update 120 and 100% and 92.5% at update 160. Then at updates 200 and 240 every one of the 200 start-line episodes ended in a frame hit at gate 1, while random starts stayed at 93.5% to 94%. The training starts never began at rest before gate 1, so the drone's one start-line trajectory was luck, and it flipped. I stopped the run at update 240 so that it could not "pass" by luck on a later evaluation.
2. **The fix, built in milestone 5 and not needed then:** `reset.start_line_fraction` mixes at-rest starts before gate 1 into training. With 0.2 (20% of training episodes), run B met the stage on seed 1 in 280 updates. Its start-line laps still swung (26% at update 200, 100% at 240 and 280), as in milestone 5, so the stage needs both parts of the goal on two evaluations in a row.
3. **Applied unchanged to seeds 2 and 3**, each from its own figure-8 policy at 1.0x: both met the stage on the first try (seed 2 at update 240, seed 3 at update 120).
4. **The evaluation had to change with it.** If training mixes in at-rest starts, the evaluation's "random starts" would include them too and no longer mean the same thing. `evaluate_race` now always uses the handoff's plain starts for the random-start number; a test fails without the line.
5. **A trap found while checking the results:** the "evaluate it with" command that `train.py` prints left out `--drone`, so it would have scored a Split-S policy on the figure-8 drone (`evaluate.py` defaults to `configs/drone.yaml`). It now names the drone when it is not the default; two tests, one of which fails without the change.
6. **How fast it was learned.** From the figure-8 policy, the drone was already passing the stacked pair at update 80 (about 10M steps, 1.5 minutes). I did not test why; a plausible reason is that the figure-8 policy had learned to fly through 1.0 m gates and the Split-S gates are 1.45 m, but that is a guess.

Runs of full training so far for the handoff's limit of 10: **4** (seed 1: A and B; seeds 2 and 3: one each).

## What was built

- **`configs/drone_swift.yaml`:** the Swift drone: mass 0.87 kg and 8.75 N per motor (35 N / 4) from the Swift paper, motor time constant 0.0391 s from the Agilicious paper (a neighbouring build); everything with no public source (inertia, arm length, yaw torque coefficient, rate limits, rate gains, drag) stays at `drone.yaml`'s approximate values and is labelled so in the file.
- **`configs/track_split_s.yaml`:** the 7 gates copied unchanged from the authors' `track.yaml` (Zenodo record 7955278, licence CC BY 4.0, attribution in the file), opening 1.45 m and frame width 0.3 m from the authors' `gate.py` defaults, opening scale capped at 1.0.
- **`tests/test_split_s_track.py` (17 tests):** the track against the handoff's cross-check list and (when present) the original file, the yaws, the stacked pair and the 7 cm frame overlap, the drone's sourced and unsourced values, Rust against NumPy on the Swift drone to 1e-9, hover holding altitude, and a hand-written chaser flying a lap. Plus 1 test for the evaluation change and 2 for the hint.
- **Code:** two small changes (`evaluate.py`, `train.py`), both above. No Rust change, no physics change. **Tests: 325 Python tests pass** (305 before; 20 more); the Rust tests were not re-run, since no Rust code changed (143 on 2026-12-03).
- **Not committed** (in `runs/logs/`): the scripts for the final evaluation, the independent recount, the noise and gate-size checks, and the side-view picture.

## How to run it

```powershell
.venv\Scripts\Activate.ps1
# from a figure-8 1.0x policy (milestone 5), about 2 to 5 minutes; it stops itself when its goal is met:
python -m quadrace.train --task configs\track_split_s.yaml --drone configs\drone_swift.yaml --run-name s1_split_s --seed 1 `
  --init-from runs\m5_s1_x1.0_E3\checkpoint_000400.pt --stage-goal 0.90 --stage-random-goal 0.90 `
  --eval-every 40 --collapse-evals 5 --ent-coef 0.01 --set reset.start_line_fraction=0.2 --total-timesteps 100000000
# the last checkpoint is the one to keep; train.py prints it and the evaluation command (with --drone)
python -m quadrace.evaluate --checkpoint <checkpoint> --task configs\track_split_s.yaml --drone configs\drone_swift.yaml --seed 30000
python -m quadrace.evaluate --checkpoint <checkpoint> --task configs\track_split_s.yaml --drone configs\drone_swift.yaml --seed 30000 --start random_gate --episodes 1000
python -m quadrace.race_viz --checkpoint <checkpoint> --task configs\track_split_s.yaml --drone configs\drone_swift.yaml --drones 1 --seconds 6 --start-noise 0 --rerun
```

## Choices worth knowing

1. **The drone's values** (decided by you on 2026-12-15): sourced values are in `drone_swift.yaml`; the ones with no public source stay approximate and labelled. So the claim is "Swift's track, mass, thrust and gate size, with approximate dynamics", not "Swift's drone". Lap times are therefore not comparable with Swift's, and I found no Swift lap time in the paper text I read.
2. **Gate size is a code default** (1.45 m opening, 0.3 m frame, the authors' `gate.py`), not a number the paper states. "Opening" is the full inner side, `h = 0.725 m`; the drone's centre must pass within 0.575 m of the centre line.
3. **I did not follow the handoff's cap literally.** It says to cap the curriculum scale "so the frames of gates 4 and 5 never overlap". With the authors' sizes the frames already overlap by 7 cm at scale 1.0 (0.725 + 0.3 = 1.025 m each, against a gap of 1.98 m); clearing them would need a scale of 0.95, a smaller gate than the real track's. I capped the scale at 1.0 (never widened). The openings themselves do not overlap (their edges are 0.53 m apart), so one crossing cannot pass both gates; a test pins this. Say if you would rather have the literal rule.
4. **No curriculum.** The policy trains at the real size from the start, because it begins from a policy that already flies 1.0 m gates.
5. **The start line is in the air.** As in the handoff, the drone starts at rest 3 m before gate 1 along its pass direction, at that gate's height (3.68 m); the real drones took off from a podium.
6. **The bar is again stricter than the handoff's**: the stage needed 90% laps (the handoff's) and 90% of random starts passing 3 gates (mine), on two evaluations in a row. The exit test is the laps.
7. **The entropy bonus 0.01 was not tuned**: it is the value that worked for milestone 5's 1.5x stage, and it worked here on the first run.
8. **Which checkpoint.** The checkpoint at the stage's last evaluation (goal met): seed 1 update 280, seed 2 update 240, seed 3 update 120. On seed 1 the in-run best by score was update 200 (93.5% random starts), but its start-line laps were only 26% there, so it is not a better policy; on seed 2 updates 200 (96%) and 240 (95%) are equivalent.
9. **Gate numbers** on this page count from 1 (gate 1 is the first in the file). The training logs, `evals.jsonl` and the evaluation's "crashes by gate" count from 0.

## Not verified, or not done

- **CI on these commits** has not run (not pushed).
- **The real gate sizes and the drone's collision size** are unknown (code defaults and the handoff's 0.15 m sphere); if the drone's footprint is bigger than that sphere, the windows are narrower, and seed 1's gate 5 pass (3 cm of margin) would fail.
- **Drag, delay, noise, randomized physics and the baseline** are milestones 7 and 8; the added-action-noise table is only a stand-in.
- **Why seed 1 passes gate 5 so close to the edge** while seed 2 is centred was not investigated.
- **The Swift paper's Extended Data table contents** (network parameters and lap-time metrics) were not seen, so no lap-time comparison is made.
