# Milestone 8: results, plots, videos, README

> **Milestone 8 is done.** The README shows the results over 3 seeds, the measured benchmark number and the CI badge, and `docs/writeup.md` is the write-up the handoff asks for. The two videos and the Rerun recording are GIFs and an `.rrd` file, kept out of git (`CLAUDE.md`) and hosted as assets of the GitHub release `milestone-8` (your decision, 2026-12-17); the README embeds the GIFs from there and keeps a still frame of each in `docs/images/`. The release was published on 2026-12-17 and the exit test is met.

## What was built

| Piece | File | What it does |
| --- | --- | --- |
| One results command | `python/quadrace/results.py`, `configs/results.yaml` | Flies every policy and the baseline on a fresh seed (80000) and writes every number in the README as JSON and Markdown tables. The spec file names the checkpoints, the conditions and the bars, so nothing is typed by hand. |
| Plots | `python/quadrace/plots.py` | Five figures from the results file, the training logs and the benchmark record. |
| Training-progress video, lap video, Rerun recording | `python/quadrace/replay_progress.py` | Eight snapshots (untrained network, figure-8 policy, three Split-S checkpoints, the randomized policy, the fine-tuned policy, the baseline) each flown once from the evaluation start; plus the final lap seen from above and the side; plus a `.rrd` of that lap. |
| 3D replay clips | `python/quadrace/replay_3d.py`, `replay_3d:` in `configs/results.yaml` | The final policy of seed 1 on each track, flown once from the start line and drawn in 3D with matplotlib: gates as frames (orange for the one being flown at), the trail coloured by speed with its shadow on the ground, the drone four times its size, a camera that swings around the track. The Split-S clip is one lap (5.52 s) and the figure-8 clip two (3.44 s and 3.38 s). They are the README's top images. Rerun cannot write frames from a script, so these are not Rerun captures; the Rerun replay is still `final_lap.rrd`. Added after the milestone's exit test, for the README rewrite. |
| Benchmark | `crates/quadsim/benches/step.rs` | The race benchmark now runs at 1, 2, 4, 8 and 16 threads (it had 1 and 16). |
| Write-up | `docs/writeup.md` | The dynamics, the reward, how it was trained, what failed and what fixed it, what is approximate. |

50 new tests (`test_results.py` 20, `test_plots.py` 14, `test_replay_progress.py` 16) cover the table maths, the figure data (including stitching a training curve across stages and skipping the "stop" record at the end of each log), the video code (including a fake rollout, the status text, GIF writing) and the spec checks. The 3D clips added 12 more (`test_replay_3d.py`: finding the laps, cutting the clip, drawing a gate, the camera, writing a GIF, the spec).

## How to run it

```powershell
python -m quadrace.results --out runs/m8/results.json --markdown runs/m8/results.md   # about 5 minutes; --from-json PATH rebuilds the tables without flying
python -m quadrace.plots                                                              # the five figures, to runs/m8/figs
python -m quadrace.replay_progress --out runs/m8/video                                # GIFs (MP4 if ffmpeg is installed), the lap video and final_lap.rrd; about 2 minutes
python -m quadrace.replay_3d --out runs/m8/video3d                                    # the two 3D clips for the README (split_s_3d.gif, figure8_3d.gif); about 40 seconds
cargo bench -p quadsim                                                                # the simulator benchmark
```

## Results

All numbers come from one command on one evaluation seed (80000, never used for training or for choosing a checkpoint), 200 episodes for nominal physics and 1,000 for randomized physics. Every policy flies deterministically (the mean action). The start position is moved by up to 0.1 m so the episodes are not all the same lap. A lap is the eight passes: all seven gates, then gate 1 again. About plus or minus 3 points of sampling noise on a rate near 90%.

**Lap completion, seeds 1 / 2 / 3** (the handoff's bars: 95% on the figure-8, 90% on the Split-S, 85% with randomized physics):

| Policies | Physics | Laps | Bar |
| --- | --- | --- | --- |
| Figure-8 | nominal | 100% / 100% / 100% | 95% |
| Split-S, trained at the handoff's ranges | nominal | 100% / 100% / 100% | 90% |
| | randomized (the handoff's ranges) | 89.7% / 89.0% / 87.7% | 85% |
| | held-out, every range 1.5 times as wide | 59.9% / 63.3% / 61.8% | reported |
| Split-S, fine-tuned at 1.5 times the ranges (my extension) | nominal | 100% / 100% / 100% | 90% |
| | randomized (the handoff's ranges) | 95.7% / 95.3% / 94.9% | 85% |
| | 1.5 times (its training width) | 85.6% / 87.3% / 84.4% | reported |
| | held-out, 2.0 times | 61.6% / 61.8% / 60.6% | reported |

**Lap time, mean over completed laps in seconds (best in brackets), seeds 1 / 2 / 3:** figure-8 3.43 (3.42), 3.45 (3.44), 3.42 (3.40). Split-S nominal 5.48 (5.46), 5.57 (5.56), 5.58 (5.58) for the handoff-range policies and 5.50, 5.63, 5.72 for the fine-tuned ones. With randomized physics 5.57 to 5.69 (best 5.06 to 5.20) and 5.64 to 5.76 (best 5.14 to 5.30). **Peak speed**, mean over the episodes: 19.5 to 20.4 m/s on the figure-8 and 19.7 to 21.1 m/s on the Split-S at nominal physics (about 1 to 1.5 m/s less with randomized physics, 16 to 17 m/s at 2.0 times the ranges).

**The baseline and the "at least 2 times faster" target.** The handoff says "the waypoint baseline at a fixed low speed" and does not give the speed. I fixed 4 m/s before looking at any result and also flew the baseline at 3, 5, 6, 7, 8, 9, 10 and 12 m/s on every condition. The ratio is the mean policy lap time over the baseline's:

| Track and physics | Against 4 m/s | Against the fastest speed that still completes 95% of laps |
| --- | --- | --- |
| Figure-8, nominal | 3.7 times | 2.5 times (6 m/s; at 7 m/s and above it never finishes a lap) |
| Split-S, nominal | 3.5 times | **2.1 times** (8 m/s, 11.4 s a lap; at 9 m/s 93%, at 10 m/s none) |
| Split-S, randomized | 3.6 times | 2.6 times (6 m/s) |
| Split-S, 1.5 times the ranges | 3.6 times | 3.0 times (5 m/s) |
| Split-S, 2.0 times the ranges | 3.6 times | no speed reaches 95% (the best is 87% at 5 m/s) |

Both readings clear the target. The first is the handoff's literal reading and the second is the strongest baseline I can make from this one controller; on the nominal Split-S the margin over the strong baseline is only 2.1 times, so I report both.

**Where episodes ended** (all three seeds together; the handoff asks for crashes by gate). An episode lasts 30 s and a policy keeps flying laps after its first, so this is not the lap failure rate: a crash on lap 4 counts here and the lap was still completed. With nominal physics no episode of any policy crashed in 30 s. With randomized physics, 22% of the handoff-range policies' episodes ended in a crash within 30 s (76% of those a frame hit, 22% the ground, 1% a missed gate), most often heading for gate 3 (38% of the crashes). For the fine-tuned policies it was 14%, most often heading for gate 6 (42%). Gates are numbered from 1, as in the videos. The full table is in `runs/m8/results.md`.

**Weak motors.** Split by the drawn motor strength, the weakest quarter of episodes (thrust 0.90 to 0.95 of nominal) is where the handoff-range policies lose their laps: pooled over the three seeds and 3,000 episodes, 62% of laps in that quarter against 97% to 99% in the other three. The fine-tuned policies reach 84% in the weakest quarter and 98% to 100% in the others. The baseline at 4 m/s flies that quarter in every lap, but with 3.5 times the lap time. At 2.0 times the ranges the weakest quarter falls to 3% (handoff-range policies), 23% (fine-tuned) and 87% (baseline).

![Laps completed by physics width](images/results_laps.png)
![Mean lap time against the baseline](images/results_lap_time.png)
![Laps by motor strength](images/results_weak_motors.png)
![Lap completion over the whole training history](images/results_training.png)

## The benchmark

One "env step" is one 50 Hz policy step, which is ten 500 Hz physics steps of one drone. Release build, one laptop (Intel i5-13450HX, 10 cores, 16 threads), on mains power, the machine idle. A single run moved by 20% or more from run to run (for example the physics benchmark gave 0.82, 0.64 and 0.63 million steps per second on 1 thread), so the headline is the **median of three runs**; all six runs are in `runs/m8/benchmark.json` (not committed).

| Threads | Physics only (16,384 drones) | Full racing task (2,048 drones: gates, observations, reward, resets) |
| --- | --- | --- |
| 1 | 0.64 million steps/s | 0.60 million steps/s |
| 2 | 1.20 million | 0.92 million |
| 4 | 2.47 million | 1.57 million |
| 8 | 3.95 million | 2.55 million |
| 16 | **4.85 million** | **2.75 million** |

- **Target: at least 1 million env steps per second.** Met from 2 threads for physics alone and from 4 threads for the full racing task. On one thread neither reaches it.
- **Training throughput target: at least 100,000 env steps per second.** One clean 15-million-step Split-S run with randomized physics (2,048 environments, the network on the RTX 4050, the simulator on 16 CPU threads, nothing else running) trained at **216,661 steps per second** end to end (median update 223,777). The three fine-tunes in follow-up 2 logged only about 56,000 because they ran at the same time and shared the machine; that is a property of how I ran them, not of the code.
- The earlier README number for the racing task (1.6 million on 16 threads) came from one run at milestone 4. Today's three runs gave 2.5 to 2.9 million; I did not investigate why.

![Simulator throughput by thread count](images/results_benchmark.png)

## The videos

`python -m quadrace.replay_progress` writes three things to `runs/m8/video/`:

- **`training_progress`**: a 2 by 4 grid, top-down, with the gates drawn, a real-time clock and the result in each panel ("LAP COMPLETED: 5.40 s" in green, "ENDED: frame hit at gate 6" in red). Left to right, top to bottom: an untrained network (leaves the area), the figure-8 policy that has never seen this track (altitude loss at gate 3), three checkpoints of the first Split-S training (5 million, 16 million and 37 million steps), the randomized-physics policy, the fine-tuned policy, and the waypoint baseline at 8 m/s (11.4 s). The checkpoints are the first seed's own history. All flights start from the evaluation start with no start noise.
- **`final_lap`**: the fine-tuned policy's lap from above and from the side, coloured by speed, with a clock and the speed.
- **`final_lap.rrd`**: the same lap as an interactive Rerun recording (`rerun runs/m8/video/final_lap.rrd`).

![The training-progress video, last frame](images/training_progress_last_frame.png)
![The final lap, last frame](images/final_lap_last_frame.png)

ffmpeg is not installed, so the videos are GIFs (about 2 to 3 MB each). The code uses ffmpeg and writes MP4 when it finds one. The counter in the lap video says "gate passes" and runs one second past the lap, so it reads 9 at the end (a lap is 8 passes: seven gates and then gate 1 again).

## Choices worth knowing

1. **Every README number comes from `configs/results.yaml` and one command.** The table in the README is the output of that command, copied. If a policy or a condition changes, one file changes and the numbers are made again.
2. **A fresh evaluation seed (80000)** for the whole milestone, different from the evaluation seeds of the earlier pages (60000 and 70000 among them), and not used to choose any checkpoint.
3. **Held-out means two different things, and the page says which.** For policies trained at the handoff's ranges it is 1.5 times the ranges (the handoff's definition). The fine-tuned policies were trained at 1.5 times, so their held-out test is 2.0 times, the widest the 40 ms delay history supports. That is 1.33 times their training width, not 1.5.
4. **The baseline speed is not hidden.** The handoff's "fixed low speed" has no number; both readings of the 2 times target are shown above, and every speed is in the results.
5. **The figure colours** use three validated, colour-blind-separated hues (blue, orange, aqua) and every figure prints its numbers or uses direct labels, because orange and aqua on white give a contrast warning from the palette check.
6. **The benchmark figure uses the median of three runs** rather than the best, because the best single run would flatter the code and a laptop's speed drifts.
7. **Still frames are committed, videos are not.** The two still PNGs are figures like the others and the README's fallback; the GIFs and the `.rrd` stay out of git, as `CLAUDE.md` says, and are release assets.

## What is approximate or not proven

The full list is in `docs/writeup.md`. The ones that change how to read this page: the drone's inertia, arm length, torque coefficient, rate limits and gains are approximate; the randomization ranges are the handoff's, not measured; the policies have never been flown anywhere but this simulator; and all results are one laptop, one evaluation seed per table.

## Open questions

1. **Decided and done 2026-12-17: the videos and the Rerun recording live as assets of a GitHub release, `milestone-8`** (tag on `ea7249b`; the asset URLs return 200 and both GIFs render in the README). The README links and embeds them from there. The interactive replay is the `.rrd` file (download and `rerun final_lap.rrd`); I did not test Rerun's web viewer with a link to the asset, and GitHub's asset hosting may block it.
2. **Install ffmpeg for MP4?** The smallest build (`Gyan.FFmpeg.Essentials`, a portable zip from GitHub, no admin rights) is 109.5 MB, over the 100 MB ask-first threshold. GIFs work without it.
3. **Which baseline speed is "the baseline"?** I report 4 m/s (3.5 times) and the strongest reliable speed (2.1 times).
4. **Publish the nine final checkpoints?** They are about 1.8 MB each, but `CLAUDE.md` says not to commit checkpoints. A release attachment would let others reproduce the table.
5. **Still open from earlier:** the handoff sentence update (version 1.2 to 1.3), the gate-frame overlap rule, action clipping, the 0.1 m start noise, and the Rerun replay with the drones spread apart.
