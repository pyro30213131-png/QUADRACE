# STATUS

Last updated: 2026-12-15.

## Current milestone

**Milestone 5 (full lap, curriculum to 1.0x): done, pushed on 2026-12-15, CI green (run #9: `windows-latest` 351 s, `ubuntu-latest` 237 s).** The exit test is met on three training seeds. Milestones 0 to 4 are done with CI green (run #7 for milestone 4). Milestone 6 (Split-S) has not been started, per the session protocol; it waits for the owner's go.

Milestone 5 exit test (handoff section 10): at least 95% lap completion with nominal physics, on the figure-8 at 1.0x openings, on 3 seeds. The curriculum is 2.0x, then 1.5x, then 1.0x.

| Part | State |
| --- | --- |
| Stage tooling: `--opening-scale`, `--init-from`, `curriculum.py` (`StageEvaluator`: laps and random starts, best evaluation, stall, collapse and NaN stops), `--set`, `--log-std-max`, `start_line_fraction` | **Done.** 5 more Rust tests and 62 more Python tests. |
| 2.0x stage | **Done in milestone 4** (200/200 laps; random starts 93.5%, 92.5%, 96.5%). |
| 1.5x stage, strict rule (laps and 90% of random starts) | **Met on all 3 seeds.** Fresh seed: laps 200/200 each; random starts 93.3%, 96.1%, 94.9% (1,000 episodes). Entropy bonus 0.01. |
| 1.0x stage, strict rule (95% laps and 90% of random starts) | **Met on all 3 seeds.** Fresh seed: laps 200/200 each (3.40 to 3.45 s, up to 20.4 m/s); random starts 92.2%, 91.9%, 91.7%. Entropy bonus 0.003. Checked independently with NumPy on true positions: worst pass 0.18, 0.33, 0.30 m from the centre line (limit 0.35). |
| Exit test | **Met.** 200 of 200 laps at 1.0x on every seed (need 95%), and my stricter bar (90% of random starts) too. |
| CI green on these commits (handoff rule 9) | **Yes.** Pushed 2026-12-15 (`eb39842..24114d2`); run #9 green on both systems. |

The first round, following the handoff literally (a stage ends when start-line laps reach the goal), passed in minutes but left random starts at 62% to 68% (seed 1) and 63% to 85% (seeds 2 and 3), so I added the random-start requirement and found the entropy-bonus recipe; the whole story, with the runs that failed, is in `docs/milestone-5.md` and `docs/tuning-log.md`.

Milestone 4 stays done (CI run #7 green on `windows-latest` 220 s and `ubuntu-latest` 236 s), and so does milestone 3.

## Owner actions (what only you can do)

1. **Nothing pending on the push.** The milestone 5 commits are on GitHub and CI is green. The commit that records this STATUS update is local until you say push.
2. **Approve one sentence for the handoff** (the reading of "opening 1.0 m" is now backed by evidence, 2026-12-15): the Swift authors' own code (`gate.py`, Zenodo record 7955278) builds a gate with its corners at `size / 2` from the centre, `size = 1.45`, and a 0.3 m border outside that. So "opening" is the full inner side and `h = opening / 2`, as I implemented (`h = 0.5 m` at 1.0x). The handoff defines `h` as half the opening, so nothing changes in the code. If you agree, I would add this sentence to the figure-8 gate line of `AGENT_HANDOFF.md` and bump it to 1.3: "Opening is the full inner side length of the square, so `h = opening / 2`." I have not edited the handoff. (If it had meant `h = 1.0 m`, the gates would be twice as wide, i.e. easier than what was tested.)
3. **Look at it.** `.venv\Scripts\rerun.exe runs\renders\m5_strict_1.0x.rrd` opens the Rerun replay of seed 1 at 1.0x (the files are in `runs\renders\`). Say go when you want milestone 6.
4. **Note on the commit identity.** Commits carry your existing git identity (`git config user.name` and `user.email`). The repo is public (GitHub's API answered without a login), so that name and the commit email are visible to everyone. If you want a different email, tell me before more commits pile up: changing the commits already pushed means another history rewrite and force-push.

## Last test results

Measured on 2026-12-03 on this machine (Rust 1.100.0, Python 3.12.10, NumPy 2.5.4):

| Check | Result |
| --- | --- |
| `pytest -q` | 305 passed in 141 s (12 setup, 31 reference simulator, 23 parity, 5 determinism, 52 PPO, 24 hover environment, 14 hover training and evaluation, 21 hover viewer, 36 race environment, 21 race training and evaluation, 12 race viewer, 55 curriculum; the counts by file are approximate) |
| `cargo test -p quadsim` | 143 passed, 0 failed (22 gates, 50 racing task, 71 earlier) |
| Race evaluation at 1.0x, strict recipe, seeds 1, 2, 3 (fresh seed 30000) | laps 200 / 200 each, lap 3.40 to 3.45 s; 3 gates from 1,000 random starts 92.2%, 91.9%, 91.7%. With 0.3 added action noise: laps 88%, 55%, 89%, random starts 85%, 71%, 84% (the first-round policy: 32% and 46%). Details in `docs/milestone-5.md`. |
| Race evaluation, handoff settings, 20 million steps, seeds 1, 2, 3 | 3 gates in a row from the start line (0.1 m start noise): 200, 200, 200 of 200 (need 180); every episode also completes laps (3.36 to 3.39 s, 72 gates in 30 s). From random training starts: 187, 185, 193 of 200. Independent NumPy check of the passes on true positions agrees (72 each). |
| Race training speed (idle machine) | about 200,000 environment steps per second end to end (target 100,000); simulator alone with the racing task 0.46 million per second on 1 thread, 1.6 million on 16 (`cargo bench -p quadsim -- race_task_step`) |
| Hand-written gate chaser (no learning) | completes the lap at 3, 4, 6 m/s in 16.5, 12.7, 8.7 s (the learned policies: 3.36 s) |
| Mutation check on `track.rs` and `race.rs` | 57 deliberate bugs, 56 meaningful ones all caught (two tests added for gaps found; one equivalent bug explained in `docs/milestone-4.md`) |
| Hover evaluation, handoff settings, 50 million steps, seeds 1, 2, 3 | 200, 199 and 200 of 200 episodes pass (need 95%); median worst distance in the final 10 s about 0.4 to 1 mm. Independent check (500 episodes, new seed, true positions): 497, 500, 500. |
| Hover evaluation of a hand-written controller (no learning) | 200 of 200; the same controller aimed 0.3 m off: 0 of 200 |
| Whole training loop speed | about 215,000 to 260,000 environment steps per second on the RTX 4050 (target: 100,000) |
| Mutation check on `env.rs` (hover task) | 24 deliberate bugs, all caught (five gaps found on the first pass, five tests added) |
| Mutation check on `ppo.py` | 18 deliberate bugs, all caught (17 on the first pass; the 18th, no gradient clipping, led to a refactor and tests) |
| PPO versus Stable-Baselines3, 3 seeds each | CartPole: both reach 475 on 3 of 3 seeds (ours after 209k steps on average, theirs 195k). Pendulum: both reach -250 on 3 of 3 seeds (103k against 92k); final deterministic returns -194 +- 38 (ours) against -185 +- 30. Details in `docs/milestone-3.md`. |
| One PPO update at the drone's batch size (131,072 samples) | RTX 4050: 284 ms; CPU with 10 threads: 2,586 ms; simulating the same steps: about 27 ms |
| `cargo fmt --check` | passes (exit code 0) |
| `cargo clippy --all-targets -- -D warnings` | passes (exit code 0), including the benchmark |
| `maturin develop --release` | builds and installs (exit code 0) |
| Mutation check on `ref_sim.py` (milestone 1) | 15 deliberate bugs, all caught (one needed a new test, added) |
| Mutation check on the Rust code (milestone 2) | 14 deliberate bugs, all caught (one needed a new test, one needed the drag-enabled parity test) |
| CI runs #1 to #7 on GitHub (milestones 0 to 4) | both `windows-latest` and `ubuntu-latest` passed every step, every time (#6, the final milestone 3 commit: Ubuntu 130 s, Windows 285 s; #7, the final milestone 4 commit: Ubuntu 236 s, Windows 220 s; Python tests took 126 s on Ubuntu and 71 s on Windows this time, the opposite of before, cause not investigated) |
| Fresh clone of `3efb6d2` from GitHub, built and tested here | fmt, clippy, 38 Rust tests, `maturin develop --release`, 71 Python tests: all passed |

The individual numbers (parity differences, throughput table, physics checks, PPO cross-check tables) are in `docs/milestone-1.md`, `docs/milestone-2.md` and `docs/milestone-3.md`. No test was weakened, skipped or deleted.

## Toolchain log (2026-11-14)

- **Rust: installed** with rustup: `stable-x86_64-pc-windows-msvc`, rustc and cargo 1.100.0. A shell opened before the install needs `%USERPROFILE%\.cargo\bin` on PATH or a restart.
- **Visual Studio Community 2026: installed by the rustup flow, failed, and was removed.** The C++ workload was marked incomplete: one package, `Microsoft.VisualCpp.Redist.14.Latest` (x86), failed with Windows error 1622 ("Error opening installation log file"), and the Windows SDK was never installed. I uninstalled it with Visual Studio's own uninstaller (exit code 0).
- **Cause of the failure, most likely: the space in the Windows username.** The package's log shows its path as `C:\Users\Anish Krishna\AppData\...`, and `VCRedistInstall.ps1` (line 254) builds `-ArgumentList "/q /norestart /log $LogFile"` without quotes around the path. The same install then succeeded with `TEMP` and `TMP` set to `C:\vs-temp`, which fits that explanation. It is evidence, not proof.
- **Visual Studio Build Tools 2022: installed** with `winget` (`Microsoft.VisualStudio.2022.BuildTools`, workload `Microsoft.VisualStudio.Workload.VCTools`, with recommended components), launched elevated with `TEMP` and `TMP` set to `C:\vs-temp`. Checked afterwards: `vswhere` reports the instance complete (version 17.14.37906.3) with the MSVC x64/x86 tools, `link.exe` is present (MSVC 14.44.35207), the Windows SDK is 10.0.26100.0, and none of the installer's error logs contains anything. winget showed no agreements to accept, so none were accepted on your behalf.
- **Leftover:** `C:\vs-temp` holds the installer's logs (about 350 files). It is safe to delete when you no longer want them. Free space on C: is now 12.5 GB.

## What is done

- **Git:** repo initialised on branch `main` with five small commits for the milestone 0 scaffold. Convention from now on (also in `CLAUDE.md`): commit each milestone's work as it is finished, small commits one task each, commit only and push only when asked. Commit messages carry no `Co-Authored-By` or other attribution lines (owner's instruction).
- Cargo workspace and the `quadsim` crate with a hello-world `add_arrays` (PyO3 0.30.1 + rust-numpy 0.30.0), including two Rust unit tests.
- maturin configuration in `pyproject.toml`; Python packages `quadsim` (re-export) and `quadrace` (empty for now).
- `configs/drone.yaml` with the handoff section 7 values.
- `tests/test_setup.py` (12 tests), CI workflow `.github/workflows/ci.yml`, `.gitattributes`, `.gitignore`, `README.md`, `docs/milestone-0.md`.
- Python environment: `.venv` (Python 3.12.10) with maturin 1.16.0, numpy 2.5.4, pytest 9.2.0, PyYAML 6.0.3.
- Versions checked against current sources: crates.io, the PyO3 getting-started guide, PyPI, GitHub releases. Full table in `README.md`.
- **Milestone 1:** `python/quadrace/ref_sim.py` (one quadrotor in NumPy float64: rigid body with RK4, rate controller, mixing and allocation, motor lag, action mapping, optional linear drag), `tests/test_ref_sim.py` (31 test cases) and `docs/milestone-1.md`. Pushed; CI green.
- **Milestone 2:** the Rust simulator in `crates/quadsim/src/` (`math.rs`, `params.rs`, `motors.rs`, `controller.rs`, `dynamics.rs`, `env.rs`, `batch.rs`, and the PyO3 `QuadSim` class in `lib.rs`), `tests/test_parity.py`, `tests/test_determinism.py`, 38 Rust unit tests, `benches/step.rs` (criterion) and `docs/milestone-2.md`. Dependencies added: `rayon` 1.12 and, for benchmarks only, `criterion` 0.8 (both approved in CLAUDE.md). Pushed; CI green.
- **Milestone 5 (local commits, not pushed):** the curriculum tools (`curriculum.py` with `StageEvaluator`; `train.py --opening-scale / --init-from / --stage-goal / --stage-random-goal / --stall-evals / --collapse-evals / --eval-every / --log-std-max / --set`; `ppo.warm_start`, an `on_update` hook that can stop a run, `log_std_max`; `evaluate.with_opening_scale / with_overrides`; `race.rs` `start_line_fraction`), `tests/test_curriculum.py` and more tests in `test_ppo.py` and `test_race_env.py`, `docs/milestone-5.md` (final) with `docs/images/race_fig8_1.0x_top_down.png`, and the milestone 5 entry of `docs/tuning-log.md`. No new crate or pip package was added. The trained policies are in `runs/` (not committed): the final ones are `m5_s1_x1.0_E3`, `m5_s2_x1.0_strict` and `m5_s3_x1.0_strict`.\n- **Milestone 4 (pushed; CI green):** `track.rs` and `race.rs` in the Rust simulator (a `Task` enum in `env.rs` lets one batch fly hover or race; `batch.rs` and `lib.rs` wired up), `configs/track_fig8.yaml`, `monitor.py`, `evaluate_race` in `evaluate.py`, `race_viz.py` (Rerun replay, live view, top-down picture), `train.py` options (`--task` for race, `--live-view`, `--live-view-file`), a `race_task_step` benchmark, the `GateChaser` test controller, and tests (`test_race_env.py`, `test_race_training.py`, `test_race_viz.py`, Rust tests). `docs/milestone-4.md` is final; `docs/images/race_fig8_top_down.png` is its picture. No new crate or pip package was added.
- **Milestone 3, part 2 (pushed; CI green):** the hover task in the Rust simulator (`env.rs`, `batch.rs`, `lib.rs`; the `rand` 0.10 and `rand_pcg` 0.10 crates, approved in CLAUDE.md), `configs/task_hover.yaml`, `configs/ppo.yaml`, `QuadVecEnv`, `train.py`, `evaluate.py`, and tests (`test_hover_env.py`, `test_hover_training.py`, more in `test_ppo.py`, and Rust tests). `docs/milestone-3.md` is final. Trained policies live in `runs/` (not committed).
- **Milestone 3, part 1 (pushed; CI green):** `python/quadrace/ppo.py`, `vec_env.py`, `ppo_crosscheck.py`, `tests/test_ppo.py`, `docs/tuning-log.md`. Installed in `.venv` on 2026-11-15 with the owner's go-ahead: PyTorch 2.14.1 with CUDA 12.6 (a 2.42 GB download from `download.pytorch.org`; the driver supports CUDA 12.9, so the CUDA 13 builds would not work), TensorBoard 2.21.0, gymnasium 1.4.0 and Stable-Baselines3 2.9.2 (all approved in CLAUDE.md; the last for the cross-check only). Free disk space on C: is now about 12.5 GB. CI installs CPU PyTorch 2.14.1.

## Things that were unverified and now are

1. The Rust code compiled on the first build with no changes.
2. The maturin layout works: `maturin develop` writes `quadrace.pth` pointing at `python/`, so both packages import from any folder, and `python-packages = ["quadrace"]` puts `quadrace` in the wheel.
3. `cargo test` runs on Windows (the system Python is on PATH).
4. `cargo fmt --check` and `cargo clippy -- -D warnings` pass.

5. **CI works on both systems.** The `actions/checkout@v7` and `actions/setup-python@v7` tags exist, the Ubuntu steps (virtual environment, linking against the runner's Python) and the Windows steps passed, and the code builds and passes its tests on Linux as well as Windows (CI run #1).

## Still unverified

1. **Cross-platform results of the random resets.** CI passes on Linux, and the determinism tests show identical results for any thread count, but I have not compared the exact random numbers between Windows and Linux. The generators are specified to be identical across platforms; the tests do not rely on specific values.
2. **Hover result on one set of settings.** The exit test is passed on three training seeds with the handoff's settings, but only those; other settings were not explored. A few episodes (about 0.2 to 0.4%) end early (the drone hits the ground); I suspect extreme starts (0.5 m up, falling at 2 m/s, tilted 0.5 rad) but did not check.
3. **PPO versus Stable-Baselines3 is "within noise".** Only 3 seeds each, with a large spread.
4. **Throughput on other machines.** The numbers are from one laptop (Intel i5-13450HX) with about 10 percent run-to-run noise. The "16,384 drones is slower on one thread because of the cache" explanation is a guess.
5. **Drone parameters are still the handoff's approximate values**, not from a verified source (handoff section 13). Fine for now; the Swift values are needed for milestone 6.
6. **The reading of "opening 1.0 m"** as the full side of the square (so `h = 0.5 m`): now supported by the Swift code (see Owner actions, item 2) and by the handoff's own definition of `h`, but the handoff text does not yet say it in one sentence; the owner has been asked to approve adding it.
7. **The start-line evaluation is nearly one episode** (a deterministic policy from a 0.1 m start noise flies the same lap), so 200 of 200 laps says less than it seems. The random-start numbers (about 92% at 1.0x) are the more informative ones, and they are in-distribution (the same kind of start as in training, on a fresh seed). Milestone 5 therefore required both.
8. **The live view was tested with a file sink**, not watched through a window during a real training run.
9. **CI time varies between runs.** Run #7 took 220 s on Windows and 236 s on Ubuntu with 243 Python tests (run #6: 285 s and 130 s with 177). The swap in which system is slower was not investigated; both are well inside the ten-minute guideline.
10. **Seed 2 is the least robust at 1.0x.** Its worst pass was 33 cm from the centre line (limit 35 cm) and its laps fall to 80% and 55% with 0.2 and 0.3 of added action noise (seeds 1 and 3: 99% and 88%, 94.5% and 89%). Measured, not explained.
11. **The entropy-bonus recipe** (0.01 at 1.5x, 0.003 at 1.0x) was found by trial on seed 1 and applied unchanged to seeds 2 and 3; why the right value differs between stages is not understood beyond the noise growing past the clipping limit at 1.0x with 0.01.
12. **`start_line_fraction` and `--log-std-max`** are built and tested but were not used by the final recipe (the latter was tried in E4 and did not help).

## Decisions and deviations

- **Milestone 4 choices** (details and reasons in `docs/milestone-4.md`, "Choices worth knowing"): opening = full side; only the opening is scaled by the curriculum; progress is measured to the new target on the step a gate is passed; the crash penalty is paid for every termination (not for cut-offs); a gate event beats the ground and bounds checks in the same step; `info` gained `gates_passed` and `gate_index`; `set_state` takes `target_gates`; the evaluation start line is moved by up to 0.1 m (`--start-noise 0` is the exact start); the racing task lives in `race.rs`, not `env.rs`; two hover tests changed their expectations because the interface grew.

- **Milestone 5 choices** (details in `docs/milestone-5.md` and `docs/tuning-log.md`): a stage ends only when start-line laps *and* 90% of random starts pass (stricter than the handoff, so the policy is robust before milestone 7), or when it is stalled, collapsed or non-finite; stages start from the previous stage's policy; the entropy bonus is the only PPO setting changed (0.01 at 1.5x, 0.003 at 1.0x); reward weights, network and the other settings are the handoff's.
- **Swift data (fetched and read 2026-12-15, on the owner's instruction "download the course, check the paper").** *Track:* `data/external/track.yaml` (630 bytes, git-ignored) is the file `racing_data/3_quadrotor_racing_code/quadrotor_racing/params/track.yaml` from Zenodo record 7955278 (CC BY 4.0). I read it with HTTP range requests (about 84 KB transferred in total, the 446 MB zip was not downloaded) and it matches the three gate centres we already held. It holds 7 gates, each a position and a `[w, x, y, z]` quaternion; every quaternion is unit length with zero x and y parts, so all gates are yaw-only. Yaw by gate (degrees, from `2*atan2(z, w)`): -20, 0, -130, -180, 0, 80, -150. Gates 4 and 5 share (x, y) = (-4.3, -5.6) at heights 3.4 and 1.42 m and face opposite ways: that is the Split-S ("a descending half-loop through the two gates", paper). *Gate size is not in the yaml:* the authors' `gate.py` gives each gate `size = 1.45` (inner side, corners at `size / 2`) and a 0.3 m border outside it, and passes the gate along its local +x axis with the opening in the y-z plane, the same convention as `track.rs`. Its own pass test uses a looser +-1.0 m window (not the physical gate). I read `gate.py` and `track.py` as text and did not run them. *Paper* (Nature 2023, read from the journal page): 7 square gates in 30 x 30 x 8 m, a 75 m lap; platform weight 870 g, maximum static thrust about 35 N (thrust-to-weight 4.1, derived from the paper's own figures); the policy outputs mass-normalised collective thrust and body rates; crash reward 5.0 for `p_z < 0` or a gate collision; sensorimotor latency 40 ms. *Not in the paper text I read* (the Extended Data tables were not checked): the gate size, the inertia matrix, arm length, the motor time constant value and the body-rate limits. Those stay unverified until a source is named (Open questions).
- **Owner approval to train longer (2026-12-03):** the owner said runs of 1 to 2 hours are fine, which covers the CLAUDE.md rule "ask before a training run over 1 hour" up to about 2 hours per run. Nothing so far needed more than 21 minutes per seed (all stages). Anything planned beyond 2 hours I would ask about first.
- **Config extras.** `configs/drone.yaml` also holds gravity (9.81) and the 500 Hz / 50 Hz timing, so no physical constant lives in code (handoff rule 8). These values are already fixed by sections 6 and 7; only their location is my choice. `drag.enabled: false` is how I encoded "drag off until the robustness milestone".
- **The viewer was pulled forward at the owner's request (2026-11-16).** After the hover exit test passed, the owner asked to watch the policy fly. `python/quadrace/viz.py` records a rollout on its own small simulator and shows it as an interactive 3D Rerun recording and as a matplotlib GIF and PNG (`python -m quadrace.viz --checkpoint <path> --rerun`; `--hardest-of 64` for a stress demo of the most tilted starts). This does **not** replace milestone 4's Rerun work (a live view of the policy during gate-racing training, and a replay) or milestone 8's videos. Details in `docs/milestone-3.md`, "Seeing it fly".
- **New installs for it (owner approved Rerun on 2026-11-16, "go for rerun"; its wheel is 145.6 MB, over the 100 MB that CLAUDE.md says to ask about):** `rerun-sdk` 0.43.2 (plus pyarrow 29 MB, psutil, attrs) and `matplotlib` 3.11.2 (8.9 MB), both approved in CLAUDE.md; `pyproject.toml` has a `view` extra, and CI installs both. The first download crawled at 0.03 to 0.06 MB/s because a Steam download was using most of the connection (not the Wi-Fi: 96% signal, 1.2 Gbps link); after the owner paused Steam it ran at 3.3 MB/s and installed in 66 s.
- **Not installed yet:** ffmpeg (milestone 8, for videos). The GIFs need no ffmpeg.
- **PPO choices** (reasons in `docs/milestone-3.md` and `docs/tuning-log.md`): tanh is inside the networks, not on the output, and the simulator clips actions (the handoff does not decide; tanh squashing is an alternative if actions get stuck at the limits); time-limit cut-offs are bootstrapped from `final_obs` and real endings are not; the value loss is a plain MSE with weight 0.5 and no value clipping, matching Stable-Baselines3; reward normalization exists but is off by default; checkpoints load with `weights_only=True`.
- **`docs/milestone-0.md`** is final: milestone 0 is done.
- **Milestone 1 choices that the Rust port copied** (details and reasons in `docs/milestone-1.md`): the rotation matrix is built from a normalized quaternion even inside RK4's intermediate stages; RK4 uses the thrust after this substep's motor lag; actions outside [-1, 1] are clipped (the handoff is silent, so this is my choice and is easy to change); the thrust clamp reads `thrust_min` from the config.
- **The milestone 2 deviation from handoff section 5 is closed.** `QuadSim(num_envs, drone_cfg, track_cfg=None, seed=0, num_threads=None)` now has `reset(seed)`, `step()` returning `(obs, reward, terminated, truncated, final_obs, info)`, `obs_dim`, `get_state` and `set_state`, as in section 5. Without a `track_cfg` it keeps the physics-only mode (`step_physics`), so the milestone 2 tests are unchanged. Hover and (since milestone 4) race tasks exist.
- **Hover task reset choices** (handoff left them open; details in `docs/milestone-3.md`): start yaw 0; speed and body rate are a random direction times a size uniform in [0, maximum]; position uniform in the 1.5 m ball around the target, redrawn until at least 0.5 m up.
- **Random numbers:** `rand` 0.10 and `rand_pcg` 0.10 (`Pcg64Mcg`), one generator per environment, seeded from the batch seed and the environment's index, tested to give identical results for 1, 2, 8 and default threads including the random resets.
- **Other milestone 2 choices** (reasons in `docs/milestone-2.md`): the drone config is passed as a Python dict (no YAML crate in Rust; the Rust tests and the benchmark carry a labelled literal copy of the numbers); allocation uses a closed form that relies on the mixing-matrix rows being at right angles; each batch owns its own thread pool; the crate's minimum Rust version is now 1.86 (criterion 0.8 needs it) and it builds as both `cdylib` and `rlib`.
- **Finding for later:** at hover collective thrust, a full-scale yaw command (4 rad/s) asks two motors for below zero thrust, so yaw saturates in normal flight. Roll and pitch at full scale do not. No change made.

## Next

When you say go, milestone 6 is the Split-S track from the Swift paper: load the verified 7-gate `track.yaml`, a `drone_swift.yaml` with the paper's mass, thrust and rate limits, and train (fine-tuning the figure-8 policy first is the suggested start); exit test: at least 90% lap completion with nominal physics. Done on 2026-12-15: the milestone 5 commits are pushed, and `data/external/track.yaml` is in place and verified (see Decisions, "Swift data"). Still needed: (1) the Swift drone's inertia, arm length, motor time constant and body-rate limits have no source yet (mass 0.87 kg and about 35 N maximum thrust are from the paper); changing the drone is a physics change that goes into `ref_sim.py` and the parity tests first, and I will not invent any value (Open questions); (2) the owner's go. The Swift gates' inner opening is 1.45 m in the authors' code (our 1.0x figure-8 gate is 1.0 m, so the Swift gates are wider than our hardest stage), with a 0.3 m border; the gate sizes the paper's real track used are not stated in the paper text. I have not started milestone 6.

## Parked ideas (not to be worked on)

`docs/future-ideas.md` holds ideas the owner wants to keep for after the project: a collaborative challenge where friends design drones (within limits enforced in Rust) and rewards, train locally, and are compared by lap time, and later racing several drones at once. **They are not part of any milestone. Do not start, prepare for or build anything from that page until milestones 0 to 8 are finished and the owner asks.**

## Open questions

- Should the clipping of actions outside [-1, 1] stay as it is? (Handoff is silent; I chose clipping.)
- May I add the sentence "Opening is the full inner side length of the square, so `h = opening / 2`" to the figure-8 gate line of `AGENT_HANDOFF.md` (version 1.2 to 1.3)? Evidence is in Owner actions, item 2.
- Is the evaluation's 0.1 m start noise acceptable, or should the exit test use the exact start line (one episode repeated)?
- The Swift drone's inertia, arm length, motor time constant and body-rate limits are not in the paper text I read (see Decisions, "Swift data"). Where should they come from: the Agilicious platform paper (the Swift paper names it as the platform base), or values you supply?
