# STATUS

Last updated: 2026-11-17.

## Current milestone

**Milestone 4 (gates): done, pushed, CI green (run #7, commit `85ec276`).** The exit test is met on three training seeds. Milestones 0 to 4 are done. Milestone 5 (full lap, curriculum to 1.0x) has not been started, per the session protocol; it waits for the owner's go.

Milestone 4 exit test (handoff section 10): on the figure-8 at 2.0x openings, the drone passes 3 gates in a row in 90% of episodes.

| Part | State |
| --- | --- |
| `track.rs`: gates, the crossing test | **Done.** 22 Rust tests. |
| `race.rs`: 43-value observation, reward (5 terms), 7 termination causes, random-gate and start-line resets | **Done.** 45 Rust tests; a NumPy re-implementation of the rules agrees with Rust on 400 scenarios (`tests/test_race_env.py`). |
| Mutation check on `track.rs` and `race.rs` | **Done.** 57 deliberate bugs: 54 caught at once; of the other 3, one was a faulty mutation, one a real gap (now covered), one an equivalent bug (chord vs substep path, millimetres). 56 of 56 meaningful bugs caught. |
| `configs/track_fig8.yaml` | **Done.** Checked against the handoff's formula by a test. |
| Monitoring (`monitor.py`), race evaluation (`evaluate.py`), live view and replay (`race_viz.py`), `train.py --live-view` | **Done.** 33 more Python tests; the live view was tested with a file sink, not watched in a window. |
| Exit test | **Met.** Seeds 1, 2, 3 (20 million steps, about 4 minutes each): 200, 200 and 200 of 200 episodes pass 3 gates in a row from the start line (need 180); from random training starts 187, 185 and 193 of 200. Checked independently with NumPy on true positions. Lap time 3.36 to 3.39 s at up to 19.5 m/s. |
| CI green on these commits (handoff rule 9) | **Met.** CI run #7 (commit `85ec276`, all milestone 4 commits) passed every step on `windows-latest` (220 s) and `ubuntu-latest` (236 s). |

Milestone 3 (PPO and hover) stays done: hover exit test met (200, 199, 200 of 200), CI run #6 green on `windows-latest` (285 s) and `ubuntu-latest` (130 s). The same three hover policies still score 200, 199, 200 on the milestone 4 build.

## Owner actions (what only you can do)

1. **Nothing is waiting to be pushed.** Everything through milestone 4 is on GitHub and CI is green.
2. **Check one reading of the handoff** (`docs/milestone-4.md`, "Choices worth knowing", item 1): I took "opening 1.0 m" to mean the full side of the square opening (`h = 0.5 m` at 1.0x). If the handoff meant `h = 1.0 m`, the gates are half as wide as intended and it is one number in `configs/track_fig8.yaml`.
3. **Look at it.** `python -m quadrace.race_viz --checkpoint runs\race_fig8_seed1\checkpoint_000152.pt --rerun` opens the Rerun replay (the files are in `runs\renders\`). Say go when you want milestone 5.
4. **Note on the commit identity.** Commits carry your existing git identity (`git config user.name` and `user.email`). The repo is public (GitHub's API answered without a login), so that name and the commit email are visible to everyone. If you want a different email, tell me before more commits pile up: changing the commits already pushed means another history rewrite and force-push.

## Last test results

Measured on 2026-11-17 on this machine (Rust 1.100.0, Python 3.12.10, NumPy 2.5.4):

| Check | Result |
| --- | --- |
| `pytest -q` | 243 passed in 126 s (12 setup, 31 reference simulator, 23 parity, 5 determinism, 47 PPO, 24 hover environment, 14 hover training and evaluation, 21 hover viewer, 33 race environment, 21 race training and evaluation, 12 race viewer) |
| `cargo test -p quadsim` | 138 passed, 0 failed (22 gates, 45 racing task, 71 earlier) |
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
- **Milestone 4 (pushed; CI green):** `track.rs` and `race.rs` in the Rust simulator (a `Task` enum in `env.rs` lets one batch fly hover or race; `batch.rs` and `lib.rs` wired up), `configs/track_fig8.yaml`, `monitor.py`, `evaluate_race` in `evaluate.py`, `race_viz.py` (Rerun replay, live view, top-down picture), `train.py` options (`--task` for race, `--live-view`, `--live-view-file`), a `race_task_step` benchmark, the `GateChaser` test controller, and tests (`test_race_env.py`, `test_race_training.py`, `test_race_viz.py`, Rust tests). `docs/milestone-4.md` is final; `docs/images/race_fig8_top_down.png` is its picture. No new crate or pip package was added.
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
6. **The reading of "opening 1.0 m"** as the full side of the square (so `h = 0.5 m`); the handoff could also mean `h = 1.0 m`. Decides how hard the gates are; one number to change.
7. **The racing exit test is easy at 2.0x.** All three seeds pass at once, and the 200 start-line episodes are nearly one episode (a deterministic policy from a 0.1 m start noise). Robustness to starts is better shown by the random-start numbers (185 to 193 of 200). Whether 1.0x openings are reachable is the milestone 5 question.
8. **The live view was tested with a file sink**, not watched through a window during a real training run.
9. **CI time varies between runs.** Run #7 took 220 s on Windows and 236 s on Ubuntu with 243 Python tests (run #6: 285 s and 130 s with 177). The swap in which system is slower was not investigated; both are well inside the ten-minute guideline.

## Decisions and deviations

- **Milestone 4 choices** (details and reasons in `docs/milestone-4.md`, "Choices worth knowing"): opening = full side; only the opening is scaled by the curriculum; progress is measured to the new target on the step a gate is passed; the crash penalty is paid for every termination (not for cut-offs); a gate event beats the ground and bounds checks in the same step; `info` gained `gates_passed` and `gate_index`; `set_state` takes `target_gates`; the evaluation start line is moved by up to 0.1 m (`--start-noise 0` is the exact start); the racing task lives in `race.rs`, not `env.rs`; two hover tests changed their expectations because the interface grew.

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

When you say go, milestone 5 is the full lap on the figure-8: a curriculum of gate openings from 2.0x to 1.5x to 1.0x (advance when 90% of evaluation episodes complete a lap), tuning, and 3 seeds; exit test: at least 95% lap completion with nominal physics at 1.0x. What it will need: a way to change the opening scale during or between runs (today it is a config value, and the policy trained at 2.0x can be fine-tuned from its checkpoint), and the lap evaluation (`evaluate_race` already reports laps and lap times). Milestone 5 has no natural end to tuning: after 10 full runs without meeting the exit test, stop and report; 1.5x openings is the stated fallback. I have not started it. Read handoff sections 8 and 9 first. Pushing the commits and checking CI comes first.

## Parked ideas (not to be worked on)

`docs/future-ideas.md` holds ideas the owner wants to keep for after the project: a collaborative challenge where friends design drones (within limits enforced in Rust) and rewards, train locally, and are compared by lap time, and later racing several drones at once. **They are not part of any milestone. Do not start, prepare for or build anything from that page until milestones 0 to 8 are finished and the owner asks.**

## Open questions

- Should the clipping of actions outside [-1, 1] stay as it is? (Handoff is silent; I chose clipping.)
- Is "opening 1.0 m" the full side of the square (my reading, `h = 0.5 m`) or half of it?
- Is the evaluation's 0.1 m start noise acceptable, or should the exit test use the exact start line (one episode repeated)?
