# QUADRACE

[![CI](https://github.com/pyro30213131-png/QUADRACE/actions/workflows/ci.yml/badge.svg)](https://github.com/pyro30213131-png/QUADRACE/actions/workflows/ci.yml)

QUADRACE is a batched quadrotor racing simulator written in Rust (exposed to Python through PyO3), plus a hand-written PPO in PyTorch that learns to fly gate courses. A small neural network sees the drone's own state and the next two gates (no camera), commands thrust and body rates 50 times a second, and learns to race a figure-8 and the Swift paper's Split-S track in simulation. State-based only: no hardware, and nothing here has been flown on a real drone.

<p align="center">
  <img src="https://github.com/pyro30213131-png/QUADRACE/releases/download/milestone-8/split_s_3d.gif" width="49%" alt="3D replay of the fine-tuned policy flying one lap of the Split-S track">
  <img src="https://github.com/pyro30213131-png/QUADRACE/releases/download/milestone-8/figure8_3d.gif" width="49%" alt="3D replay of the final policy flying two laps of the figure-8 track">
</p>

*Left: the Split-S, one lap in 5.52 s. Right: the figure-8, two laps (3.44 s and 3.38 s). Orange is the gate the drone is flying at; the trail is coloured by speed (up to about 20 m/s, darker is faster) and its pale shadow on the ground shows the height. The drone is drawn four times its real size. These are 3D drawings of simulated flights. Stills, for when the animation does not load: [Split-S](docs/images/split_s_3d_last_frame.png), [figure-8](docs/images/figure8_3d_last_frame.png).*

## Results

Every number below comes from one command (`python -m quadrace.results`, [docs/milestone-8.md](docs/milestone-8.md)) on a fresh evaluation seed, with deterministic policies, 200 episodes for nominal physics and 1,000 for randomized physics. Three training seeds each. A lap is all the gates in order and then the first gate again. About plus or minus 3 points of sampling noise on a rate near 90%.

| Policies | Physics | Laps completed, seeds 1 / 2 / 3 | Mean lap time (s) | Required |
| --- | --- | --- | --- | --- |
| Figure-8 | nominal | 100% / 100% / 100% | 3.43 / 3.45 / 3.42 | 95% |
| Split-S | nominal | 100% / 100% / 100% | 5.48 / 5.57 / 5.58 | 90% |
| Split-S | randomized | 89.7% / 89.0% / 87.7% | 5.57 / 5.67 / 5.69 | 85% |
| Split-S | held-out (every range 1.5 times as wide) | 59.9% / 63.3% / 61.8% | 5.74 / 5.90 / 5.88 | reported |
| Split-S, fine-tuned at 1.5 times the ranges | randomized | 95.7% / 95.3% / 94.9% | 5.64 / 5.76 / 5.74 | 85% |
| Split-S, fine-tuned at 1.5 times the ranges | held-out (2.0 times the ranges) | 61.6% / 61.8% / 60.6% | 5.98 / 6.10 / 6.07 | reported |

*Randomized* means every episode draws its own mass, inertia and max thrust (plus or minus 10%), motor lag (plus or minus 20%), drag (0 to twice nominal), action delay (0 to 20 ms) and gate positions (plus or minus 0.1 m), and the observations carry noise. The fine-tuned policies are my extension after milestone 7: the same policies trained further at 1.5 times those ranges. Their held-out test is 2.0 times (1.33 times their training width, the widest the 40 ms delay history supports); the other policies' held-out test is the handoff's 1.5 times. Peak speed at nominal physics is 19.5 to 21.1 m/s on both tracks.

![Laps completed by physics width, for the three sets of policies and the baseline](docs/images/results_laps.png)

**Against a hand-written baseline.** A waypoint controller that aims at the next gate at a fixed speed (no learning) is the reference. At its default 4 m/s the policies are **3.5 to 3.7 times faster** (mean lap time, figure-8 and Split-S). The baseline is not slow by accident: it gets faster until it stops finishing laps, so the fairer comparison is against its fastest speed that still completes 95% of laps, and there the policies are **2.5 times faster on the figure-8 (6 m/s) and 2.1 times faster on the Split-S (8 m/s, 11.4 s a lap)**. The handoff's target is at least 2 times; the Split-S margin over the strong baseline is thin, and both readings are reported.

![Mean lap time of the policies against the baseline at several speeds](docs/images/results_lap_time.png)

**Where it is weak.** Most of the laps lost under randomized physics are in the quarter of episodes with the weakest motors (thrust 0.90 to 0.95 of nominal): 62% of laps there, against 97% to 99% in the other three quarters. The policy cannot see its own thrust. Fine-tuning at wider ranges lifts that quarter to 84% and the 2.0-times held-out laps from about 31% to about 61%, at the price of a lap about 0.07 s slower. The hand-written baseline flies that quarter in every lap, but at 3.5 times the lap time. This is a limit of flying fast, not a hard physical limit ([docs/milestone-7.md](docs/milestone-7.md)).

| Split-S, laps completed in the weakest quarter of motors | At the training ranges | At 2.0 times the ranges |
| --- | --- | --- |
| Policies at the handoff's ranges | 62% | 3% |
| Policies fine-tuned at 1.5 times the ranges | 84% | 23% |
| Waypoint baseline, 4 m/s | 100% | 87% |

*Pooled over the three seeds, 3,000 episodes. In the other three quarters the fine-tuned policies complete 98% to 100% of laps.*

## Watching it

The two clips at the top come from `python -m quadrace.replay_3d`: the final policy of one training seed on each track, flown once from the start line with nominal physics. (They are drawn with matplotlib; Rerun's viewer cannot write frames from a script. The interactive 3D replay in Rerun is the `.rrd` file below.)

`python -m quadrace.replay_progress` flies eight snapshots (an untrained network, the figure-8 policy on the new track, three checkpoints of the Split-S training, the randomized-physics policy, the fine-tuned policy and the baseline), writes the training-progress video and the final-lap video, and records the final lap for Rerun. Each panel is one deterministic flight from the same start; a panel turns green with the lap time when the lap is finished and red with the cause when the drone crashes.

![The training-progress video: eight panels from an untrained network to the fine-tuned policy and the baseline](https://github.com/pyro30213131-png/QUADRACE/releases/download/milestone-8/training_progress.gif)

*([Last frame as a still](docs/images/training_progress_last_frame.png).)*

The clips and the Rerun recording are attached to the [milestone-8 release](https://github.com/pyro30213131-png/QUADRACE/releases/tag/milestone-8) and are not part of the repository (the project rules keep videos and `.rrd` files out of git):

- [split_s_3d.gif](https://github.com/pyro30213131-png/QUADRACE/releases/download/milestone-8/split_s_3d.gif) (4.6 MB) and [figure8_3d.gif](https://github.com/pyro30213131-png/QUADRACE/releases/download/milestone-8/figure8_3d.gif) (4.9 MB): the two clips at the top.
- [training_progress.gif](https://github.com/pyro30213131-png/QUADRACE/releases/download/milestone-8/training_progress.gif) (2.8 MB): the eight-panel video above.
- [final_lap.gif](https://github.com/pyro30213131-png/QUADRACE/releases/download/milestone-8/final_lap.gif) (1.6 MB): the Split-S lap from above and from the side.
- [final_lap.rrd](https://github.com/pyro30213131-png/QUADRACE/releases/download/milestone-8/final_lap.rrd) (0.6 MB): the same lap as an interactive Rerun replay. Download it and run `rerun final_lap.rrd` (rerun-sdk 0.43.2, as pinned below).

Make them yourself with the commands above, or watch a policy live with `python -m quadrace.race_viz --checkpoint <path> --rerun` (hover: `python -m quadrace.viz --checkpoint <path> --rerun`; `train.py --live-view` streams a race policy while it trains).

## Speed

Measured on one laptop (Intel i5-13450HX, 16 threads, release build), median of three runs; one "step" is one 50 Hz policy step of one drone (ten physics steps).

| Million steps per second | 1 thread | 2 | 4 | 8 | 16 threads |
| --- | --- | --- | --- | --- | --- |
| Physics only (16,384 drones) | 0.64 | 1.20 | 2.47 | 3.95 | **4.85** |
| The full racing task (2,048 drones: gates, observations, reward, resets) | 0.60 | 0.92 | 1.57 | 2.55 | **2.75** |

Training end to end (the network on the RTX 4050, the simulator on the CPU threads) runs at about **217,000 steps per second** on a run with nothing else going on. The simulator agrees with the NumPy reference to about 1e-14 after one second of flight on 100 random states ([docs/milestone-2.md](docs/milestone-2.md)), and results do not depend on the thread count.

## How it was built

| Milestone | What | Page |
| --- | --- | --- |
| 0 | Setup, pinned tools, CI | [milestone-0](docs/milestone-0.md) |
| 1 | The NumPy reference simulator (the oracle) | [milestone-1](docs/milestone-1.md) |
| 2 | The Rust simulator, parity with the reference, threads, benchmark | [milestone-2](docs/milestone-2.md) |
| 3 | Hand-written PPO, checked against Stable-Baselines3; hover | [milestone-3](docs/milestone-3.md) |
| 4 | Gates, the racing task, the baseline | [milestone-4](docs/milestone-4.md) |
| 5 | The figure-8 lap, with a curriculum that tightens the gates | [milestone-5](docs/milestone-5.md) |
| 6 | The Split-S track (the Swift paper's) | [milestone-6](docs/milestone-6.md) |
| 7 | Randomized physics, delay, drag, noise | [milestone-7](docs/milestone-7.md) |
| 8 | Results, plots, videos, this README | [milestone-8](docs/milestone-8.md) |

[docs/writeup.md](docs/writeup.md) explains the dynamics model, the reward, what failed and what fixed it, and what is approximate. The full spec is [AGENT_HANDOFF.md](AGENT_HANDOFF.md); current progress is [docs/STATUS.md](docs/STATUS.md).

**What is approximate.** The Split-S track is the Swift authors' own `track.yaml`, and the drone uses Swift's mass, thrust and motor lag, but its inertia, arm length, torque coefficient, rate limits and controller gains have no public source and are plausible values for a 5-inch racing quad; the randomization ranges are the handoff's, not measured. So this is "the Swift paper's track, mass and thrust with approximate dynamics", not Swift's drone, and not a claim about hardware.

## Setup (native Windows, PowerShell)

1. Install the Visual Studio Build Tools with the "Desktop development with C++" workload, then install Rust with rustup (MSVC toolchain). Details: [docs/STATUS.md](docs/STATUS.md).
   - **If your Windows username contains a space**, run the Build Tools installer with `TEMP` and `TMP` set to a folder without spaces (for example `C:\vs-temp`). On the development machine the default install failed with error 1622 in the Visual C++ redistributable step, and the same install succeeded with a space-free temp folder.
2. Create the Python environment and build:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install maturin pytest numpy pyyaml
maturin develop --release
```

3. For training (milestone 3 on), install PyTorch, TensorBoard and gymnasium. Use `nvidia-smi` to see which CUDA version your NVIDIA driver supports. On the development machine (driver supporting CUDA 12.9) this was:

```powershell
pip install torch==2.14.1 --index-url https://download.pytorch.org/whl/cu126   # about 2.4 GB
pip install tensorboard gymnasium
pip install stable-baselines3     # only for cross-checking ppo.py
pip install matplotlib rerun-sdk==0.43.2   # to watch a policy fly (rerun-sdk is a 146 MB download)
```

   The CUDA 13 builds (`cu130`) need a newer driver. Without an NVIDIA GPU use `--index-url https://download.pytorch.org/whl/cpu` instead.

4. Check it works:

```powershell
cargo test -p quadsim
pytest -q
```

## Layout

```
Cargo.toml                 Cargo workspace
pyproject.toml             maturin build configuration
crates/quadsim/            the Rust simulator (physics, gates, the hover and race tasks, batching, PyO3 API, benchmark)
python/quadsim/            thin Python package that re-exports the compiled module
python/quadrace/           ref_sim.py (NumPy reference simulator), the learning code (ppo.py, train.py, evaluate.py, monitor.py), viz.py and race_viz.py (watch a policy fly), baseline.py (the waypoint baseline), results.py, plots.py, replay_progress.py and replay_3d.py (milestone 8)
configs/                   every physical constant and hyperparameter, as YAML
tests/                     Python tests
docs/                      status, milestone pages, tuning log
```

### Why two Python packages

The handoff asks for the Rust module to import as `quadsim` and the Python package as `quadrace`.

- maturin builds the compiled file as `quadsim._quadsim` (the leading underscore marks it as an implementation detail).
- `python/quadsim/__init__.py` re-exports it, so users write `import quadsim`.
- `python/quadrace/` is a separate, plain-Python package in the same project, listed under `python-packages` in `pyproject.toml`.

maturin requires the Python directory to exist when `python-source` is set and `module-name` is a single name, so a dotted `module-name` inside a real `quadsim` package is the layout maturin documents.

## Conventions (fixed, from handoff section 6)

- SI units, angles in radians.
- World frame: z up, gravity `(0, 0, -9.81)`. Body frame: x forward, y left, z up along the thrust axis.
- Quaternion: scalar first `(w, x, y, z)`, Hamilton product, rotates body to world; renormalized after every physics substep. `q` and `-q` are the same rotation.
- Angular velocity is always in the body frame.
- State is 17 values: position (3, world), quaternion (4), velocity (3, world), body rates (3, body), motor thrusts (4).
- Physics runs at 500 Hz, the policy at 50 Hz. Physics is `f64`; observations are cast to `f32` at the Python boundary.

## Pinned versions

| Tool | Version | How it was fixed |
| --- | --- | --- |
| Python | 3.12.10 | installed on this machine; the project requires 3.11 or newer |
| maturin | 1.16.0 | installed in `.venv`; the build requires `>=1.9.4,<2` |
| numpy | 2.5.4 | installed in `.venv` |
| pytest | 9.2.0 | installed in `.venv` |
| PyYAML | 6.0.3 | installed in `.venv` |
| Rust crates | `pyo3` 0.30.1, `numpy` 0.30.0, `ndarray` 0.17.2, `rayon` 1.12, `rand` 0.10 and `rand_pcg` 0.10, `criterion` 0.8 (benchmarks only) | resolved in `Cargo.lock`; built and tested together on 2026-11-15 |
| Rust | 1.100.0 (stable, released 2026-11-09), edition 2024 | installed with rustup; 1.86 is the stated minimum (1.85 for PyO3 and rust-numpy, 1.86 for criterion) |
| C++ build tools | Visual Studio Build Tools 2022 17.14, MSVC 14.44.35207, Windows SDK 10.0.26100.0 | installed with winget |
| GitHub Actions | `checkout` v7, `setup-python` v7 | latest releases when written; run on GitHub on 2026-11-14 and passed |
| PyTorch | 2.14.1 (`+cu126` on the development machine, `+cpu` in CI) | the newest build whose CUDA runtime the owner's driver supports; installed 2026-11-15 from `download.pytorch.org` |
| Training and check packages | tensorboard 2.21.0, gymnasium 1.4.0, stable-baselines3 2.9.2 | installed in `.venv` on 2026-11-15 (stable-baselines3 for the PPO cross-check only) |
| Viewer packages | matplotlib 3.11.2, rerun-sdk 0.43.2 | installed in `.venv` on 2026-11-16; for `python -m quadrace.viz` |
