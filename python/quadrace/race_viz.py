"""See a racing policy fly: a Rerun replay, a live view during training, and a top-down picture.

    python -m quadrace.race_viz --checkpoint runs/race1/checkpoint_000152.pt --rerun

- **Replay** (`--rerun`): record a rollout of the deterministic policy on its own small simulator and
  write it as a Rerun recording (`.rrd`) that opens in the interactive 3D viewer: the gates drawn as
  frames with the opening inside, the drone (arms, rotors, a black nose), its trail, the gate it is
  flying at highlighted, and plots of speed and gates passed. Reopen it any time with `rerun <file>`.
- **Live view** (`LiveView`, used by `train.py --live-view`): every 15 s or so of wall-clock time during
  training, fly one episode of the *current* policy on a separate 1 to 4 drone simulator and stream it
  to a Rerun viewer. The training environments are never rendered (handoff section 9, CLAUDE.md).
- **A picture** (`render_top_down`): the track from above with the flight path coloured by speed.

rerun and matplotlib are imported only when drawing, so recording a rollout needs neither.
"""

from __future__ import annotations

import argparse
import copy
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import yaml

from quadrace import ppo, ref_sim
from quadrace.evaluate import with_opening_scale, with_overrides
from quadrace.viz import _DRONE_COLORS, _circle, drone_geometry, open_in_rerun_viewer

REPO_ROOT = Path(__file__).resolve().parents[2]
TARGET_COLOR = [255, 140, 0]  # the gate the drone is flying at
GATE_COLOR = [90, 90, 90]


@dataclass
class RaceRollout:
    """What the drones did. `T` frames at the policy rate, `N` drones.

    `pos_w` is the position (world frame), `quat` the attitude (w, x, y, z, body to world), `speed`
    the speed in m/s, `target_gate` the gate each drone was flying at in that frame, and
    `gates_passed` how many gates it had passed by then. A drone whose episode ended early (a crash
    or a cut-off) is frozen at its last state from then on; `ended_at[i]` is the frame where that
    happened (-1 if it flew the whole rollout) and `cause[i]` the termination-cause code.
    """

    time_s: np.ndarray  # (T,)
    pos_w: np.ndarray  # (T, N, 3)
    quat: np.ndarray  # (T, N, 4)
    speed: np.ndarray  # (T, N)
    target_gate: np.ndarray  # (T, N) int
    gates_passed: np.ndarray  # (T, N) int
    ended_at: np.ndarray  # (N,) int
    cause: np.ndarray  # (N,) int


def record_race_rollout(
    policy: ppo.Policy,
    drone_cfg: dict,
    track_cfg: dict,
    num_drones: int = 1,
    seed: int = 2026,
    seconds: float | None = None,
    start: str = "start_line",
    start_noise: float = 0.1,
) -> RaceRollout:
    """Fly `num_drones` drones with the deterministic policy and record every policy step.

    `start` is `"start_line"` (at rest 3 m before gate 0, moved by up to `start_noise` metres) or
    `"random_gate"` (the training starts). `seconds` defaults to the episode's time limit; the
    rollout is one policy step shorter than that, so no drone is ever restarted by the time limit.
    """
    import quadsim  # imported here so the rest of this module loads without the compiled extension

    policy_hz = drone_cfg["timing"]["policy_hz"]
    frames = round((seconds if seconds is not None else track_cfg["episode"]["max_seconds"]) * policy_hz)
    cfg = copy.deepcopy(track_cfg)
    cfg["reset"]["start"] = start
    cfg["reset"]["start_line_noise"] = start_noise
    sim = quadsim.QuadSim(num_drones, drone_cfg, cfg, seed=seed, num_threads=1)
    obs = sim.reset(seed=seed)

    pos = np.zeros((frames, num_drones, 3))
    quat = np.zeros((frames, num_drones, 4))
    speed = np.zeros((frames, num_drones))
    target_gate = np.zeros((frames, num_drones), dtype=np.int64)
    gates_passed = np.zeros((frames, num_drones), dtype=np.int64)
    ended_at = np.full(num_drones, -1, dtype=np.int64)
    cause = np.zeros(num_drones, dtype=np.int64)
    # A drone that has not passed anything yet is flying at gate 0 when it starts at the start line;
    # from random starts the target is only known once a step has been taken, so frame 0 copies frame 1.
    passed_total = np.zeros(num_drones, dtype=np.int64)

    def store(frame: int, state: np.ndarray, gate: np.ndarray) -> None:
        alive = ended_at < 0
        pos[frame, alive] = state[alive, ref_sim.POS]
        quat[frame, alive] = state[alive, ref_sim.QUAT]
        speed[frame, alive] = np.linalg.norm(state[alive, ref_sim.VEL], axis=1)
        target_gate[frame, alive] = gate[alive]
        gates_passed[frame, alive] = passed_total[alive]
        if frame > 0:  # a drone that has ended stays where it was
            for array in (pos, quat, speed, target_gate, gates_passed):
                array[frame, ~alive] = array[frame - 1, ~alive]

    store(0, sim.get_state(), np.zeros(num_drones, dtype=np.int64))
    for frame in range(1, frames):
        obs, _, terminated, truncated, _, info = sim.step(policy.act(obs, deterministic=True))
        alive_before = ended_at < 0
        passed_total[alive_before] += info["gates_passed"][alive_before]
        done = (terminated | truncated) & alive_before
        # A drone that just finished has already restarted inside `step`; note the frame and freeze
        # it at its last real state (`store` does that, because ended_at is set before it runs).
        state = sim.get_state()
        gate_now = np.asarray(info["gate_index"], dtype=np.int64)
        store(frame, state, gate_now)
        if done.any():
            cause[done] = info["termination_cause"][done]
            ended_at[done] = frame
            # Frame `frame` of a finished drone holds the new episode's start: overwrite with the previous frame.
            for array in (pos, quat, speed, target_gate, gates_passed):
                array[frame, done] = array[frame - 1, done]
    if frames > 1:
        target_gate[0] = target_gate[1]  # frame 0 has no step yet: show the gate the first step flew at
    return RaceRollout(np.arange(frames) / policy_hz, pos, quat, speed, target_gate, gates_passed, ended_at, cause)


# --------------------------------------------------------------------------
# The gates
# --------------------------------------------------------------------------


def gate_loops(gate: dict, opening_scale: float) -> dict[str, np.ndarray]:
    """The lines that draw one gate, in the world frame: `opening` (the square hole, 5 points, closed),
    `frame` (the outer edge of the frame, 5 points, closed) and `direction` (an arrow from the centre,
    2 points, along the pass direction). `gate` is one entry of the track config's `gates` list."""
    rot = ref_sim.quat_to_rotation_matrix(np.array(gate["orientation"], dtype=np.float64))  # gate frame to world
    centre = np.array(gate["position"], dtype=np.float64)
    h = 0.5 * gate["opening"] * opening_scale
    outer = h + gate["frame_width"]

    def square(half: float) -> np.ndarray:
        corners_g = np.array([[0, half, half], [0, -half, half], [0, -half, -half], [0, half, -half], [0, half, half]], dtype=np.float64)
        return centre + corners_g @ rot.T

    return {"opening": square(h), "frame": square(outer), "direction": np.array([centre, centre + rot @ np.array([0.8, 0.0, 0.0])])}


# --------------------------------------------------------------------------
# Rerun
# --------------------------------------------------------------------------


def log_track_to_rerun(rr, track_cfg: dict) -> None:
    """Log what never changes: the ground grid and every gate (its frame, opening and pass direction)."""
    gates = track_cfg["gates"]
    scale = track_cfg["opening_scale"]
    centres = np.array([g["position"] for g in gates])
    low, high = np.floor(centres[:, :2].min(axis=0) - 4.0), np.ceil(centres[:, :2].max(axis=0) + 4.0)
    lines = [[[x, low[1], 0.0], [x, high[1], 0.0]] for x in np.arange(low[0], high[0] + 0.01, 2.0)]
    lines += [[[low[0], y, 0.0], [high[0], y, 0.0]] for y in np.arange(low[1], high[1] + 0.01, 2.0)]
    rr.log("world/ground", rr.LineStrips3D(lines, colors=[200, 200, 200], radii=0.01), static=True)
    for k, gate in enumerate(gates):
        loops = gate_loops(gate, scale)
        base = f"world/gates/gate_{k}"
        rr.log(f"{base}/frame", rr.LineStrips3D([loops["frame"]], colors=GATE_COLOR, radii=0.025), static=True)
        rr.log(f"{base}/opening", rr.LineStrips3D([loops["opening"]], colors=[120, 120, 120], radii=0.012), static=True)
        rr.log(f"{base}/direction", rr.LineStrips3D([loops["direction"]], colors=[120, 120, 120], radii=0.02), static=True)
        rr.log(f"{base}/label", rr.Points3D([gate["position"]], labels=[f"{k}"], colors=[0, 0, 0], radii=0.03), static=True)


def log_rollout_to_rerun(
    rr,
    rollout: RaceRollout,
    track_cfg: dict,
    arm_length: float,
    scale: float = 2.0,
    time_offset: int = 0,
    prefix: str = "world",
) -> int:
    """Log every frame of `rollout`. Returns the number of frames logged, so a live view can carry on
    from there (`time_offset` is the first frame number on the `step` timeline).

    The drones are drawn `scale` times life size so they can be seen next to the gates; positions are true.
    """
    num = rollout.pos_w.shape[1]
    for i in range(num):
        name = f"drone {i + 1}"
        rr.log(f"speed/drone_{i + 1}", rr.SeriesLines(colors=_DRONE_COLORS[i % 8], names=name), static=True)
        rr.log(f"gates_passed/drone_{i + 1}", rr.SeriesLines(colors=_DRONE_COLORS[i % 8], names=name), static=True)
    gates = track_cfg["gates"]
    opening_scale = track_cfg["opening_scale"]
    target_loops = [gate_loops(g, opening_scale)["opening"] for g in gates]
    for frame in range(len(rollout.time_s)):
        rr.set_time("step", sequence=time_offset + frame)
        rr.set_time("time", duration=float(rollout.time_s[frame]))
        for i in range(num):
            color = _DRONE_COLORS[i % 8]
            centre = rollout.pos_w[frame, i]
            geo = drone_geometry(centre, rollout.quat[frame, i], arm_length, scale)
            motors = geo["motors"]
            rot = ref_sim.quat_to_rotation_matrix(rollout.quat[frame, i])
            base = f"{prefix}/drone_{i + 1}"
            rr.log(f"{base}/arms", rr.LineStrips3D([motors[[0, 1]], motors[[2, 3]]], colors=[40, 40, 40], radii=0.02))
            rr.log(f"{base}/rotors", rr.LineStrips3D(
                [_circle(motors[m], rot, 0.45 * scale * arm_length) for m in range(4)], colors=color, radii=0.012))
            rr.log(f"{base}/nose", rr.LineStrips3D([[centre, geo["nose"]]], colors=[0, 0, 0], radii=0.03))
            rr.log(f"{base}/trail", rr.LineStrips3D([rollout.pos_w[: frame + 1, i]], colors=color, radii=0.01))
            rr.log(f"{base}/target_gate", rr.LineStrips3D(
                [target_loops[int(rollout.target_gate[frame, i])]], colors=TARGET_COLOR, radii=0.05))
            rr.log(f"speed/drone_{i + 1}", rr.Scalars(float(rollout.speed[frame, i])))
            rr.log(f"gates_passed/drone_{i + 1}", rr.Scalars(float(rollout.gates_passed[frame, i])))
    return len(rollout.time_s)


def race_blueprint():
    """The Rerun layout: the 3D scene on the left, speed and gates passed on the right."""
    import rerun.blueprint as rrb

    return rrb.Blueprint(
        rrb.Horizontal(
            rrb.Spatial3DView(name="race", origin="world"),
            rrb.Vertical(
                rrb.TimeSeriesView(name="speed (m/s)", origin="speed"),
                rrb.TimeSeriesView(name="gates passed", origin="gates_passed"),
            ),
            column_shares=[2, 1],
        ),
    )


def log_to_rerun(rollout: RaceRollout, track_cfg: dict, arm_length: float, path: Path, scale: float = 2.0) -> None:
    """Write the rollout as a Rerun recording (`.rrd`), to be opened with the Rerun viewer
    (`rerun <file>`). The recording goes to a file and is not streamed."""
    import rerun as rr

    rr.init("quadrace_race")
    path.parent.mkdir(parents=True, exist_ok=True)
    rr.save(str(path))
    rr.send_blueprint(race_blueprint())
    rr.log("world", rr.ViewCoordinates.RIGHT_HAND_Z_UP, static=True)  # our world: z up
    log_track_to_rerun(rr, track_cfg)
    log_rollout_to_rerun(rr, rollout, track_cfg, arm_length, scale)
    rr.disconnect()  # flush and close the file


class LiveView:
    """Stream a rollout of the current policy to Rerun while training runs.

    Use it as `ppo.train(..., on_update=LiveView(...))`. After each PPO update it checks the clock;
    when `every_seconds` of wall-clock time have passed since the last drawing, it flies one episode
    of the current policy on its own small simulator (`num_drones` drones, never the training
    environments) and logs it. Each drawing continues the `step` timeline where the last one stopped,
    so the viewer's "follow latest" shows the newest. `sink` is `"spawn"` to open a Rerun viewer
    window, or a file path to write a `.rrd` recording instead (used by the tests).
    """

    def __init__(
        self,
        drone_cfg: dict,
        track_cfg: dict,
        sink: str | Path = "spawn",
        every_seconds: float = 15.0,
        num_drones: int = 2,
        seconds: float = 12.0,
        seed: int = 2026,
        scale: float = 2.0,
    ) -> None:
        if not 1 <= num_drones <= 4:
            raise ValueError("a live view flies 1 to 4 drones, never the training environments")
        self.drone_cfg, self.track_cfg = drone_cfg, track_cfg
        self.every_seconds, self.num_drones, self.seconds = every_seconds, num_drones, seconds
        self.seed, self.scale = seed, scale
        self.arm_length = drone_cfg["body"]["arm_length"]
        self.draws = 0
        self._next_time = 0.0  # draw at the first update
        self._frames_logged = 0
        import rerun as rr

        rr.init("quadrace_live", spawn=(sink == "spawn"))
        if sink != "spawn":
            Path(sink).parent.mkdir(parents=True, exist_ok=True)
            rr.save(str(sink))
        rr.send_blueprint(race_blueprint())
        rr.log("world", rr.ViewCoordinates.RIGHT_HAND_Z_UP, static=True)
        log_track_to_rerun(rr, track_cfg)
        self._rr = rr

    def __call__(self, update: int, metrics: dict, policy: ppo.Policy) -> None:
        if time.monotonic() < self._next_time:
            return
        rollout = record_race_rollout(
            policy, self.drone_cfg, self.track_cfg, num_drones=self.num_drones,
            seed=self.seed + self.draws, seconds=self.seconds, start="random_gate",
        )
        self._rr.set_time("step", sequence=self._frames_logged)
        self._rr.log("training/update", self._rr.TextLog(
            f"update {update}, step {metrics['global_step']:,}, mean return {metrics['ep_return_mean']:.0f}"))
        self._frames_logged += log_rollout_to_rerun(
            self._rr, rollout, self.track_cfg, self.arm_length, self.scale, time_offset=self._frames_logged)
        self.draws += 1
        self._next_time = time.monotonic() + self.every_seconds

    def close(self) -> None:
        self._rr.disconnect()


# --------------------------------------------------------------------------
# A picture
# --------------------------------------------------------------------------


def render_top_down(rollout: RaceRollout, track_cfg: dict, path: Path, title: str = "Race policy, deterministic") -> None:
    """Draw the track from above, with each drone's path coloured by its speed."""
    import matplotlib

    matplotlib.use("Agg")  # draw to memory; no window
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(11.0, 5.4), dpi=90)
    scale = track_cfg["opening_scale"]
    for k, gate in enumerate(track_cfg["gates"]):
        loops = gate_loops(gate, scale)
        # Seen from above a gate is a line: the frame's width, with the opening inside it.
        ax.plot(loops["frame"][[0, 1], 0], loops["frame"][[0, 1], 1], color="0.35", lw=5, solid_capstyle="butt", zorder=2)
        ax.plot(loops["opening"][[0, 1], 0], loops["opening"][[0, 1], 1], color="white", lw=2.5, solid_capstyle="butt", zorder=3)
        centre = np.array(gate["position"])
        ax.annotate(f"{k}", centre[:2], fontsize=9, ha="center", zorder=5, color="darkorange", weight="bold",
                    xytext=(0, 10), textcoords="offset points")
    cmap = plt.get_cmap("viridis")
    top = max(float(rollout.speed.max()), 1.0)
    last = None
    for i in range(rollout.pos_w.shape[1]):
        end = rollout.ended_at[i] if rollout.ended_at[i] >= 0 else len(rollout.time_s)
        xy = rollout.pos_w[:end, i, :2]
        speed = rollout.speed[:end, i]
        last = ax.scatter(xy[:, 0], xy[:, 1], c=speed, cmap=cmap, vmin=0.0, vmax=top, s=5, zorder=4)
        ax.plot(*xy[0], marker="o", color="red", ms=6, zorder=6)
    ax.set_aspect("equal")
    ax.set_xlabel("x (m)")
    ax.set_ylabel("y (m)")
    ax.set_title(title)
    if last is not None:
        fig.colorbar(last, ax=ax, label="speed (m/s)", fraction=0.025, pad=0.02)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)


# --------------------------------------------------------------------------
# Command line
# --------------------------------------------------------------------------


def main() -> None:
    parser = argparse.ArgumentParser(description="View a trained racing policy: a picture, and optionally Rerun")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--drone", type=Path, default=REPO_ROOT / "configs" / "drone.yaml")
    parser.add_argument("--task", type=Path, default=REPO_ROOT / "configs" / "track_fig8.yaml")
    parser.add_argument("--out", type=Path, default=REPO_ROOT / "runs" / "renders" / "race_demo.png",
                        help="the PNG to write; the .rrd goes next to it")
    parser.add_argument("--drones", type=int, default=2, help="how many drones to fly and draw together (1 to 8)")
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--seconds", type=float, default=None, help="how long to fly (default: the episode limit)")
    parser.add_argument("--start", choices=("start_line", "random_gate"), default="start_line")
    parser.add_argument("--start-noise", type=float, default=0.1)
    parser.add_argument("--scale", type=float, default=2.0, help="how much larger than life the drones are drawn")
    parser.add_argument("--opening-scale", type=float, default=None, help="scale every gate's opening (default: the task file's)")
    parser.add_argument("--set", dest="overrides", action="append", default=[], metavar="KEY=VALUE",
                        help="replace a value of the task file, e.g. randomization.scale=1.0 to fly with randomized physics (each drone draws its own)")
    parser.add_argument("--rerun", action="store_true", help="also write a Rerun recording and open the viewer on it")
    parser.add_argument("--no-viewer", action="store_true", help="with --rerun: write the .rrd file but do not open the viewer")
    args = parser.parse_args()
    if not 1 <= args.drones <= 8:
        raise SystemExit("--drones must be between 1 and 8 (this is a viewer, not the training environment)")

    with open(args.drone, encoding="utf-8") as f:
        drone_cfg = yaml.safe_load(f)
    with open(args.task, encoding="utf-8") as f:
        track_cfg = with_opening_scale(with_overrides(yaml.safe_load(f), args.overrides), args.opening_scale)
    policy, info = ppo.load_checkpoint(args.checkpoint, device="cpu")

    rollout = record_race_rollout(policy, drone_cfg, track_cfg, args.drones, args.seed, args.seconds, args.start, args.start_noise)
    print(f"{args.drones} drones, {rollout.time_s[-1]:.1f} s, seed {args.seed}: gates passed {rollout.gates_passed[-1].tolist()}, "
          f"peak speed {rollout.speed.max():.1f} m/s, ended early: {int((rollout.ended_at >= 0).sum())}")
    label = f"Race policy ({args.checkpoint.parent.name}, update {info['update']}), deterministic, openings {track_cfg['opening_scale']}x"
    if track_cfg.get("randomization", {}).get("scale"):
        label += f", randomized physics x{track_cfg['randomization']['scale']:g}"
    render_top_down(rollout, track_cfg, args.out, title=label)
    print(f"saved {args.out}")
    if args.rerun:
        rrd = args.out.with_suffix(".rrd")
        log_to_rerun(rollout, track_cfg, drone_cfg["body"]["arm_length"], rrd, scale=args.scale)
        print(f"saved the Rerun recording {rrd} ({rrd.stat().st_size / 1e6:.1f} MB); reopen it any time with:  rerun {rrd}")
        if not args.no_viewer:
            open_in_rerun_viewer(rrd)
            print("opened the Rerun viewer")


if __name__ == "__main__":
    main()
