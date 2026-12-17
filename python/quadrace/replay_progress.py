"""The training-progress video, the lap video and the interactive replay (milestone 8).

    python -m quadrace.replay_progress --out runs/m8/video

The snapshots come from the `progress:` section of `configs/results.yaml`: a few checkpoints of one training
seed, from an untrained network to the final policy (and optionally the hand-written baseline for scale). Each
one flies the Split-S once from the exact start line with the deterministic policy and nominal physics. From
the recorded flights this writes:

- `training_progress.<mp4|gif>`: every snapshot side by side, seen from above, in real time. The gates are the
  grey bars, the trail is coloured by altitude (light = low), and each panel's clock turns into the lap time
  when that policy completes the lap, or into the way it crashed.
- `final_lap.<mp4|gif>`: the last snapshot alone, from above and from the side, with its speed.
- `final_lap.rrd`: a Rerun recording of the same flight, for the interactive 3D replay (`rerun final_lap.rrd`).
- `trajectories.npz`: the flights themselves, so a figure can be redrawn without flying again.

Video format: MP4 when ffmpeg can be found (matplotlib writes it through ffmpeg), otherwise an animated GIF, which
needs nothing extra. `--format mp4` makes a missing ffmpeg an error instead. Only the replay is drawn; training
environments are never rendered (CLAUDE.md).
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import yaml

from quadrace import ppo
from quadrace.baseline import WaypointBaseline
from quadrace.race_viz import RaceRollout, gate_loops, log_to_rerun, record_race_rollout
from quadrace.results import SPEC_PATH
from quadrace.vec_env import TERMINATION_CAUSE_NAMES

REPO_ROOT = Path(__file__).resolve().parents[2]
GOOD, CRITICAL, TEXT, MUTED = "#008a17", "#dc3c3d", "#191919", "#666666"
ALTITUDE_TOP_M = 4.0  # the altitude drawn as the darkest trail colour


# --------------------------------------------------------------------------
# Flying the snapshots
# --------------------------------------------------------------------------


@dataclass
class Snapshot:
    """One flight: its label, the recorded rollout (1 drone) and how it ended (see `flight_outcome`)."""

    label: str
    rollout: RaceRollout
    outcome: dict


def untrained_policy(obs_dim: int, seed: int = 0) -> ppo.Policy:
    """A freshly initialised network, before any learning, with no observation statistics. Its actor's last layer
    has a tiny weight scale, so it outputs almost the same action everywhere (about zero, which is well above hover
    thrust), and the drone just climbs."""
    torch.manual_seed(seed)
    agent = ppo.Agent(obs_dim, 4, None, (256, 256), -0.5)
    return ppo.Policy(agent, None, 10.0, torch.device("cpu"))


def flight_outcome(rollout: RaceRollout, num_gates: int, policy_hz: float) -> dict:
    """How drone 0 of a rollout did: the gates passed, the lap time (None if it never finished a lap), and the frame
    and cause of its end (`ended_frame` is -1 if it flew the whole rollout). A lap is every gate in order and then
    gate 1 again, timed from the first gate pass, as in `evaluate.evaluate_race`."""
    passed = rollout.gates_passed[:, 0]
    first = np.flatnonzero(passed >= 1)
    done = np.flatnonzero(passed >= num_gates + 1)
    lap_frame = int(done[0]) if len(done) else None
    lap_time = (lap_frame - int(first[0])) / policy_hz if lap_frame is not None else None
    ended = int(rollout.ended_at[0])
    return {
        "gates_passed": int(passed[-1]),
        "lap_time_s": lap_time,
        "lap_frame": lap_frame,
        "ended_frame": ended,
        "cause": TERMINATION_CAUSE_NAMES.get(int(rollout.cause[0]), "none") if ended >= 0 else "none",
        "end_gate": int(rollout.target_gate[ended, 0]) + 1 if ended >= 0 else None,  # gates are numbered from 1 on screen
    }


def read_progress_spec(path: Path = SPEC_PATH) -> dict:
    """The `progress:` section of the results spec, checked: every snapshot has a label and exactly one of
    `checkpoint` (null for the untrained network) or `baseline_speed`."""
    spec = yaml.safe_load(path.read_text(encoding="utf-8"))["progress"]
    for snapshot in spec["snapshots"]:
        kinds = [k for k in ("checkpoint", "baseline_speed") if k in snapshot]
        if "label" not in snapshot or len(kinds) != 1:
            raise ValueError(f"a snapshot needs a label and exactly one of checkpoint or baseline_speed: {snapshot}")
    return spec


def record_snapshots(spec: dict, log=print) -> list[Snapshot]:
    """Fly every snapshot of the spec once and keep the recording."""
    track_cfg = yaml.safe_load((REPO_ROOT / spec["track"]).read_text(encoding="utf-8"))
    drone_cfg = yaml.safe_load((REPO_ROOT / spec["drone"]).read_text(encoding="utf-8"))
    num_gates, policy_hz = len(track_cfg["gates"]), drone_cfg["timing"]["policy_hz"]
    snapshots = []
    for entry in spec["snapshots"]:
        label = entry["label"]
        if "baseline_speed" in entry:
            policy = WaypointBaseline(drone_cfg, speed=entry["baseline_speed"])
        elif entry["checkpoint"] is None:
            policy = untrained_policy(obs_dim=43, seed=spec["seed"])
        else:
            policy, info = ppo.load_checkpoint(REPO_ROOT / entry["checkpoint"], device="cpu")
            label = label.format(steps=f"{info['global_step'] / 1e6:.0f}")
        rollout = record_race_rollout(policy, drone_cfg, track_cfg, 1, spec["seed"], spec["seconds"], "start_line", 0.0)
        outcome = flight_outcome(rollout, num_gates, policy_hz)
        snapshots.append(Snapshot(label, rollout, outcome))
        log(f"{label!r}: gates {outcome['gates_passed']}, lap {outcome['lap_time_s']}, ended {outcome['cause']}")
    return snapshots


def final_policy_snapshot(spec: dict, snapshots: list[Snapshot]) -> Snapshot:
    """The snapshot of the last trained checkpoint in the spec: not the untrained network and not the baseline."""
    trained = [snap for entry, snap in zip(spec["snapshots"], snapshots, strict=True) if entry.get("checkpoint")]
    if not trained:
        raise ValueError("the spec has no trained checkpoint to show")
    return trained[-1]


def save_trajectories(snapshots: list[Snapshot], path: Path) -> None:
    """Write the flights (positions, speeds, gates passed) to one .npz file."""
    arrays: dict[str, np.ndarray] = {"labels": np.array([s.label for s in snapshots])}
    for i, s in enumerate(snapshots):
        arrays[f"pos_w_{i}"] = s.rollout.pos_w[:, 0]
        arrays[f"speed_{i}"] = s.rollout.speed[:, 0]
        arrays[f"gates_passed_{i}"] = s.rollout.gates_passed[:, 0]
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **arrays)


def cut_rollout(rollout: RaceRollout, frames: int) -> RaceRollout:
    """The first `frames` frames of a rollout (for a short Rerun recording)."""
    return RaceRollout(rollout.time_s[:frames], rollout.pos_w[:frames], rollout.quat[:frames], rollout.speed[:frames],
                       rollout.target_gate[:frames], rollout.gates_passed[:frames], rollout.ended_at, rollout.cause)


# --------------------------------------------------------------------------
# Writing videos
# --------------------------------------------------------------------------


def ffmpeg_available(ffmpeg: str | None = None) -> bool:
    from matplotlib import animation
    import matplotlib

    if ffmpeg:
        matplotlib.rcParams["animation.ffmpeg_path"] = ffmpeg
    return animation.FFMpegWriter.isAvailable()


def choose_format(requested: str, ffmpeg: str | None = None) -> str:
    """`"mp4"` or `"gif"`. `"auto"` is mp4 when ffmpeg is found and gif otherwise; asking for mp4 without ffmpeg fails."""
    if requested not in ("auto", "mp4", "gif"):
        raise ValueError(f"format must be auto, mp4 or gif, got {requested!r}")
    if requested == "gif":
        return "gif"
    if ffmpeg_available(ffmpeg):
        return "mp4"
    if requested == "mp4":
        raise RuntimeError("ffmpeg was not found: install it, or pass --ffmpeg <path to ffmpeg.exe>, or use --format gif")
    return "gif"


def make_writer(kind: str, fps: int):
    from matplotlib import animation

    return animation.FFMpegWriter(fps=fps, bitrate=2600) if kind == "mp4" else animation.PillowWriter(fps=fps)


def save_animation(fig, update, frames: int, path: Path, kind: str, fps: int, dpi: int) -> Path:
    from matplotlib import animation
    import matplotlib.pyplot as plt

    path = path.with_suffix("." + kind)
    path.parent.mkdir(parents=True, exist_ok=True)
    anim = animation.FuncAnimation(fig, update, frames=frames, blit=False)
    anim.save(str(path), writer=make_writer(kind, fps), dpi=dpi)
    plt.close(fig)
    return path


# --------------------------------------------------------------------------
# Drawing
# --------------------------------------------------------------------------


def draw_gates(ax, track_cfg: dict, side: bool = False) -> None:
    """The gates as grey bars with the opening in white, from above (x, y) or from the side (x, z)."""
    cols = (0, 2) if side else (0, 1)
    for k, gate in enumerate(track_cfg["gates"]):
        loops = gate_loops(gate, track_cfg["opening_scale"])
        if side:  # a gate seen from the side: its frame outline (a thin vertical slab)
            ax.plot(loops["frame"][:, cols[0]], loops["frame"][:, cols[1]], color="0.45", lw=2.2, zorder=2)
            ax.plot(loops["opening"][:, cols[0]], loops["opening"][:, cols[1]], color="0.75", lw=1.0, zorder=2)
        else:
            ax.plot(loops["frame"][[0, 1], cols[0]], loops["frame"][[0, 1], cols[1]], color="0.45", lw=4.5, solid_capstyle="butt", zorder=2)
            ax.plot(loops["opening"][[0, 1], cols[0]], loops["opening"][[0, 1], cols[1]], color="white", lw=2.2, solid_capstyle="butt", zorder=3)
        centre = np.array(gate["position"])
        ax.annotate(f"{k + 1}", (centre[cols[0]], centre[cols[1]]), fontsize=7.5, ha="center", color=MUTED, xytext=(0, 7), textcoords="offset points")


def track_limits(track_cfg: dict, margin: float = 5.0) -> tuple[tuple[float, float], tuple[float, float], tuple[float, float]]:
    centres = np.array([g["position"] for g in track_cfg["gates"]])
    low, high = centres.min(axis=0) - margin, centres.max(axis=0) + margin
    return (low[0], high[0]), (low[1], high[1]), (0.0, high[2])


def status_text(outcome: dict, frame: int, policy_hz: float) -> tuple[str, str]:
    """The line under a panel and its colour: the clock, then the lap time or the crash, from `frame` on."""
    if outcome["lap_frame"] is not None and frame >= outcome["lap_frame"]:
        return f"LAP COMPLETED: {outcome['lap_time_s']:.2f} s", GOOD
    if outcome["ended_frame"] >= 0 and frame >= outcome["ended_frame"]:
        return f"ENDED: {outcome['cause'].replace('_', ' ')} at gate {outcome['end_gate']}", CRITICAL
    return f"t = {frame / policy_hz:.1f} s", TEXT


def render_progress(snapshots: list[Snapshot], track_cfg: dict, path: Path, kind: str, policy_hz: float = 50.0, step: int = 2, dpi: int = 70) -> Path:
    """All snapshots side by side, from above, in real time (`step` policy frames per video frame)."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.collections import LineCollection

    cols = 4 if len(snapshots) > 4 else len(snapshots)
    rows = int(np.ceil(len(snapshots) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(3.6 * cols, 3.0 * rows + 0.5), squeeze=False)
    (x0, x1), (y0, y1), _ = track_limits(track_cfg)
    panels = []
    for ax, snap in zip(axes.ravel(), snapshots, strict=False):
        draw_gates(ax, track_cfg)
        ax.set_xlim(x0, x1)
        ax.set_ylim(y0, y1)
        ax.set_aspect("equal")
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_title(snap.label, fontsize=8.5, loc="left")
        trail = LineCollection([], cmap="Blues", norm=plt.Normalize(-1.0, ALTITUDE_TOP_M), linewidths=2.0, zorder=4)
        ax.add_collection(trail)
        marker, = ax.plot([], [], "o", color=TEXT, ms=5, zorder=6)
        label = ax.text(0.02, 0.03, "", transform=ax.transAxes, fontsize=8.5, fontweight="bold", zorder=7)
        panels.append((snap, trail, marker, label))
    for ax in axes.ravel()[len(snapshots):]:
        ax.axis("off")
    fig.suptitle("Training progress on the Split-S, one deterministic flight per snapshot (trail colour: altitude, darker = higher)", fontsize=10, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    total = snapshots[0].rollout.pos_w.shape[0]

    def update(k: int) -> None:
        frame = min(k * step, total - 1)
        for snap, trail, marker, label in panels:
            pos = snap.rollout.pos_w[: frame + 1, 0]
            if len(pos) > 1:
                trail.set_segments(np.stack([pos[:-1, :2], pos[1:, :2]], axis=1))
                trail.set_array(pos[1:, 2])
            marker.set_data([pos[-1, 0]], [pos[-1, 1]])
            text, color = status_text(snap.outcome, frame, policy_hz)
            label.set_text(text)
            label.set_color(color)

    return save_animation(fig, update, (total - 1) // step + 1, path, kind, fps=int(policy_hz / step), dpi=dpi)


def render_lap(snapshot: Snapshot, track_cfg: dict, path: Path, kind: str, policy_hz: float = 50.0, step: int = 2, dpi: int = 80) -> Path:
    """One flight from above and from the side, with its speed and clock, up to just after it completes the lap."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.collections import LineCollection

    rollout, outcome = snapshot.rollout, snapshot.outcome
    total = outcome["lap_frame"] + int(1.0 * policy_hz) if outcome["lap_frame"] is not None else rollout.pos_w.shape[0]
    total = min(total, rollout.pos_w.shape[0])
    (x0, x1), (y0, y1), (z0, z1) = track_limits(track_cfg)
    fig, (top, side) = plt.subplots(1, 2, figsize=(12.0, 4.6), gridspec_kw={"width_ratios": [1.0, 1.0]})
    top_speed = float(rollout.speed[:total, 0].max())
    views = []
    for ax, is_side in ((top, False), (side, True)):
        draw_gates(ax, track_cfg, side=is_side)
        ax.set_xlim(x0, x1)
        ax.set_ylim((z0, z1 + 1.0) if is_side else (y0, y1))
        ax.set_aspect("equal")
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_title("from above (x, y)" if not is_side else "from the side (x, height)", fontsize=9, loc="left")
        trail = LineCollection([], cmap="Blues", norm=plt.Normalize(-0.3 * top_speed, top_speed), linewidths=2.4, zorder=4)
        ax.add_collection(trail)
        marker, = ax.plot([], [], "o", color=TEXT, ms=6, zorder=6)
        views.append((is_side, trail, marker))
    clock = fig.text(0.01, 0.97, "", fontsize=11, fontweight="bold", va="top")
    fig.text(0.99, 0.97, f"{snapshot.label}   (trail colour: speed, darker = faster)", fontsize=9, ha="right", va="top", color=MUTED)
    fig.tight_layout(rect=(0, 0, 1, 0.93))

    def update(k: int) -> None:
        frame = min(k * step, total - 1)
        pos = rollout.pos_w[: frame + 1, 0]
        speed = rollout.speed[: frame + 1, 0]
        for is_side, trail, marker in views:
            cols = (0, 2) if is_side else (0, 1)
            if len(pos) > 1:
                trail.set_segments(np.stack([pos[:-1][:, cols], pos[1:][:, cols]], axis=1))
                trail.set_array(speed[1:])
            marker.set_data([pos[-1, cols[0]]], [pos[-1, cols[1]]])
        text, color = status_text(outcome, frame, policy_hz)
        clock.set_text(f"{text}     speed {speed[-1]:4.1f} m/s     gate passes {int(rollout.gates_passed[frame, 0])}")
        clock.set_color(color)

    return save_animation(fig, update, (total - 1) // step + 1, path, kind, fps=int(policy_hz / step), dpi=dpi)


def main() -> None:
    parser = argparse.ArgumentParser(description="Record the progress snapshots, then write the videos and the Rerun replay.")
    parser.add_argument("--spec", type=Path, default=SPEC_PATH)
    parser.add_argument("--out", type=Path, default=REPO_ROOT / "runs" / "m8" / "video")
    parser.add_argument("--format", choices=("auto", "mp4", "gif"), default="auto")
    parser.add_argument("--ffmpeg", default=None, help="path to ffmpeg.exe if it is not on PATH")
    args = parser.parse_args()

    spec = read_progress_spec(args.spec)
    kind = choose_format(args.format, args.ffmpeg)
    track_cfg = yaml.safe_load((REPO_ROOT / spec["track"]).read_text(encoding="utf-8"))
    drone_cfg = yaml.safe_load((REPO_ROOT / spec["drone"]).read_text(encoding="utf-8"))
    policy_hz = drone_cfg["timing"]["policy_hz"]
    snapshots = record_snapshots(spec)
    save_trajectories(snapshots, args.out / "trajectories.npz")
    print("wrote", render_progress(snapshots, track_cfg, args.out / "training_progress", kind, policy_hz))
    final = final_policy_snapshot(spec, snapshots)
    print("wrote", render_lap(final, track_cfg, args.out / "final_lap", kind, policy_hz))
    frames = min(final.rollout.pos_w.shape[0], (final.outcome["lap_frame"] or 0) + int(2.0 * policy_hz))
    rrd = args.out / "final_lap.rrd"
    log_to_rerun(cut_rollout(final.rollout, frames), track_cfg, drone_cfg["body"]["arm_length"], rrd)
    print(f"wrote {rrd} ({rrd.stat().st_size / 1e6:.1f} MB); open it with:  rerun {rrd}")


if __name__ == "__main__":
    main()
