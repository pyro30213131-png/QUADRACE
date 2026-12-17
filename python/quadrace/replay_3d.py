"""3D replay GIFs of the final policy on each track (the flight clips for the README).

    python -m quadrace.replay_3d --out runs/m8/video3d                    # both tracks
    python -m quadrace.replay_3d --out runs/m8/video3d --track figure8    # one track

The policies and tracks come from the `replay_3d:` section of `configs/results.yaml`. Each policy flies its track once
from the exact start line with the deterministic policy and nominal physics (the same flights the results are about).
The flight is drawn in 3D with matplotlib, which needs nothing beyond the packages the project already uses, so the
GIFs can be rebuilt from this one command. (Rerun's viewer cannot render frames to images from a script, so these are
a matplotlib picture, not a Rerun capture; `quadrace.race_viz --rerun` is still the way to watch a flight in Rerun.)

What is in a picture:

- The gates are grey frames standing on the ground; the gate the drone is flying at is orange.
- The trail is the path so far, coloured by speed (darker = faster); the pale line on the ground is its shadow, which
  makes the height easy to read.
- The drone is drawn four times its real size, or it would be a dot: four arms to the motors and an orange nose.
- The camera swings slowly around the track while the clip plays.

Only a replay is drawn; the training environments are never rendered (CLAUDE.md).
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import yaml

from quadrace import ppo
from quadrace.evaluate import with_opening_scale
from quadrace.race_viz import RaceRollout, gate_loops, record_race_rollout
from quadrace.replay_progress import REPO_ROOT, save_animation
from quadrace.results import SPEC_PATH
from quadrace.viz import drone_geometry

GATE_COLOR, TARGET_COLOR = "#a0a0a0", "#f47230"
TEXT, MUTED, GOOD = "#191919", "#666666", "#008a17"
DRONE_SCALE = 4.0  # the drone is drawn this many times its real size
CAMERA_ELEVATION_DEG = 30.0
BOX_ZOOM = 1.35  # how much of the picture the track fills; too high and the swinging camera cuts the track off
CAMERA_START_DEG, CAMERA_SWEEP_DEG = -78.0, 56.0  # the camera's azimuth at the first frame, and how far it swings


# --------------------------------------------------------------------------
# Flying the policy
# --------------------------------------------------------------------------


@dataclass
class Flight:
    """One recorded flight and what the clip needs to know about it."""

    title: str
    rollout: RaceRollout  # 1 drone
    track_cfg: dict
    arm_length: float  # m, centre to motor
    policy_hz: float
    first_pass: int | None  # frame of the first gate pass (None if no gate was passed)
    lap_done: list[int | None]  # frame that completes lap 1, lap 2, ... (None if the flight never got there)
    lap_times_s: list[float | None]  # the time of each lap
    frames: int  # how many policy frames the clip shows


def read_replay_spec(path: Path = SPEC_PATH) -> dict:
    """The `replay_3d:` section of the results spec, checked: every track needs a name, a title, the track and drone
    configs, a checkpoint and the number of laps to show."""
    spec = yaml.safe_load(path.read_text(encoding="utf-8"))["replay_3d"]
    for entry in spec["tracks"]:
        missing = [key for key in ("name", "title", "track", "drone", "checkpoint", "laps") if key not in entry]
        if missing:
            raise ValueError(f"a replay_3d track needs {missing}: {entry}")
        if int(entry["laps"]) < 1:
            raise ValueError(f"laps must be at least 1: {entry}")
    return spec


def lap_frames(gates_passed: np.ndarray, num_gates: int, laps: int) -> tuple[int | None, list[int | None]]:
    """The frame of the first gate pass, and the frame that completes each of the first `laps` laps.

    `gates_passed` is the running count of gate passes (one drone, one value per frame). A lap is every gate in order
    and then gate 1 again, so lap n is complete at pass number `n * num_gates + 1`, as in `evaluate.evaluate_race`."""
    passed = np.asarray(gates_passed)
    first = np.flatnonzero(passed >= 1)
    start = int(first[0]) if len(first) else None
    done: list[int | None] = []
    for lap in range(1, laps + 1):
        hit = np.flatnonzero(passed >= lap * num_gates + 1)
        done.append(int(hit[0]) if len(hit) else None)
    return start, done


def lap_times(first_pass: int | None, lap_done: list[int | None], policy_hz: float) -> list[float | None]:
    """The time of each lap in seconds: lap 1 runs from the first gate pass, lap 2 from the end of lap 1, and so on."""
    times: list[float | None] = []
    previous = first_pass
    for frame in lap_done:
        times.append((frame - previous) / policy_hz if frame is not None and previous is not None else None)
        previous = frame
    return times


def clip_length(lap_done: list[int | None], total: int, policy_hz: float, tail_seconds: float = 1.0) -> int:
    """How many frames the clip shows: up to `tail_seconds` after the last lap is complete, or the whole flight if the
    last lap was never completed."""
    if not lap_done or lap_done[-1] is None:
        return total
    return min(total, lap_done[-1] + int(tail_seconds * policy_hz) + 1)


def fly_track(entry: dict, seed: int, seconds: float, log=print) -> Flight:
    """Load the checkpoint of one spec entry and fly its track once from the start line."""
    track_cfg = with_opening_scale(yaml.safe_load((REPO_ROOT / entry["track"]).read_text(encoding="utf-8")), entry.get("opening_scale"))
    drone_cfg = yaml.safe_load((REPO_ROOT / entry["drone"]).read_text(encoding="utf-8"))
    policy_hz = float(drone_cfg["timing"]["policy_hz"])
    policy, _ = ppo.load_checkpoint(REPO_ROOT / entry["checkpoint"], device="cpu")
    rollout = record_race_rollout(policy, drone_cfg, track_cfg, 1, seed, seconds, "start_line", 0.0)
    first_pass, done = lap_frames(rollout.gates_passed[:, 0], len(track_cfg["gates"]), int(entry["laps"]))
    times = lap_times(first_pass, done, policy_hz)
    frames = clip_length(done, rollout.pos_w.shape[0], policy_hz)
    log(f"{entry['title']}: lap times {[None if t is None else round(t, 2) for t in times]} s, clip {frames} frames")
    return Flight(entry["title"], rollout, track_cfg, float(drone_cfg["body"]["arm_length"]), policy_hz, first_pass, done, times, frames)


# --------------------------------------------------------------------------
# Drawing
# --------------------------------------------------------------------------


def gate_faces(gate: dict, opening_scale: float) -> np.ndarray:
    """The frame of one gate as four flat panels (top, left, bottom, right), shape (4, 4, 3), in the world frame: each
    panel runs between the outer edge of the frame and the edge of the opening."""
    loops = gate_loops(gate, opening_scale)
    outer, inner = loops["frame"], loops["opening"]  # each 5 points, closed
    return np.array([[outer[i], outer[i + 1], inner[i + 1], inner[i]] for i in range(4)])


def camera_azimuth(k: int, count: int) -> float:
    """The camera's azimuth in degrees at clip frame `k` of `count`: a slow, steady swing around the track."""
    if count <= 1:
        return CAMERA_START_DEG
    return CAMERA_START_DEG + CAMERA_SWEEP_DEG * k / (count - 1)


def ground_grid(low: np.ndarray, high: np.ndarray, spacing: float = 2.0) -> np.ndarray:
    """Lines on the ground (z = 0) every `spacing` metres between the corners `low` and `high` (x, y), shape (n, 2, 3)."""
    xs = np.arange(np.floor(low[0] / spacing) * spacing, high[0] + 0.01, spacing)
    ys = np.arange(np.floor(low[1] / spacing) * spacing, high[1] + 0.01, spacing)
    lines = [[[x, ys[0], 0.0], [x, ys[-1], 0.0]] for x in xs] + [[[xs[0], y, 0.0], [xs[-1], y, 0.0]] for y in ys]
    return np.array(lines)


def lap_label(flight: Flight, frame: int) -> str:
    """The text shown under the picture: the time of every lap completed so far."""
    done = [f"lap {n + 1}: {t:.2f} s" for n, (f, t) in enumerate(zip(flight.lap_done, flight.lap_times_s, strict=True)) if f is not None and t is not None and frame >= f]
    return "     ".join(done)


def render_flight(flight: Flight, path: Path, step: int = 2, dpi: int = 80) -> Path:
    """Draw the flight as an animated GIF (`step` policy frames per GIF frame, so 25 GIF frames per second at 50 Hz)."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from mpl_toolkits.mplot3d.art3d import Line3DCollection, Poly3DCollection

    rollout, track_cfg = flight.rollout, flight.track_cfg
    gates = track_cfg["gates"]
    centres = np.array([g["position"] for g in gates])
    low, high = centres.min(axis=0) - 3.5, centres.max(axis=0) + 3.5
    ceiling = centres[:, 2].max() + 1.5
    top_speed = float(rollout.speed[: flight.frames, 0].max())

    fig = plt.figure(figsize=(8.0, 5.4))
    ax = fig.add_axes((0.0, 0.0, 1.0, 0.93), projection="3d")
    ax.computed_zorder = False  # draw in the order set below, so the trail and drone are never hidden by a gate
    ax.set_axis_off()
    ax.set_xlim(low[0], high[0])
    ax.set_ylim(low[1], high[1])
    ax.set_zlim(0.0, ceiling)
    ax.set_box_aspect((high[0] - low[0], high[1] - low[1], ceiling), zoom=BOX_ZOOM)  # true scale, nothing stretched

    ax.add_collection3d(Line3DCollection(ground_grid(low[:2], high[:2]), colors="0.88", linewidths=0.6, zorder=0))
    shadow = Line3DCollection([], colors="0.78", linewidths=1.8, zorder=1)
    ax.add_collection3d(shadow, autolim=False)  # empty for now: nothing to measure (the limits are set by hand)

    gate_panels = []
    for k, gate in enumerate(gates):
        panels = Poly3DCollection(gate_faces(gate, track_cfg["opening_scale"]), facecolor=GATE_COLOR, edgecolor="0.35", linewidths=0.8, zorder=2)
        ax.add_collection3d(panels)
        gate_panels.append(panels)
        above = gate["position"][2] + 0.5 * gate["opening"] * track_cfg["opening_scale"] + gate["frame_width"] + 0.35
        ax.text(gate["position"][0], gate["position"][1], above, str(k + 1), fontsize=8, ha="center", color=MUTED, zorder=3)

    trail = Line3DCollection([], cmap="Blues", norm=plt.Normalize(-0.3 * top_speed, top_speed), linewidths=2.6, zorder=4)
    ax.add_collection3d(trail, autolim=False)
    arms = Line3DCollection([], colors=TEXT, linewidths=2.2, zorder=6)
    nose = Line3DCollection([], colors=TARGET_COLOR, linewidths=2.6, zorder=7)
    ax.add_collection3d(arms, autolim=False)
    ax.add_collection3d(nose, autolim=False)

    fig.text(0.015, 0.975, flight.title, fontsize=12, fontweight="bold", va="top", color=TEXT)
    clock = fig.text(0.015, 0.935, "", fontsize=9.5, va="top", color=TEXT)
    laps_text = fig.text(0.015, 0.03, "", fontsize=11, fontweight="bold", va="bottom", color=GOOD)
    fig.text(0.985, 0.03, f"trail colour: speed (darker = faster)     drone drawn {DRONE_SCALE:.0f}x life size", fontsize=7.5, ha="right", va="bottom", color=MUTED)

    # A 3D plot is drawn inside a square area, and the track is wider than it is deep: without this the square's edges
    # would cut the track off, so nothing is clipped and the picture may use the whole width of the figure.
    for artist in ax.collections + ax.texts:
        artist.set_clip_on(False)

    count = (flight.frames - 1) // step + 1

    def update(k: int) -> None:
        frame = min(k * step, flight.frames - 1)
        pos = rollout.pos_w[: frame + 1, 0]
        if len(pos) > 1:
            segments = np.stack([pos[:-1], pos[1:]], axis=1)
            trail.set_segments(segments)
            trail.set_array(rollout.speed[1 : frame + 1, 0])
            flat = segments.copy()
            flat[:, :, 2] = 0.0
            shadow.set_segments(flat)
        geometry = drone_geometry(pos[-1], rollout.quat[frame, 0], flight.arm_length, DRONE_SCALE)
        arms.set_segments([[pos[-1], motor] for motor in geometry["motors"]])
        nose.set_segments([[pos[-1], geometry["nose"]]])
        target = int(rollout.target_gate[frame, 0]) % len(gates)
        for index, panels in enumerate(gate_panels):
            panels.set_facecolor(TARGET_COLOR if index == target else GATE_COLOR)
        ax.view_init(elev=CAMERA_ELEVATION_DEG, azim=camera_azimuth(k, count))
        clock.set_text(f"t = {frame / flight.policy_hz:4.1f} s      speed {rollout.speed[frame, 0]:4.1f} m/s      gate passes {int(rollout.gates_passed[frame, 0])}")
        laps_text.set_text(lap_label(flight, frame))

    return save_animation(fig, update, count, path, "gif", fps=int(flight.policy_hz / step), dpi=dpi)


def main() -> None:
    parser = argparse.ArgumentParser(description="Fly the final policy on each track and write a 3D replay GIF of each flight.")
    parser.add_argument("--spec", type=Path, default=SPEC_PATH)
    parser.add_argument("--out", type=Path, default=REPO_ROOT / "runs" / "m8" / "video3d")
    parser.add_argument("--track", default="all", help="a track name from the spec (split_s, figure8) or all")
    args = parser.parse_args()

    spec = read_replay_spec(args.spec)
    entries = [e for e in spec["tracks"] if args.track in ("all", e["name"])]
    if not entries:
        raise SystemExit(f"no track called {args.track!r}; the spec has {[e['name'] for e in spec['tracks']]}")
    for entry in entries:
        flight = fly_track(entry, spec["seed"], spec["seconds"])
        print("wrote", render_flight(flight, args.out / f"{entry['name']}_3d.gif"))


if __name__ == "__main__":
    main()
